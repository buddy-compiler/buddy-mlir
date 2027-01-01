//===- LinalgToVIRPass.cpp - Linalg to VIR Dialect Conversion ---*- C++ -*-===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// This file implements the conversion from linalg to VIR.
//
// The overall algorithm is similar to the vectorization in upstream MLIR.
// However, since VIR requires dynamic shape representations, memref
// transformations are performed first to align the shapes appropriately.
//
// The multiply-adds of the matmuls and convolutions (floating point; an
// integer multiply-add is the same fused or not) become vir.fma: one
// rounding each, not the two of the arith.mulf and arith.addf of the linalg
// body. This is the contract of the pass, as of the other vectorizing passes
// of buddy-mlir (-conv-nhwc-fhwc-optimize, the matmul optimizations).
//
// Specify target-vector-bits and target-vector-regs to enable matmul
// register blocking. For scalable vectors, set use-scalable and provide
// the minimum RVV VLEN as target-vector-bits. The loop step uses vscale
// at runtime. The vector budget sets the number of accumulator rows and
// column vectors held across the ordered reduction.
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/MathExtras.h"

#include <array>

#include "VIR/VIRDialect.h"
#include "VIR/VIROps.h"
#include "VIR/VIRTypes.h"

using namespace mlir;
using namespace buddy;

namespace {

/// Helper function to check leading static dims, build a VIR vector type shape
/// whose last dimension is always dynamic, and preserve the concrete logical
/// iteration extents in `ofrCommon` for downstream VL derivation.
static LogicalResult
buildVIRVectorShape(linalg::LinalgOp op, SmallVectorImpl<int64_t> &shapeOut,
                    SmallVectorImpl<OpFoldResult> &ofrCommon, OpBuilder &b) {
  auto loc = op.getLoc();
  SmallVector<int64_t> staticLoopSizes = op.getStaticLoopRanges();
  SmallVector<OpFoldResult> commonShape;
  SmallVector<OpFoldResult> reducedShape;

  // XXX: Only the last loop dim can be dynamic for now (leading dynamic
  // dims not supported yet).
  for (int64_t i = 0, e = op.getNumLoops(); i < e; ++i) {
    int64_t sz = staticLoopSizes[i];
    auto itTy = op.getIteratorTypesArray()[i];
    if (ShapedType::isDynamic(sz)) {
      if (i != e - 1) {
        // Allow only the last dimension to be dynamic for now.
        return failure();
      }
      Value operand;
      unsigned operandDimPos = 0;
      if (failed(op.mapIterationSpaceDimToOperandDim(/*loopDimPos=*/i, operand,
                                                     operandDimPos))) {
        return failure();
      }
      Value dim = memref::DimOp::create(b, loc, operand, operandDimPos);
      commonShape.push_back(dim);
    } else {
      commonShape.push_back(b.getIndexAttr(sz));
    }
    if (!linalg::isReductionIterator(itTy)) {
      reducedShape.push_back(commonShape.back());
    }
  }

  // Keep leading dimensions unchanged, but always model the vectorized last
  // dimension as dynamic in `shapeOut`. The concrete last extent is preserved
  // separately in `commonShape`/`ofrCommon`, so callers must use
  // `ofrCommon.back()` rather than `shapeOut.back()` when deriving VL.
  shapeOut.clear();
  shapeOut.reserve(staticLoopSizes.size());
  for (int64_t i = 0, e = op.getNumLoops(); i < e; ++i) {
    if (i == e - 1) {
      shapeOut.push_back(ShapedType::kDynamic);
    } else {
      shapeOut.push_back(staticLoopSizes[i]);
    }
  }

  ofrCommon = std::move(commonShape);
  return success();
}

/// Compute permutation to make indexing map reindexed. Adapted from
/// llvm/mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp, line 505-513.
static AffineMap reindexIndexingMap(AffineMap map) {
  assert(map.isProjectedPermutation(true) && "expected projected permutation");
  auto res = compressUnusedDims(map);
  assert(res.getNumDims() ==
             (res.getNumResults() - res.getNumOfZeroResults()) &&
         "expected reindexed map with same number of dims and results");
  return res;
}

/// Transform an input memref to align with iteration space order by
/// (a) expanding leading dims to match num loops,
/// (b) transposing per permutationMap, and
/// (c) subview to broadcast dims not present in indexing map (stride 0).
static Value transformInputMemrefForProjectedPermutation(
    OpBuilder &rewriter, Location loc, linalg::LinalgOp op,
    OpOperand *opOperand, AffineMap indexingMap,
    ArrayRef<OpFoldResult> commonShape) {
  auto memrefType = cast<MemRefType>(opOperand->get().getType());
  auto memrefShape = memrefType.getShape();

  // 1) Compute read and permutation maps of this operand.
  // e.g. (a, b, c) -> (c, b)
  // ==>  (d0, d1) -> (0, d1, d0)
  //        c   b      a   b   c
  auto readMap = inverseAndBroadcastProjectedPermutation(indexingMap);
  // Get the permuted dims. e.g. above, we want (d0, d1) -> (0, d1, d0)
  // the result is (0, d0, d1) with [0, 2, 1]
  SmallVector<unsigned> permutedDims;
  bool isPermBroadcast =
      readMap.isPermutationOfMinorIdentityWithBroadcasting(permutedDims);
  assert(isPermBroadcast && "expected permutation with broadcast");
  auto permutationMap =
      AffineMap::getPermutationMap(permutedDims, rewriter.getContext());

  // 2) Extend the memref shape to the rank of the common shape. The new
  // dimensions will be prepended at the front, and then permute with transpose.
  SmallVector<ReassociationIndices> reassociation;
  SmallVector<OpFoldResult> outputShape;
  SmallVector<int64_t> resultShape;
  // Build arguments for `memref.expand_shape`.
  auto numDimsToExpand = op.getNumLoops() - indexingMap.getNumResults();
  for (unsigned i = 0, e = numDimsToExpand; i < e; ++i) {
    outputShape.push_back(rewriter.getIndexAttr(1));
    resultShape.push_back(1);
  }
  for (unsigned i = 0, e = indexingMap.getNumResults(); i < e; ++i) {
    int64_t shapeVal = memrefShape[i];
    resultShape.push_back(shapeVal);
    if (ShapedType::isDynamic(shapeVal)) {
      Value dim = memref::DimOp::create(rewriter, loc, opOperand->get(), i);
      outputShape.push_back(dim);
    } else {
      outputShape.push_back(rewriter.getIndexAttr(shapeVal));
    }
  }
  ReassociationIndices expandReassociation;
  for (unsigned i = 0, e = numDimsToExpand; i <= e; ++i) {
    expandReassociation.push_back(i);
  }
  reassociation.push_back(expandReassociation);
  for (unsigned i = 1, e = indexingMap.getNumResults(); i < e; ++i) {
    reassociation.push_back({static_cast<int64_t>(numDimsToExpand + i)});
  }

  Value expanded = memref::ExpandShapeOp::create(
      rewriter, loc, resultShape, opOperand->get(), reassociation, outputShape);

  // 3) Transpose to align dims in iteration-space order.
  Value transposed = memref::TransposeOp::create(
      rewriter, loc, expanded, AffineMapAttr::get(permutationMap));

  // 4) Subview to broadcast the dimensions that are not present.
  SmallVector<OpFoldResult> strides;
  SmallVector<OpFoldResult> offsets(op.getNumLoops(), rewriter.getIndexAttr(0));
  // Compute strides. All indexingMap inputs not present in the result are
  // 0, others are 1.
  for (unsigned i = 0, e = op.getNumLoops(); i < e; ++i) {
    auto dimExpr = rewriter.getAffineDimExpr(i);
    if (indexingMap.getResultPosition(dimExpr).has_value()) {
      strides.push_back(rewriter.getIndexAttr(1));
    } else {
      strides.push_back(rewriter.getIndexAttr(0));
    }
  }
  Value subview = memref::SubViewOp::create(rewriter, loc, transposed, offsets,
                                            commonShape, strides);
  return subview;
}

/// Transform an output memref to align with iteration space order (pure
/// transpose based on reindexed indexing map).
static Value
transformOutputMemrefForProjectedPermutation(OpBuilder &rewriter, Location loc,
                                             OpOperand *opOperand,
                                             AffineMap indexingMap) {
  // For output, just transpose it into the source dimension order.
  auto permutationMap = inversePermutation(reindexIndexingMap(indexingMap));
  auto transposed = memref::TransposeOp::create(
      rewriter, loc, opOperand->get(), AffineMapAttr::get(permutationMap));
  return transposed;
}

/// Generic elementwise conversion: recreate the same op with VIR vector
/// operands and VIR vector result types. Fusion can be done in later passes.
/// Returns the created operation or nullptr on failure.
static Operation *createGenericElementwiseVIR(Operation *op,
                                              PatternRewriter &rewriter,
                                              ArrayRef<int64_t> virShape,
                                              DenseMap<Value, Value> &vm) {
  auto loc = op->getLoc();
  // Helper function to ensure that all operands are vectors.
  auto ensureVec = [&](Value v) -> Value {
    Value cur = v;
    if (auto it = vm.find(v); it != vm.end()) {
      cur = it->second;
    }
    if (cur && isa<buddy::vir::DynamicVectorType>(cur.getType())) {
      return cur;
    }
    // Broadcast scalar to vector type based on its scalar type.
    Type scalarTy = cur.getType();
    auto vecTy = buddy::vir::DynamicVectorType::get(virShape, scalarTy);
    return buddy::vir::BroadcastOp::create(rewriter, loc, vecTy, cur);
  };

  // Collect VIR vector operands (broadcast scalars as needed).
  SmallVector<Value> vecOperands;
  vecOperands.reserve(op->getNumOperands());
  for (Value opd : op->getOperands()) {
    vecOperands.push_back(ensureVec(opd));
  }

  // arith.select requires scalar i1 condition in some MLIR versions. When the
  // condition is vectorized to !vir.vec<?xi1>, represent it explicitly as
  // vir.select and lower later.
  if (auto sel = dyn_cast<arith::SelectOp>(op)) {
    Type resElemTy = sel.getType();
    auto resTy = buddy::vir::DynamicVectorType::get(virShape, resElemTy);
    auto created = buddy::vir::SelectOp::create(
        rewriter, loc, resTy, vecOperands[0], vecOperands[1], vecOperands[2]);
    return created.getOperation();
  }

  // arith.extf/truncf cannot directly produce !vir.vec types. Represent them as
  // dedicated VIR ops and lower later in VIRToVector.
  if (auto extf = dyn_cast<arith::ExtFOp>(op)) {
    auto outTy = buddy::vir::DynamicVectorType::get(virShape, extf.getType());
    auto created =
        buddy::vir::ExtFOp::create(rewriter, loc, outTy, vecOperands[0]);
    return created.getOperation();
  }
  if (auto truncf = dyn_cast<arith::TruncFOp>(op)) {
    auto outTy = buddy::vir::DynamicVectorType::get(virShape, truncf.getType());
    auto created =
        buddy::vir::TruncFOp::create(rewriter, loc, outTy, vecOperands[0]);
    return created.getOperation();
  }

  // Compute VIR vector result types matching original element types.
  SmallVector<Type> resultTypes;
  resultTypes.reserve(op->getNumResults());
  for (Type resTy : op->getResultTypes()) {
    // Expect element type results; wrap into VIR vector type with virShape.
    resultTypes.push_back(buddy::vir::DynamicVectorType::get(virShape, resTy));
  }

  // Recreate the op by identifier; fusion/combining is deferred to later.
  Operation *newOp = rewriter.create(loc, op->getName().getIdentifier(),
                                     vecOperands, resultTypes, op->getAttrs());
  return newOp;
}

static LogicalResult computeShapeAndVL(linalg::LinalgOp linalgOp,
                                       PatternRewriter &rewriter,
                                       SmallVectorImpl<int64_t> &virShape,
                                       SmallVectorImpl<OpFoldResult> &ofrCommon,
                                       Value &vlVal) {
  // TODO: If dynamic shapes are supported by VIR, we need to iterate trough the
  // ofrCommon to build the vector shape (and maybe no need to separate virShape
  // and vlVal).
  if (failed(buildVIRVectorShape(linalgOp, virShape, ofrCommon, rewriter))) {
    return rewriter.notifyMatchFailure(
        linalgOp, "leading dynamic dims not supported yet");
  }
  Location loc = linalgOp.getLoc();
  if (auto attr = dyn_cast<Attribute>(ofrCommon.back())) {
    vlVal = arith::ConstantIndexOp::create(rewriter, loc,
                                           cast<IntegerAttr>(attr).getInt());
  } else if (auto v = dyn_cast<Value>(ofrCommon.back())) {
    vlVal = v;
  } else {
    return rewriter.notifyMatchFailure(linalgOp,
                                       "unexpected VL OpFoldResult kind");
  }
  return success();
}

static buddy::vir::SetVLOp createSetVLRegion(PatternRewriter &rewriter,
                                             Location loc, Value vlVal);

/// Whether vir.reduce reduces vectors of `type`: integers (not index) and
/// f16, f32, f64. (bf16 and f8 sums would be computed by LLVM in another
/// precision.)
static bool isReducibleElementType(Type type) {
  return isa<IntegerType>(type) || type.isF16() || type.isF32() || type.isF64();
}

/// Whether `op` (arith.truncf, arith.addf, ...) asks for a rounding mode. VIR
/// ops have none: such an op stays a scalar op, which keeps it.
static bool hasRoundingMode(Operation *op) {
  auto rounding = dyn_cast<arith::ArithRoundingModeInterface>(op);
  return rounding && rounding.getRoundingModeAttr();
}

/// The vir.reduce kind (a vector::CombiningKind) of a binary arith op, which
/// is commutative.
static FailureOr<StringRef> getCombinerKind(Operation *combiner) {
  if (hasRoundingMode(combiner))
    return failure();
  return llvm::TypeSwitch<Operation *, FailureOr<StringRef>>(combiner)
      .Case<arith::AddFOp, arith::AddIOp>(
          [](auto) -> FailureOr<StringRef> { return StringRef("add"); })
      .Case<arith::MulFOp, arith::MulIOp>(
          [](auto) -> FailureOr<StringRef> { return StringRef("mul"); })
      .Case<arith::MaxNumFOp>(
          [](auto) -> FailureOr<StringRef> { return StringRef("maxnumf"); })
      .Case<arith::MinNumFOp>(
          [](auto) -> FailureOr<StringRef> { return StringRef("minnumf"); })
      .Case<arith::MaximumFOp>(
          [](auto) -> FailureOr<StringRef> { return StringRef("maximumf"); })
      .Case<arith::MinimumFOp>(
          [](auto) -> FailureOr<StringRef> { return StringRef("minimumf"); })
      .Case<arith::MaximumNumFOp>(
          [](auto) -> FailureOr<StringRef> { return StringRef("maximumnumf"); })
      .Case<arith::MinimumNumFOp>(
          [](auto) -> FailureOr<StringRef> { return StringRef("minimumnumf"); })
      .Case<arith::MaxSIOp>(
          [](auto) -> FailureOr<StringRef> { return StringRef("maxsi"); })
      .Case<arith::MinSIOp>(
          [](auto) -> FailureOr<StringRef> { return StringRef("minsi"); })
      .Case<arith::MaxUIOp>(
          [](auto) -> FailureOr<StringRef> { return StringRef("maxui"); })
      .Case<arith::MinUIOp>(
          [](auto) -> FailureOr<StringRef> { return StringRef("minui"); })
      .Case<arith::AndIOp>(
          [](auto) -> FailureOr<StringRef> { return StringRef("and"); })
      .Case<arith::OrIOp>(
          [](auto) -> FailureOr<StringRef> { return StringRef("or"); })
      .Case<arith::XOrIOp>(
          [](auto) -> FailureOr<StringRef> { return StringRef("xor"); })
      .Default([](Operation *) -> FailureOr<StringRef> { return failure(); });
}

/// The vir.reduce kind (a vector::CombiningKind) of the combiner of
/// `reduceOp`: one binary arith op of its two block arguments, in either
/// order (the ops are commutative), yielded.
static FailureOr<StringRef>
getSupportedReduceCombinerKind(linalg::ReduceOp reduceOp,
                               PatternRewriter &rewriter) {
  Block *body = reduceOp.getBody();
  if (!body || body->getNumArguments() != 2)
    return failure();

  auto yield = dyn_cast<linalg::YieldOp>(body->getTerminator());
  if (!yield || yield.getNumOperands() != 1)
    return failure();

  Operation *combiner = nullptr;
  for (Operation &inner : body->without_terminator()) {
    if (combiner)
      return failure();
    combiner = &inner;
  }
  if (!combiner || yield.getOperand(0) != combiner->getResult(0) ||
      combiner->getNumOperands() != 2)
    return failure();
  Value a = body->getArgument(0), b = body->getArgument(1);
  Value x = combiner->getOperand(0), y = combiner->getOperand(1);
  if (!((x == a && y == b) || (x == b && y == a)))
    return failure();

  return getCombinerKind(combiner);
}

static Value dimOrConstant(OpBuilder &builder, Location loc, Value memref,
                           int64_t dim);

/// Whether lowerReduceToScalarLoop lowers `reduceOp`: an element type of
/// isReducibleElementType, a combiner of getSupportedReduceCombinerKind,
/// and rank-1 -> rank-0 dimensions=[0], rank-2 -> rank-1
/// dimensions=[1], or with static shapes rank-2 -> rank-1 or rank-3 ->
/// rank-2 dimensions=[0]. The other reductions that keep the last dim go to
/// lowerReduceKeepingLastDim.
static bool hasScalarLoopReduceCase(linalg::ReduceOp reduceOp,
                                    PatternRewriter &rewriter) {
  if (!reduceOp.hasPureBufferSemantics() || reduceOp.getInputs().size() != 1 ||
      reduceOp.getInits().size() != 1)
    return false;
  auto inTy = dyn_cast<MemRefType>((*reduceOp.getInputs().begin()).getType());
  auto outTy = dyn_cast<MemRefType>((*reduceOp.getInits().begin()).getType());
  if (!inTy || !outTy || inTy.getElementType() != outTy.getElementType() ||
      !isReducibleElementType(inTy.getElementType()) ||
      failed(getSupportedReduceCombinerKind(reduceOp, rewriter)))
    return false;
  ArrayRef<int64_t> dims = reduceOp.getDimensions();
  ArrayRef<int64_t> in = inTy.getShape(), out = outTy.getShape();
  auto sameStatic = [](int64_t a, int64_t b) {
    return ShapedType::isDynamic(a) || ShapedType::isDynamic(b) || a == b;
  };
  if (dims.size() != 1)
    return false;
  if (inTy.getRank() == 1 && outTy.getRank() == 0)
    return dims[0] == 0;
  if (inTy.getRank() == 2 && outTy.getRank() == 1)
    return dims[0] == 1 ? sameStatic(in[0], out[0])
                        : inTy.hasStaticShape() && outTy.hasStaticShape() &&
                              in[1] == out[0];
  if (inTy.getRank() == 3 && outTy.getRank() == 2)
    return dims[0] == 0 && inTy.hasStaticShape() && outTy.hasStaticShape() &&
           in.drop_front() == out;
  return false;
}

/// A linalg.reduce that keeps the last dim (the reduced dims before it),
/// e.g. tensor<1x16x4x2100xf32> dimensions = [1]: vectorized along the last
/// dim, each output vector the elementwise combination (the combiner of the
/// body: one binary op of getSupportedReduceCombinerKind) of the input
/// vectors along the reduced dims, in their order. Every access is
/// contiguous and no reduction crosses lanes.
static LogicalResult lowerReduceKeepingLastDim(linalg::ReduceOp reduceOp,
                                               PatternRewriter &rewriter) {
  if (!reduceOp.hasPureBufferSemantics())
    return rewriter.notifyMatchFailure(reduceOp,
                                       "expected pure buffer semantics");
  if (reduceOp.getInputs().size() != 1 || reduceOp.getInits().size() != 1)
    return rewriter.notifyMatchFailure(
        reduceOp, "only single-input single-output reduce supported");
  Value input = *reduceOp.getInputs().begin();
  Value init = *reduceOp.getInits().begin();
  auto inTy = dyn_cast<MemRefType>(input.getType());
  auto outTy = dyn_cast<MemRefType>(init.getType());
  if (!inTy || !outTy ||
      !(isa<FloatType>(inTy.getElementType()) ||
        isa<IntegerType>(inTy.getElementType())) ||
      inTy.getElementType() != outTy.getElementType())
    return rewriter.notifyMatchFailure(
        reduceOp, "expected integer or float memrefs of one element type");
  int64_t rank = inTy.getRank();
  ArrayRef<int64_t> dims = reduceOp.getDimensions();
  if (rank < 2 || llvm::is_contained(dims, rank - 1))
    return rewriter.notifyMatchFailure(reduceOp, "the last dim is reduced");
  // the combiner: combine(input element, accumulator)
  Block *body = reduceOp.getBody();
  auto yield = cast<linalg::YieldOp>(body->getTerminator());
  Operation *combiner = yield.getNumOperands() == 1
                            ? yield.getOperand(0).getDefiningOp()
                            : nullptr;
  if (!combiner || combiner->getBlock() != body ||
      failed(getSupportedReduceCombinerKind(reduceOp, rewriter)))
    return rewriter.notifyMatchFailure(
        reduceOp, "expected a combiner of one binary op of the arguments");
  bool inputFirst = combiner->getOperand(0) == body->getArgument(0);
  if (!(inputFirst ? combiner->getOperand(1) == body->getArgument(1)
                   : combiner->getOperand(0) == body->getArgument(1) &&
                         combiner->getOperand(1) == body->getArgument(0)))
    return rewriter.notifyMatchFailure(
        reduceOp, "expected the combiner of the two block arguments");

  Location loc = reduceOp.getLoc();
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
  Type elemTy = inTy.getElementType();
  auto vecTy =
      buddy::vir::DynamicVectorType::get({ShapedType::kDynamic}, elemTy);
  SmallVector<Value> inIdx(rank, c0);
  // the kept dims before the last one: loops around the set_vl
  SmallVector<int64_t> outer;
  for (int64_t d = 0; d < rank - 1; ++d)
    if (!llvm::is_contained(dims, d))
      outer.push_back(d);
  auto outIdx = [&]() {
    SmallVector<Value> idx;
    for (int64_t d = 0; d < rank; ++d)
      if (!llvm::is_contained(dims, d))
        idx.push_back(inIdx[d]);
    return idx;
  };
  // the reduced dims, in their order, carrying the accumulator
  auto emitReduced = [&](auto &&self, OpBuilder &b, size_t i,
                         Value acc) -> Value {
    if (i == dims.size()) {
      Value v =
          buddy::vir::LoadOp::create(b, loc, vecTy, input, inIdx).getResult();
      OperationState state(loc, combiner->getName());
      state.addOperands(inputFirst ? ValueRange{v, acc} : ValueRange{acc, v});
      state.addTypes(vecTy);
      state.addAttributes(combiner->getAttrs());
      return b.create(state)->getResult(0);
    }
    Value ub = dimOrConstant(b, loc, input, dims[i]);
    auto loop = scf::ForOp::create(
        b, loc, c0, ub, c1, ValueRange{acc},
        [&](OpBuilder &lb, Location, Value iv, ValueRange args) {
          inIdx[dims[i]] = iv;
          scf::YieldOp::create(lb, loc, self(self, lb, i + 1, args[0]));
        });
    return loop.getResult(0);
  };
  auto emitOuter = [&](auto &&self, OpBuilder &b, size_t i) -> void {
    if (i == outer.size()) {
      Value n = dimOrConstant(b, loc, input, rank - 1);
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPoint(b.getInsertionBlock(), b.getInsertionPoint());
      buddy::vir::SetVLOp setVl = createSetVLRegion(rewriter, loc, n);
      Value acc =
          buddy::vir::LoadOp::create(rewriter, loc, vecTy, init, outIdx())
              .getResult();
      acc = emitReduced(emitReduced, rewriter, 0, acc);
      buddy::vir::StoreOp::create(rewriter, loc, acc, init, outIdx());
      vector::YieldOp::create(rewriter, loc);
      rewriter.setInsertionPointAfter(setVl);
      return;
    }
    Value ub = dimOrConstant(b, loc, input, outer[i]);
    scf::ForOp::create(b, loc, c0, ub, c1, ValueRange{},
                       [&](OpBuilder &lb, Location, Value iv, ValueRange) {
                         inIdx[outer[i]] = iv;
                         self(self, lb, i + 1);
                         scf::YieldOp::create(lb, loc);
                       });
  };
  emitOuter(emitOuter, rewriter, 0);
  rewriter.eraseOp(reduceOp);
  return success();
}

/// `reassoc` for the vir.reduce of `reduceOp` when its combiner (the one op
/// of its body, getSupportedReduceCombinerKind) has the reassoc fast-math
/// flag: the source allows its lanes to be combined in any order (an
/// unordered horizontal reduction, vfredusum on RVV, instead of an ordered
/// one, vfredosum). None otherwise: the reduction stays ordered.
static UnitAttr reassocOf(Operation *combiner, PatternRewriter &rewriter) {
  auto fm = dyn_cast<arith::ArithFastMathInterface>(combiner);
  if (!fm || !arith::bitEnumContainsAll(fm.getFastMathFlagsAttr().getValue(),
                                        arith::FastMathFlags::reassoc))
    return nullptr;
  return rewriter.getUnitAttr();
}

static UnitAttr reassocOf(linalg::ReduceOp reduceOp,
                          PatternRewriter &rewriter) {
  Block *body = reduceOp.getBody();
  if (!body || body->without_terminator().empty())
    return nullptr;
  return reassocOf(&body->front(), rewriter);
}

static LogicalResult lowerReduceToScalarLoop(linalg::ReduceOp reduceOp,
                                             PatternRewriter &rewriter) {
  if (!reduceOp.hasPureBufferSemantics())
    return rewriter.notifyMatchFailure(reduceOp,
                                       "expected pure buffer semantics");
  if (reduceOp.getInputs().size() != 1 || reduceOp.getInits().size() != 1)
    return rewriter.notifyMatchFailure(
        reduceOp, "only single-input single-output reduce supported");

  Value input = *reduceOp.getInputs().begin();
  Value init = *reduceOp.getInits().begin();
  auto inTy = dyn_cast<MemRefType>(input.getType());
  auto outTy = dyn_cast<MemRefType>(init.getType());
  if (!inTy || !outTy)
    return rewriter.notifyMatchFailure(reduceOp, "expected memref operands");
  if (inTy.getElementType() != outTy.getElementType() ||
      !isReducibleElementType(inTy.getElementType()))
    return rewriter.notifyMatchFailure(
        reduceOp, "expected an integer or f16/f32/f64 element type");

  auto combinerKind = getSupportedReduceCombinerKind(reduceOp, rewriter);
  if (failed(combinerKind))
    return rewriter.notifyMatchFailure(
        reduceOp, "expected a combiner of one binary arith op of the "
                  "arguments, yielded");

  ArrayRef<int64_t> dims = reduceOp.getDimensions();

  Location loc = reduceOp.getLoc();
  rewriter.setInsertionPoint(reduceOp);
  Value lower = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value step = arith::ConstantIndexOp::create(rewriter, loc, 1);

  // Case A: rank-1 -> rank-0, dimensions = [0].
  // Reduce the full 1D buffer into a scalar accumulator.
  if (inTy.getRank() == 1 && outTy.getRank() == 0) {
    if (dims.size() != 1 || dims[0] != 0)
      return rewriter.notifyMatchFailure(
          reduceOp, "rank-1 -> rank-0 reduction requires dimensions=[0]");

    Value n = memref::DimOp::create(rewriter, loc, input, 0);
    Type elemTy = inTy.getElementType();
    auto accBufTy = MemRefType::get({}, elemTy);
    Value accBuf = memref::AllocaOp::create(rewriter, loc, accBufTy);
    Value initVal = memref::LoadOp::create(rewriter, loc, init, ValueRange{});
    memref::StoreOp::create(rewriter, loc, initVal, accBuf, ValueRange{});

    auto setVl = createSetVLRegion(rewriter, loc, n);
    auto vecTy =
        buddy::vir::DynamicVectorType::get({ShapedType::kDynamic}, elemTy);
    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value loaded =
        buddy::vir::LoadOp::create(rewriter, loc, vecTy, input, ValueRange{c0})
            .getResult();
    Value acc = memref::LoadOp::create(rewriter, loc, accBuf, ValueRange{});
    Value reduced =
        buddy::vir::ReduceOp::create(rewriter, loc, elemTy, loaded, acc,
                                     rewriter.getStringAttr(*combinerKind),
                                     reassocOf(reduceOp, rewriter))
            .getResult();
    memref::StoreOp::create(rewriter, loc, reduced, accBuf, ValueRange{});
    vector::YieldOp::create(rewriter, loc);

    rewriter.setInsertionPointAfter(setVl);
    Value finalVal =
        memref::LoadOp::create(rewriter, loc, accBuf, ValueRange{});
    memref::StoreOp::create(rewriter, loc, finalVal, init, ValueRange{});
    rewriter.eraseOp(reduceOp);
    return success();
  }

  // Case B: rank-2 -> rank-1, dimensions = [1].
  // Reduce each row of the MxN input into one output element.
  if (inTy.getRank() == 2 && outTy.getRank() == 1) {
    if (dims.size() != 1)
      return rewriter.notifyMatchFailure(
          reduceOp, "rank-2 -> rank-1 reduction requires one dimension");

    int64_t inStaticM = inTy.getShape()[0];
    int64_t inStaticN = inTy.getShape()[1];
    int64_t outStaticM = outTy.getShape()[0];
    Type elemTy = inTy.getElementType();
    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);

    if (dims[0] == 1) {
      if (!ShapedType::isDynamic(inStaticM) &&
          !ShapedType::isDynamic(outStaticM) && inStaticM != outStaticM) {
        return rewriter.notifyMatchFailure(
            reduceOp, "input/output leading dimension mismatch");
      }

      Value upperM = memref::DimOp::create(rewriter, loc, input, 0);
      Value upperN = memref::DimOp::create(rewriter, loc, input, 1);
      // (a parallel iterator of the op: each row has an output of its own)
      auto outerLoop =
          scf::ParallelOp::create(rewriter, loc, lower, upperM, step);

      {
        OpBuilder::InsertionGuard g(rewriter);
        rewriter.setInsertionPointToStart(outerLoop.getBody());
        Value i = outerLoop.getInductionVars()[0];
        auto accBufTy = MemRefType::get({}, elemTy);
        Value accBuf = memref::AllocaOp::create(rewriter, loc, accBufTy);
        Value initVal =
            memref::LoadOp::create(rewriter, loc, init, ValueRange{i});
        memref::StoreOp::create(rewriter, loc, initVal, accBuf, ValueRange{});

        auto setVl =
            buddy::vir::SetVLOp::create(rewriter, loc, /*results=*/TypeRange{},
                                        /*operands=*/ValueRange{upperN});
        Region &region = setVl.getRegion();
        Block &block = region.emplaceBlock();
        rewriter.setInsertionPointToStart(&block);

        auto vecTy =
            buddy::vir::DynamicVectorType::get({ShapedType::kDynamic}, elemTy);
        Value row = buddy::vir::LoadOp::create(rewriter, loc, vecTy, input,
                                               ValueRange{i, c0})
                        .getResult();
        Value acc = memref::LoadOp::create(rewriter, loc, accBuf, ValueRange{});
        Value reduced =
            buddy::vir::ReduceOp::create(rewriter, loc, elemTy, row, acc,
                                         rewriter.getStringAttr(*combinerKind),
                                         reassocOf(reduceOp, rewriter))
                .getResult();
        memref::StoreOp::create(rewriter, loc, reduced, accBuf, ValueRange{});
        vector::YieldOp::create(rewriter, loc);

        rewriter.setInsertionPointAfter(setVl);
        Value finalVal =
            memref::LoadOp::create(rewriter, loc, accBuf, ValueRange{});
        memref::StoreOp::create(rewriter, loc, finalVal, init, ValueRange{i});
      }

      rewriter.eraseOp(reduceOp);
      return success();
    }

    // Case C: rank-2 -> rank-1, dimensions = [0].
    // First transpose MxN -> NxM so reducing the original leading dimension
    // becomes a reduction across one transposed row. The transpose view has a
    // non-unit stride on the minor dimension, so we materialize it into a
    // contiguous NxM scratch buffer before lowering further; otherwise
    // -lower-vir-to-vector would reject the eventual vector.load because the
    // innermost dimension would not be unit-stride.
    if (dims[0] == 0) {
      int64_t outStaticN = outTy.getShape()[0];
      if (ShapedType::isDynamic(inStaticM) ||
          ShapedType::isDynamic(inStaticN) ||
          ShapedType::isDynamic(outStaticN)) {
        return rewriter.notifyMatchFailure(
            reduceOp, "rank-2 -> rank-1 dimensions=[0] requires static M/N");
      }
      if (inStaticN != outStaticN)
        return rewriter.notifyMatchFailure(
            reduceOp, "input/output trailing dimension mismatch");

      Value upperN = arith::ConstantIndexOp::create(rewriter, loc, inStaticN);
      Value upperM = arith::ConstantIndexOp::create(rewriter, loc, inStaticM);
      SmallVector<int64_t> permutation = {1, 0};
      auto permutationMap =
          AffineMap::getPermutationMap(permutation, rewriter.getContext());
      Value transposed = memref::TransposeOp::create(
          rewriter, loc, input, AffineMapAttr::get(permutationMap));
      auto scratchTy = MemRefType::get({inStaticN, inStaticM}, elemTy);
      Value scratch = memref::AllocOp::create(rewriter, loc, scratchTy);
      memref::CopyOp::create(rewriter, loc, transposed, scratch);
      auto outerLoop = scf::ForOp::create(rewriter, loc, lower, upperN, step);

      {
        OpBuilder::InsertionGuard g(rewriter);
        rewriter.setInsertionPointToStart(outerLoop.getBody());
        Value j = outerLoop.getInductionVar();
        auto accBufTy = MemRefType::get({}, elemTy);
        Value accBuf = memref::AllocaOp::create(rewriter, loc, accBufTy);
        Value initVal =
            memref::LoadOp::create(rewriter, loc, init, ValueRange{j});
        memref::StoreOp::create(rewriter, loc, initVal, accBuf, ValueRange{});

        auto setVl =
            buddy::vir::SetVLOp::create(rewriter, loc, /*results=*/TypeRange{},
                                        /*operands=*/ValueRange{upperM});
        Region &region = setVl.getRegion();
        Block &block = region.emplaceBlock();
        rewriter.setInsertionPointToStart(&block);

        auto vecTy =
            buddy::vir::DynamicVectorType::get({ShapedType::kDynamic}, elemTy);
        Value col = buddy::vir::LoadOp::create(rewriter, loc, vecTy, scratch,
                                               ValueRange{j, c0})
                        .getResult();
        Value acc = memref::LoadOp::create(rewriter, loc, accBuf, ValueRange{});
        Value reduced =
            buddy::vir::ReduceOp::create(rewriter, loc, elemTy, col, acc,
                                         rewriter.getStringAttr(*combinerKind),
                                         reassocOf(reduceOp, rewriter))
                .getResult();
        memref::StoreOp::create(rewriter, loc, reduced, accBuf, ValueRange{});
        vector::YieldOp::create(rewriter, loc);

        rewriter.setInsertionPointAfter(setVl);
        Value finalVal =
            memref::LoadOp::create(rewriter, loc, accBuf, ValueRange{});
        memref::StoreOp::create(rewriter, loc, finalVal, init, ValueRange{j});
      }
      memref::DeallocOp::create(rewriter, loc, scratch);

      rewriter.eraseOp(reduceOp);
      return success();
    }

    return rewriter.notifyMatchFailure(
        reduceOp, "rank-2 -> rank-1 reduction requires dimensions=[0] or [1]");
  }

  // Case D: rank-3 -> rank-2, dimensions = [0].
  // Transpose MxNxK -> NxKxM so reducing the original leading dimension becomes
  // a reduction across one contiguous length-M slice per (j, k). The transpose
  // view is still strided on the minor dimension, so we materialize it into a
  // contiguous NxKxM scratch buffer; otherwise -lower-vir-to-vector would
  // reject the eventual vector.load because the innermost dimension would not
  // be unit-stride.
  if (inTy.getRank() == 3 && outTy.getRank() == 2) {
    if (dims.size() != 1 || dims[0] != 0)
      return rewriter.notifyMatchFailure(
          reduceOp, "rank-3 -> rank-2 reduction requires dimensions=[0]");

    int64_t inStaticM = inTy.getShape()[0];
    int64_t inStaticN = inTy.getShape()[1];
    int64_t inStaticK = inTy.getShape()[2];
    int64_t outStaticN = outTy.getShape()[0];
    int64_t outStaticK = outTy.getShape()[1];
    if (ShapedType::isDynamic(inStaticM) || ShapedType::isDynamic(inStaticN) ||
        ShapedType::isDynamic(inStaticK) || ShapedType::isDynamic(outStaticN) ||
        ShapedType::isDynamic(outStaticK)) {
      return rewriter.notifyMatchFailure(
          reduceOp, "rank-3 -> rank-2 dimensions=[0] requires static M/N/K");
    }
    if (inStaticN != outStaticN || inStaticK != outStaticK)
      return rewriter.notifyMatchFailure(
          reduceOp, "input/output trailing dimensions mismatch");

    Type elemTy = inTy.getElementType();
    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value upperN = arith::ConstantIndexOp::create(rewriter, loc, inStaticN);
    Value upperK = arith::ConstantIndexOp::create(rewriter, loc, inStaticK);
    Value upperM = arith::ConstantIndexOp::create(rewriter, loc, inStaticM);
    SmallVector<int64_t> permutation = {1, 2, 0};
    auto permutationMap =
        AffineMap::getPermutationMap(permutation, rewriter.getContext());

    Value transposed = memref::TransposeOp::create(
        rewriter, loc, input, AffineMapAttr::get(permutationMap));
    auto scratchTy = MemRefType::get({inStaticN, inStaticK, inStaticM}, elemTy);
    Value scratch = memref::AllocOp::create(rewriter, loc, scratchTy);
    memref::CopyOp::create(rewriter, loc, transposed, scratch);
    auto outerLoop = scf::ForOp::create(rewriter, loc, lower, upperN, step);

    {
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(outerLoop.getBody());
      Value j = outerLoop.getInductionVar();
      auto innerLoop = scf::ForOp::create(rewriter, loc, lower, upperK, step);

      {
        OpBuilder::InsertionGuard innerGuard(rewriter);
        rewriter.setInsertionPointToStart(innerLoop.getBody());
        Value k = innerLoop.getInductionVar();
        auto accBufTy = MemRefType::get({}, elemTy);
        Value accBuf = memref::AllocaOp::create(rewriter, loc, accBufTy);
        Value initVal =
            memref::LoadOp::create(rewriter, loc, init, ValueRange{j, k});
        memref::StoreOp::create(rewriter, loc, initVal, accBuf, ValueRange{});

        auto setVl =
            buddy::vir::SetVLOp::create(rewriter, loc, /*results=*/TypeRange{},
                                        /*operands=*/ValueRange{upperM});
        Region &region = setVl.getRegion();
        Block &block = region.emplaceBlock();
        rewriter.setInsertionPointToStart(&block);

        auto vecTy =
            buddy::vir::DynamicVectorType::get({ShapedType::kDynamic}, elemTy);
        Value slice = buddy::vir::LoadOp::create(rewriter, loc, vecTy, scratch,
                                                 ValueRange{j, k, c0})
                          .getResult();
        Value acc = memref::LoadOp::create(rewriter, loc, accBuf, ValueRange{});
        Value reduced =
            buddy::vir::ReduceOp::create(rewriter, loc, elemTy, slice, acc,
                                         rewriter.getStringAttr(*combinerKind),
                                         reassocOf(reduceOp, rewriter))
                .getResult();
        memref::StoreOp::create(rewriter, loc, reduced, accBuf, ValueRange{});
        vector::YieldOp::create(rewriter, loc);

        rewriter.setInsertionPointAfter(setVl);
        Value finalVal =
            memref::LoadOp::create(rewriter, loc, accBuf, ValueRange{});
        memref::StoreOp::create(rewriter, loc, finalVal, init,
                                ValueRange{j, k});
      }
    }
    memref::DeallocOp::create(rewriter, loc, scratch);

    rewriter.eraseOp(reduceOp);
    return success();
  }

  return rewriter.notifyMatchFailure(
      reduceOp,
      "only rank-1 -> rank-0 (dimensions=[0]) and rank-2 -> rank-1 "
      "(dimensions=[1] or static-shape dimensions=[0]) plus static-shape "
      "rank-3 -> rank-2 (dimensions=[0]) reductions are supported");
}

static LogicalResult
lowerIndexOnlyGenericToScalarLoop(linalg::LinalgOp linalgOp,
                                  PatternRewriter &rewriter) {
  auto genericOp = dyn_cast<linalg::GenericOp>(linalgOp.getOperation());
  if (!genericOp)
    return rewriter.notifyMatchFailure(
        linalgOp, "index-only fallback expects linalg.generic");
  if (genericOp.getNumLoops() != 1)
    return rewriter.notifyMatchFailure(genericOp,
                                       "only 1D index-only generic supported");
  auto itTy = genericOp.getIteratorTypesArray()[0];
  if (!linalg::isParallelIterator(itTy))
    return rewriter.notifyMatchFailure(genericOp,
                                       "only parallel iterator supported");
  if (genericOp.getNumDpsInputs() != 0 || genericOp.getNumDpsInits() != 1)
    return rewriter.notifyMatchFailure(
        genericOp, "only outs-only single-output generic supported");

  OpOperand *initOpd = genericOp.getDpsInitOperand(0);
  auto outTy = dyn_cast<MemRefType>(initOpd->get().getType());
  if (!outTy || outTy.getRank() != 1)
    return rewriter.notifyMatchFailure(genericOp,
                                       "output must be rank-1 memref");
  Type outElemTy = outTy.getElementType();
  if (!outElemTy.isIndex() && !isa<IntegerType>(outElemTy))
    return rewriter.notifyMatchFailure(
        genericOp, "output element type must be index or integer");

  Block &body = genericOp.getRegion().front();
  auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
  if (!yield || yield.getNumOperands() != 1)
    return rewriter.notifyMatchFailure(genericOp,
                                       "unexpected generic terminator");

  Value yielded = yield.getOperand(0);
  linalg::IndexOp idxOp = nullptr;
  arith::IndexCastOp castOp = nullptr;

  for (Operation &inner : body.without_terminator()) {
    if (auto idx = dyn_cast<linalg::IndexOp>(inner)) {
      if (idx.getDim() != 0)
        return rewriter.notifyMatchFailure(genericOp,
                                           "only linalg.index 0 supported");
      idxOp = idx;
      continue;
    }
    if (auto cast = dyn_cast<arith::IndexCastOp>(inner)) {
      castOp = cast;
      continue;
    }
    return rewriter.notifyMatchFailure(
        genericOp, (Twine("unsupported op in index-only generic fallback: ") +
                    inner.getName().getStringRef())
                       .str());
  }
  if (!idxOp)
    return rewriter.notifyMatchFailure(genericOp, "missing linalg.index");
  if (yielded != idxOp.getResult() &&
      (!castOp || yielded != castOp.getResult() || castOp.getIn() != idxOp)) {
    return rewriter.notifyMatchFailure(
        genericOp, "yield must be index or index_cast(index)");
  }

  Location loc = genericOp.getLoc();
  rewriter.setInsertionPoint(genericOp);
  Value out = initOpd->get();
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
  Value n = memref::DimOp::create(rewriter, loc, out, 0);
  auto loop = scf::ForOp::create(rewriter, loc, c0, n, c1);
  {
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPointToStart(loop.getBody());
    Value iv = loop.getInductionVar();
    Value storeVal = iv;
    if (!outElemTy.isIndex()) {
      storeVal = arith::IndexCastOp::create(rewriter, loc, outElemTy, iv);
    }
    memref::StoreOp::create(rewriter, loc, storeVal, out, ValueRange{iv});
  }
  rewriter.eraseOp(genericOp);
  return success();
}

static bool isScalarCastOp(Operation &op) {
  return isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp, arith::ExtFOp,
             arith::TruncFOp, arith::SIToFPOp, arith::UIToFPOp, arith::FPToSIOp,
             arith::FPToUIOp, arith::BitcastOp, arith::IndexCastOp,
             arith::IndexCastUIOp>(op);
}

static bool isVectorizableFloatCastOp(Operation &op) {
  return isa<arith::ExtFOp, arith::TruncFOp>(op) && !hasRoundingMode(&op);
}

static LogicalResult
lowerSimpleCastGenericToScalarLoop(linalg::LinalgOp linalgOp,
                                   PatternRewriter &rewriter) {
  auto genericOp = dyn_cast<linalg::GenericOp>(linalgOp.getOperation());
  if (!genericOp)
    return rewriter.notifyMatchFailure(linalgOp,
                                       "cast fallback expects linalg.generic");
  if (genericOp.getNumLoops() != 1)
    return rewriter.notifyMatchFailure(genericOp, "only 1D generic supported");
  auto itTy = genericOp.getIteratorTypesArray()[0];
  if (!linalg::isParallelIterator(itTy))
    return rewriter.notifyMatchFailure(genericOp,
                                       "only parallel iterator supported");
  if (genericOp.getNumDpsInits() != 1)
    return rewriter.notifyMatchFailure(genericOp,
                                       "only single-output generic supported");

  auto is1DIdentityMap = [](AffineMap map) {
    return map.getNumDims() == 1 && map.getNumSymbols() == 0 &&
           map.getNumResults() == 1 && map.getResult(0).isFunctionOfDim(0);
  };
  for (AffineMap map : genericOp.getIndexingMapsArray()) {
    if (!is1DIdentityMap(map))
      return failure();
  }

  OpOperand *outOpd = genericOp.getDpsInitOperand(0);
  auto outTy = dyn_cast<MemRefType>(outOpd->get().getType());
  if (!outTy || outTy.getRank() != 1)
    return rewriter.notifyMatchFailure(genericOp,
                                       "output must be rank-1 memref");

  Block &body = genericOp.getRegion().front();
  auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
  if (!yield || yield.getNumOperands() != 1)
    return rewriter.notifyMatchFailure(genericOp,
                                       "unexpected generic terminator");
  Operation *castOp = nullptr;
  for (Operation &inner : body.without_terminator()) {
    if (castOp || !isScalarCastOp(inner))
      return failure();
    castOp = &inner;
  }
  if (!castOp || yield.getOperand(0) != castOp->getResult(0))
    return failure();

  Location loc = genericOp.getLoc();
  rewriter.setInsertionPoint(genericOp);
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
  Value upper = memref::DimOp::create(rewriter, loc, outOpd->get(), 0);
  auto loop = scf::ForOp::create(rewriter, loc, c0, upper, c1);
  {
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPointToStart(loop.getBody());
    Value iv = loop.getInductionVar();
    DenseMap<Value, Value> bbArgMap;
    for (OpOperand *opOperand : genericOp.getOpOperandsMatchingBBargs()) {
      Value bbArg = genericOp.getMatchingBlockArgument(opOperand);
      Value mapped;
      if (genericOp.isScalar(opOperand)) {
        mapped = opOperand->get();
      } else {
        mapped = memref::LoadOp::create(rewriter, loc, opOperand->get(), iv);
      }
      bbArgMap[bbArg] = mapped;
    }

    SmallVector<Value> newOperands;
    newOperands.reserve(castOp->getNumOperands());
    for (Value operand : castOp->getOperands()) {
      if (!bbArgMap.contains(operand))
        return rewriter.notifyMatchFailure(
            genericOp, "unsupported operand in cast fallback");
      newOperands.push_back(bbArgMap.lookup(operand));
    }
    OperationState state(loc, castOp->getName().getStringRef());
    state.addOperands(newOperands);
    state.addTypes(castOp->getResultTypes());
    state.addAttributes(castOp->getAttrs());
    Operation *newCast = rewriter.create(state);
    memref::StoreOp::create(rewriter, loc, newCast->getResult(0), outOpd->get(),
                            iv);
  }
  rewriter.eraseOp(genericOp);
  return success();
}

static bool isSupportedGenericBodyOp(Operation &inner) {
  if (hasRoundingMode(&inner))
    return false;
  return isa<arith::ConstantOp, arith::AddFOp, arith::AddIOp, arith::SubFOp,
             arith::SubIOp, arith::MulFOp, arith::MulIOp, arith::DivFOp,
             arith::DivSIOp, arith::DivUIOp, arith::RemSIOp, arith::RemUIOp,
             arith::NegFOp, arith::CmpFOp, arith::CmpIOp, arith::SelectOp,
             arith::AndIOp, arith::OrIOp, arith::XOrIOp, arith::ShLIOp,
             arith::ShRUIOp, arith::ShRSIOp, arith::MaximumFOp,
             arith::MinimumFOp, arith::MaxSIOp, arith::MinSIOp, arith::MaxUIOp,
             arith::MinUIOp, arith::MaxNumFOp, arith::MinNumFOp, math::ExpOp,
             math::LogOp, math::AbsFOp, math::CeilOp, math::FloorOp,
             math::RoundOp, math::SqrtOp, math::RsqrtOp, math::TanhOp,
             math::ErfOp, math::PowFOp>(inner);
}

static buddy::vir::SetVLOp createSetVLRegion(PatternRewriter &rewriter,
                                             Location loc, Value vlVal) {
  auto setVl = buddy::vir::SetVLOp::create(
      rewriter, loc, /*results=*/TypeRange{}, /*operands=*/ValueRange{vlVal});
  Region &region = setVl.getRegion();
  Block &block = region.emplaceBlock();
  rewriter.setInsertionPointToStart(&block);
  return setVl;
}

static LogicalResult lowerMatmulToVIR(linalg::MatmulOp matmulOp,
                                      PatternRewriter &rewriter) {
  if (!matmulOp.hasPureBufferSemantics())
    return rewriter.notifyMatchFailure(matmulOp,
                                       "expected pure buffer semantics");

  Location loc = matmulOp.getLoc();
  Value a = matmulOp.getInputs()[0];
  Value b = matmulOp.getInputs()[1];
  Value c = matmulOp.getOutputs()[0];

  auto aTy = dyn_cast<MemRefType>(a.getType());
  auto bTy = dyn_cast<MemRefType>(b.getType());
  auto cTy = dyn_cast<MemRefType>(c.getType());
  if (!aTy || !bTy || !cTy)
    return rewriter.notifyMatchFailure(matmulOp, "expected memref operands");
  if (aTy.getRank() != 2 || bTy.getRank() != 2 || cTy.getRank() != 2)
    return rewriter.notifyMatchFailure(matmulOp, "expected rank-2 memrefs");

  // Floats: one element type, multiply-adds with one rounding (vir.fma).
  // Integers: A and B of one type, extended to the type of C, as wide or
  // wider (the cast of the matmul: sign- or zero-extended), then multiplied
  // and added (exact), e.g. i8 x i8 -> i32; for an i1 C, and-ed and or-ed,
  // as linalg.matmul does booleans.
  Type elemTy = cTy.getElementType();
  Type inElemTy = aTy.getElementType();
  if (inElemTy != bTy.getElementType())
    return rewriter.notifyMatchFailure(matmulOp,
                                       "A and B element types must match");
  bool isInt = isa<IntegerType>(elemTy);
  if (isInt) {
    if (!isa<IntegerType>(inElemTy) ||
        inElemTy.getIntOrFloatBitWidth() > elemTy.getIntOrFloatBitWidth())
      return rewriter.notifyMatchFailure(
          matmulOp, "expected integer inputs no wider than the output");
  } else if (!isa<FloatType>(elemTy) || inElemTy != elemTy) {
    return rewriter.notifyMatchFailure(
        matmulOp, "expected floats of one element type or integers");
  }
  bool zeroExtend = matmulOp.getCast() == linalg::TypeFn::cast_unsigned;

  // Vectorize along N (the last dimension of B/C).
  Value n = memref::DimOp::create(rewriter, loc, c, 1);

  // Determine M/K, before the region (lower-vir-to-vector lowers the ops of
  // the region, a memref.dim there too, which the loop bounds then used).
  // Prefer static when available, otherwise take dim from memref.
  Value mVal;
  if (!ShapedType::isDynamic(cTy.getShape()[0])) {
    mVal = arith::ConstantIndexOp::create(rewriter, loc, cTy.getShape()[0]);
  } else {
    mVal = memref::DimOp::create(rewriter, loc, c, 0);
  }

  Value kVal;
  if (!ShapedType::isDynamic(aTy.getShape()[1])) {
    kVal = arith::ConstantIndexOp::create(rewriter, loc, aTy.getShape()[1]);
  } else {
    kVal = memref::DimOp::create(rewriter, loc, a, 1);
  }

  // Create vir.set_vl region to host vector code.
  buddy::vir::SetVLOp setVl = createSetVLRegion(rewriter, loc, n);

  // Constants used inside the region.
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);

  auto vecTy =
      buddy::vir::DynamicVectorType::get({ShapedType::kDynamic}, elemTy);
  auto inVecTy =
      buddy::vir::DynamicVectorType::get({ShapedType::kDynamic}, inElemTy);
  // an integer (or a dynamic vector of them) of the input type extended to
  // the output type
  auto extend = [&](OpBuilder &bld, Location l, Type to, Value v) -> Value {
    if (v.getType() == to)
      return v;
    if (isa<buddy::vir::DynamicVectorType>(to))
      return zeroExtend ? Value(buddy::vir::ExtUIOp::create(bld, l, to, v))
                        : Value(buddy::vir::ExtSIOp::create(bld, l, to, v));
    if (zeroExtend)
      return arith::ExtUIOp::create(bld, l, to, v);
    return arith::ExtSIOp::create(bld, l, to, v);
  };

  auto loopM = affine::AffineForOp::create(
      rewriter, loc, ValueRange{c0}, rewriter.getDimIdentityMap(),
      ValueRange{mVal}, rewriter.getDimIdentityMap(), /*step=*/1,
      /*iterArgs=*/ValueRange{},
      [&](OpBuilder &bld, Location bodyLoc, Value i, ValueRange) {
        OpBuilder &builder = bld;
        // acc = load(C[i, 0:]) as a vector along N.
        Value acc = buddy::vir::LoadOp::create(builder, bodyLoc, vecTy, c,
                                               ValueRange{i, c0})
                        .getResult();

        auto loopK = affine::AffineForOp::create(
            builder, bodyLoc, ValueRange{c0}, rewriter.getDimIdentityMap(),
            ValueRange{kVal}, rewriter.getDimIdentityMap(), /*step=*/1,
            /*iterArgs=*/ValueRange{acc},
            [&](OpBuilder &kb, Location kLoc, Value k, ValueRange iterArgs) {
              OpBuilder &builderK = kb;
              Value accIn = iterArgs[0];
              // aScalar = A[i, k]
              Value aScalar =
                  memref::LoadOp::create(builderK, kLoc, a, ValueRange{i, k});
              aScalar = extend(builderK, kLoc, elemTy, aScalar);
              // aVec = broadcast(aScalar)
              Value aVec = buddy::vir::BroadcastOp::create(builderK, kLoc,
                                                           vecTy, aScalar)
                               .getResult();
              // bVec = load(B[k, 0:]) as a vector along N.
              Value bVec = buddy::vir::LoadOp::create(builderK, kLoc, inVecTy,
                                                      b, ValueRange{k, c0})
                               .getResult();
              bVec = extend(builderK, kLoc, vecTy, bVec);
              // accOut = fma(aVec, bVec, accIn); for integers
              // accIn + aVec * bVec, for i1 accIn | (aVec & bVec), as
              // linalg.matmul computes booleans (its add and mul of i1)
              Value accOut;
              if (elemTy.isInteger(1))
                accOut = arith::OrIOp::create(
                    builderK, kLoc, accIn,
                    arith::AndIOp::create(builderK, kLoc, aVec, bVec));
              else if (isInt)
                accOut = arith::AddIOp::create(
                    builderK, kLoc, accIn,
                    arith::MulIOp::create(builderK, kLoc, aVec, bVec));
              else
                accOut = buddy::vir::FMAOp::create(builderK, kLoc, vecTy, aVec,
                                                   bVec, accIn);
              affine::AffineYieldOp::create(builderK, kLoc, accOut);
            });
        Value finalAcc = loopK.getResult(0);

        // store acc back to C[i, 0:].
        buddy::vir::StoreOp::create(builder, bodyLoc, finalAcc, c,
                                    ValueRange{i, c0});
        affine::AffineYieldOp::create(builder, bodyLoc);
      });
  (void)loopM;

  // Close the set_vl region.
  vector::YieldOp::create(rewriter, loc);

  rewriter.replaceOp(matmulOp, setVl.getResults());
  return success();
}

static Value dimOrConstant(OpBuilder &builder, Location loc, Value memref,
                           int64_t dim) {
  auto ty = cast<MemRefType>(memref.getType());
  int64_t staticDim = ty.getShape()[dim];
  if (!ShapedType::isDynamic(staticDim))
    return arith::ConstantIndexOp::create(builder, loc, staticDim);
  return memref::DimOp::create(builder, loc, memref, dim);
}

static SmallVector<Value> makeAffineMapResults(OpBuilder &builder, Location loc,
                                               AffineMap map, ValueRange ivs) {
  SmallVector<Value> results;
  SmallVector<OpFoldResult> ofrs;
  ofrs.reserve(ivs.size());
  for (Value iv : ivs)
    ofrs.push_back(iv);
  results.reserve(map.getNumResults());
  for (AffineExpr expr : map.getResults()) {
    auto singleResultMap =
        AffineMap::get(map.getNumDims(), map.getNumSymbols(), expr);
    results.push_back(
        affine::makeComposedAffineApply(builder, loc, singleResultMap, ofrs));
  }
  return results;
}

static LogicalResult touchFirstOutputWithVIR(Operation *sourceOp,
                                             PatternRewriter &rewriter,
                                             Value output) {
  auto outTy = dyn_cast<MemRefType>(output.getType());
  if (!outTy || outTy.getRank() == 0)
    return success();

  Location loc = sourceOp->getLoc();
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
  Value vl = dimOrConstant(rewriter, loc, output, outTy.getRank() - 1);
  buddy::vir::SetVLOp setVl = createSetVLRegion(rewriter, loc, vl);

  SmallVector<Value> indices(outTy.getRank(), c0);
  auto emitAtDepth = [&](auto &&emitAtDepth, unsigned depth) -> void {
    if (depth == static_cast<unsigned>(outTy.getRank() - 1)) {
      auto vecTy = buddy::vir::DynamicVectorType::get({ShapedType::kDynamic},
                                                      outTy.getElementType());
      Value vec =
          buddy::vir::LoadOp::create(rewriter, loc, vecTy, output, indices)
              .getResult();
      buddy::vir::StoreOp::create(rewriter, loc, vec, output, indices);
      return;
    }
    Value upper = dimOrConstant(rewriter, loc, output, depth);
    auto loop = scf::ForOp::create(rewriter, loc, c0, upper, c1);
    {
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(loop.getBody());
      indices[depth] = loop.getInductionVar();
      emitAtDepth(emitAtDepth, depth + 1);
    }
  };
  emitAtDepth(emitAtDepth, 0);
  vector::YieldOp::create(rewriter, loc);
  rewriter.setInsertionPointAfter(setVl);
  return success();
}

static LogicalResult
lowerGenericToScalarLoopsWithVIRMarker(linalg::LinalgOp genericOp,
                                       PatternRewriter &rewriter) {
  if (!genericOp.hasPureBufferSemantics())
    return rewriter.notifyMatchFailure(genericOp,
                                       "expected pure buffer semantics");
  if (genericOp.getNumDpsInits() == 0)
    return rewriter.notifyMatchFailure(genericOp, "expected an output");

  Location loc = genericOp.getLoc();
  SmallVector<Value> lbs;
  SmallVector<Value> ubs;
  SmallVector<Value> steps;
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
  for (int64_t i = 0, e = genericOp.getNumLoops(); i < e; ++i) {
    lbs.push_back(c0);
    steps.push_back(c1);
    int64_t staticSize = genericOp.getStaticLoopRanges()[i];
    if (!ShapedType::isDynamic(staticSize)) {
      ubs.push_back(arith::ConstantIndexOp::create(rewriter, loc, staticSize));
      continue;
    }
    Value operand;
    unsigned operandDimPos = 0;
    if (failed(genericOp.mapIterationSpaceDimToOperandDim(i, operand,
                                                          operandDimPos)))
      return rewriter.notifyMatchFailure(genericOp,
                                         "cannot derive dynamic loop bound");
    ubs.push_back(memref::DimOp::create(rewriter, loc, operand, operandDimPos));
  }

  rewriter.setInsertionPoint(genericOp);
  SmallVector<Value> ivs;
  auto emitLoopNest = [&](auto &&emitLoopNest,
                          unsigned depth) -> LogicalResult {
    if (depth == genericOp.getNumLoops()) {
      IRMapping mapper;
      for (OpOperand *opOperand : genericOp.getOpOperandsMatchingBBargs()) {
        BlockArgument bbArg = genericOp.getMatchingBlockArgument(opOperand);
        if (genericOp.isScalar(opOperand)) {
          mapper.map(bbArg, opOperand->get());
          continue;
        }
        AffineMap map = genericOp.getMatchingIndexingMap(opOperand);
        SmallVector<Value> indices =
            makeAffineMapResults(rewriter, loc, map, ivs);
        Value loaded =
            memref::LoadOp::create(rewriter, loc, opOperand->get(), indices);
        mapper.map(bbArg, loaded);
      }

      Block &body = *genericOp.getBlock();
      auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
      if (!yield)
        return rewriter.notifyMatchFailure(genericOp, "expected linalg.yield");

      for (Operation &inner : body.without_terminator()) {
        if (auto indexOp = dyn_cast<linalg::IndexOp>(inner)) {
          mapper.map(indexOp.getResult(), ivs[indexOp.getDim()]);
          continue;
        }
        rewriter.clone(inner, mapper);
      }

      for (auto [idx, yielded] : llvm::enumerate(yield.getOperands())) {
        OpOperand *init = genericOp.getDpsInitOperand(idx);
        AffineMap map = genericOp.getMatchingIndexingMap(init);
        SmallVector<Value> indices =
            makeAffineMapResults(rewriter, loc, map, ivs);
        memref::StoreOp::create(rewriter, loc, mapper.lookup(yielded),
                                init->get(), indices);
      }
      return success();
    }

    auto loop =
        scf::ForOp::create(rewriter, loc, lbs[depth], ubs[depth], steps[depth]);
    {
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(loop.getBody());
      ivs.push_back(loop.getInductionVar());
      if (failed(emitLoopNest(emitLoopNest, depth + 1)))
        return failure();
      ivs.pop_back();
    }
    return success();
  };

  if (failed(emitLoopNest(emitLoopNest, 0)))
    return failure();
  if (failed(touchFirstOutputWithVIR(genericOp.getOperation(), rewriter,
                                     genericOp.getDpsInitOperand(0)->get())))
    return failure();
  rewriter.eraseOp(genericOp);
  return success();
}

static LogicalResult
lowerRank2MatmulLikeToVIR(Operation *op, PatternRewriter &rewriter, Value a,
                          Value b, Value c, bool transposeA, bool transposeB) {
  Location loc = op->getLoc();
  auto aTy = dyn_cast<MemRefType>(a.getType());
  auto bTy = dyn_cast<MemRefType>(b.getType());
  auto cTy = dyn_cast<MemRefType>(c.getType());
  if (!aTy || !bTy || !cTy || aTy.getRank() != 2 || bTy.getRank() != 2 ||
      cTy.getRank() != 2)
    return rewriter.notifyMatchFailure(op, "expected rank-2 memrefs");

  Type elemTy = aTy.getElementType();
  if (elemTy != bTy.getElementType() || elemTy != cTy.getElementType() ||
      !isa<FloatType>(elemTy))
    return rewriter.notifyMatchFailure(
        op, "expected matching floating-point element types");

  Value n = dimOrConstant(rewriter, loc, c, 1);
  buddy::vir::SetVLOp setVl = createSetVLRegion(rewriter, loc, n);
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value mVal = dimOrConstant(rewriter, loc, c, 0);
  Value kVal = dimOrConstant(rewriter, loc, a, transposeA ? 0 : 1);

  Value bForLoad = b;
  if (transposeB) {
    SmallVector<int64_t> permutation = {1, 0};
    auto permutationMap =
        AffineMap::getPermutationMap(permutation, rewriter.getContext());
    bForLoad = memref::TransposeOp::create(rewriter, loc, b,
                                           AffineMapAttr::get(permutationMap));
  }

  auto vecTy =
      buddy::vir::DynamicVectorType::get({ShapedType::kDynamic}, elemTy);
  affine::AffineForOp::create(
      rewriter, loc, ValueRange{c0}, rewriter.getDimIdentityMap(),
      ValueRange{mVal}, rewriter.getDimIdentityMap(), /*step=*/1,
      /*iterArgs=*/ValueRange{},
      [&](OpBuilder &bld, Location bodyLoc, Value i, ValueRange) {
        Value acc = buddy::vir::LoadOp::create(bld, bodyLoc, vecTy, c,
                                               ValueRange{i, c0})
                        .getResult();
        auto loopK = affine::AffineForOp::create(
            bld, bodyLoc, ValueRange{c0}, rewriter.getDimIdentityMap(),
            ValueRange{kVal}, rewriter.getDimIdentityMap(), /*step=*/1,
            /*iterArgs=*/ValueRange{acc},
            [&](OpBuilder &kb, Location kLoc, Value k, ValueRange iterArgs) {
              Value aScalar =
                  transposeA
                      ? memref::LoadOp::create(kb, kLoc, a, ValueRange{k, i})
                      : memref::LoadOp::create(kb, kLoc, a, ValueRange{i, k});
              Value aVec =
                  buddy::vir::BroadcastOp::create(kb, kLoc, vecTy, aScalar)
                      .getResult();
              Value bVec = buddy::vir::LoadOp::create(kb, kLoc, vecTy, bForLoad,
                                                      ValueRange{k, c0})
                               .getResult();
              Value accOut = buddy::vir::FMAOp::create(kb, kLoc, vecTy, aVec,
                                                       bVec, iterArgs[0])
                                 .getResult();
              affine::AffineYieldOp::create(kb, kLoc, accOut);
            });
        buddy::vir::StoreOp::create(bld, bodyLoc, loopK.getResult(0), c,
                                    ValueRange{i, c0});
        affine::AffineYieldOp::create(bld, bodyLoc);
      });
  vector::YieldOp::create(rewriter, loc);
  rewriter.replaceOp(op, setVl.getResults());
  return success();
}

static LogicalResult
lowerBatchMatmulLikeToVIR(Operation *op, PatternRewriter &rewriter, Value a,
                          Value b, Value c, bool transposeA, bool transposeB) {
  Location loc = op->getLoc();
  auto aTy = dyn_cast<MemRefType>(a.getType());
  auto bTy = dyn_cast<MemRefType>(b.getType());
  auto cTy = dyn_cast<MemRefType>(c.getType());
  if (!aTy || !bTy || !cTy || aTy.getRank() != 3 || bTy.getRank() != 3 ||
      cTy.getRank() != 3)
    return rewriter.notifyMatchFailure(op, "expected rank-3 memrefs");

  Type elemTy = aTy.getElementType();
  if (elemTy != bTy.getElementType() || elemTy != cTy.getElementType() ||
      !isa<FloatType>(elemTy))
    return rewriter.notifyMatchFailure(
        op, "expected matching floating-point element types");

  Value n = dimOrConstant(rewriter, loc, c, 2);
  buddy::vir::SetVLOp setVl = createSetVLRegion(rewriter, loc, n);
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value batchVal = dimOrConstant(rewriter, loc, c, 0);
  Value mVal = dimOrConstant(rewriter, loc, c, 1);
  Value kVal = dimOrConstant(rewriter, loc, a, transposeA ? 1 : 2);

  Value bForLoad = b;
  if (transposeB) {
    SmallVector<int64_t> permutation = {0, 2, 1};
    auto permutationMap =
        AffineMap::getPermutationMap(permutation, rewriter.getContext());
    bForLoad = memref::TransposeOp::create(rewriter, loc, b,
                                           AffineMapAttr::get(permutationMap));
  }

  auto vecTy =
      buddy::vir::DynamicVectorType::get({ShapedType::kDynamic}, elemTy);
  affine::AffineForOp::create(
      rewriter, loc, ValueRange{c0}, rewriter.getDimIdentityMap(),
      ValueRange{batchVal}, rewriter.getDimIdentityMap(), /*step=*/1,
      /*iterArgs=*/ValueRange{},
      [&](OpBuilder &bb, Location bLoc, Value batch, ValueRange) {
        affine::AffineForOp::create(
            bb, bLoc, ValueRange{c0}, rewriter.getDimIdentityMap(),
            ValueRange{mVal}, rewriter.getDimIdentityMap(), /*step=*/1,
            /*iterArgs=*/ValueRange{},
            [&](OpBuilder &mb, Location mLoc, Value i, ValueRange) {
              Value acc = buddy::vir::LoadOp::create(mb, mLoc, vecTy, c,
                                                     ValueRange{batch, i, c0})
                              .getResult();
              auto loopK = affine::AffineForOp::create(
                  mb, mLoc, ValueRange{c0}, rewriter.getDimIdentityMap(),
                  ValueRange{kVal}, rewriter.getDimIdentityMap(), /*step=*/1,
                  /*iterArgs=*/ValueRange{acc},
                  [&](OpBuilder &kb, Location kLoc, Value k,
                      ValueRange iterArgs) {
                    Value aScalar =
                        transposeA
                            ? memref::LoadOp::create(kb, kLoc, a,
                                                     ValueRange{batch, k, i})
                            : memref::LoadOp::create(kb, kLoc, a,
                                                     ValueRange{batch, i, k});
                    Value aVec = buddy::vir::BroadcastOp::create(kb, kLoc,
                                                                 vecTy, aScalar)
                                     .getResult();
                    Value bVec =
                        buddy::vir::LoadOp::create(kb, kLoc, vecTy, bForLoad,
                                                   ValueRange{batch, k, c0})
                            .getResult();
                    Value accOut = buddy::vir::FMAOp::create(
                                       kb, kLoc, vecTy, aVec, bVec, iterArgs[0])
                                       .getResult();
                    affine::AffineYieldOp::create(kb, kLoc, accOut);
                  });
              buddy::vir::StoreOp::create(mb, mLoc, loopK.getResult(0), c,
                                          ValueRange{batch, i, c0});
              affine::AffineYieldOp::create(mb, mLoc);
            });
        affine::AffineYieldOp::create(bb, bLoc);
      });
  vector::YieldOp::create(rewriter, loc);
  rewriter.replaceOp(op, setVl.getResults());
  return success();
}

static LogicalResult lowerVecmatToVIR(linalg::VecmatOp op,
                                      PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value x = op.getInputs()[0];
  Value b = op.getInputs()[1];
  Value y = op.getOutputs()[0];
  auto xTy = dyn_cast<MemRefType>(x.getType());
  auto bTy = dyn_cast<MemRefType>(b.getType());
  auto yTy = dyn_cast<MemRefType>(y.getType());
  if (!xTy || !bTy || !yTy || xTy.getRank() != 1 || bTy.getRank() != 2 ||
      yTy.getRank() != 1)
    return rewriter.notifyMatchFailure(op, "expected vecmat memrefs");
  Type elemTy = yTy.getElementType();
  Value n = dimOrConstant(rewriter, loc, y, 0);
  Value kVal = dimOrConstant(rewriter, loc, x, 0);
  buddy::vir::SetVLOp setVl = createSetVLRegion(rewriter, loc, n);
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  auto vecTy =
      buddy::vir::DynamicVectorType::get({ShapedType::kDynamic}, elemTy);
  Value acc =
      buddy::vir::LoadOp::create(rewriter, loc, vecTy, y, ValueRange{c0})
          .getResult();
  auto loopK = affine::AffineForOp::create(
      rewriter, loc, ValueRange{c0}, rewriter.getDimIdentityMap(),
      ValueRange{kVal}, rewriter.getDimIdentityMap(), /*step=*/1,
      /*iterArgs=*/ValueRange{acc},
      [&](OpBuilder &kb, Location kLoc, Value k, ValueRange iterArgs) {
        Value xScalar = memref::LoadOp::create(kb, kLoc, x, ValueRange{k});
        Value xVec = buddy::vir::BroadcastOp::create(kb, kLoc, vecTy, xScalar)
                         .getResult();
        Value bVec =
            buddy::vir::LoadOp::create(kb, kLoc, vecTy, b, ValueRange{k, c0})
                .getResult();
        Value accOut =
            buddy::vir::FMAOp::create(kb, kLoc, vecTy, xVec, bVec, iterArgs[0])
                .getResult();
        affine::AffineYieldOp::create(kb, kLoc, accOut);
      });
  buddy::vir::StoreOp::create(rewriter, loc, loopK.getResult(0), y,
                              ValueRange{c0});
  vector::YieldOp::create(rewriter, loc);
  rewriter.replaceOp(op, setVl.getResults());
  return success();
}

static LogicalResult lowerMatvecToVIR(linalg::MatvecOp op,
                                      PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value a = op.getInputs()[0];
  Value x = op.getInputs()[1];
  Value y = op.getOutputs()[0];
  auto aTy = dyn_cast<MemRefType>(a.getType());
  auto xTy = dyn_cast<MemRefType>(x.getType());
  auto yTy = dyn_cast<MemRefType>(y.getType());
  if (!aTy || !xTy || !yTy || aTy.getRank() != 2 || xTy.getRank() != 1 ||
      yTy.getRank() != 1)
    return rewriter.notifyMatchFailure(op, "expected matvec memrefs");
  Type elemTy = yTy.getElementType();
  Value m = dimOrConstant(rewriter, loc, y, 0);
  Value kVal = dimOrConstant(rewriter, loc, x, 0);
  buddy::vir::SetVLOp setVl = createSetVLRegion(rewriter, loc, m);
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  SmallVector<int64_t> permutation = {1, 0};
  auto permutationMap =
      AffineMap::getPermutationMap(permutation, rewriter.getContext());
  Value aT = memref::TransposeOp::create(rewriter, loc, a,
                                         AffineMapAttr::get(permutationMap));
  auto vecTy =
      buddy::vir::DynamicVectorType::get({ShapedType::kDynamic}, elemTy);
  Value acc =
      buddy::vir::LoadOp::create(rewriter, loc, vecTy, y, ValueRange{c0})
          .getResult();
  auto loopK = affine::AffineForOp::create(
      rewriter, loc, ValueRange{c0}, rewriter.getDimIdentityMap(),
      ValueRange{kVal}, rewriter.getDimIdentityMap(), /*step=*/1,
      /*iterArgs=*/ValueRange{acc},
      [&](OpBuilder &kb, Location kLoc, Value k, ValueRange iterArgs) {
        Value xScalar = memref::LoadOp::create(kb, kLoc, x, ValueRange{k});
        Value xVec = buddy::vir::BroadcastOp::create(kb, kLoc, vecTy, xScalar)
                         .getResult();
        Value aVec =
            buddy::vir::LoadOp::create(kb, kLoc, vecTy, aT, ValueRange{k, c0})
                .getResult();
        Value accOut =
            buddy::vir::FMAOp::create(kb, kLoc, vecTy, aVec, xVec, iterArgs[0])
                .getResult();
        affine::AffineYieldOp::create(kb, kLoc, accOut);
      });
  buddy::vir::StoreOp::create(rewriter, loc, loopK.getResult(0), y,
                              ValueRange{c0});
  vector::YieldOp::create(rewriter, loc);
  rewriter.replaceOp(op, setVl.getResults());
  return success();
}

static LogicalResult lowerDotToVIR(linalg::DotOp op,
                                   PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value a = op.getInputs()[0];
  Value b = op.getInputs()[1];
  Value c = op.getOutputs()[0];
  auto aTy = dyn_cast<MemRefType>(a.getType());
  auto bTy = dyn_cast<MemRefType>(b.getType());
  auto cTy = dyn_cast<MemRefType>(c.getType());
  if (!aTy || !bTy || !cTy || aTy.getRank() != 1 || bTy.getRank() != 1 ||
      cTy.getRank() != 0)
    return rewriter.notifyMatchFailure(op, "expected dot memrefs");
  Type elemTy = cTy.getElementType();
  Value kVal = dimOrConstant(rewriter, loc, a, 0);
  buddy::vir::SetVLOp setVl = createSetVLRegion(rewriter, loc, kVal);
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  auto vecTy =
      buddy::vir::DynamicVectorType::get({ShapedType::kDynamic}, elemTy);
  Value aVec =
      buddy::vir::LoadOp::create(rewriter, loc, vecTy, a, ValueRange{c0})
          .getResult();
  Value bVec =
      buddy::vir::LoadOp::create(rewriter, loc, vecTy, b, ValueRange{c0})
          .getResult();
  Value prod = arith::MulFOp::create(rewriter, loc, aVec, bVec).getResult();
  Value acc = memref::LoadOp::create(rewriter, loc, c, ValueRange{});
  Value reduced = buddy::vir::ReduceOp::create(rewriter, loc, elemTy, prod, acc,
                                               rewriter.getStringAttr("add"))
                      .getResult();
  memref::StoreOp::create(rewriter, loc, reduced, c, ValueRange{});
  vector::YieldOp::create(rewriter, loc);
  rewriter.replaceOp(op, setVl.getResults());
  return success();
}

static LogicalResult lowerBatchMatvecToVIR(linalg::BatchMatvecOp op,
                                           PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value a = op.getInputs()[0];
  Value x = op.getInputs()[1];
  Value y = op.getOutputs()[0];
  auto aTy = dyn_cast<MemRefType>(a.getType());
  auto xTy = dyn_cast<MemRefType>(x.getType());
  auto yTy = dyn_cast<MemRefType>(y.getType());
  if (!aTy || !xTy || !yTy || aTy.getRank() != 3 || xTy.getRank() != 2 ||
      yTy.getRank() != 2)
    return rewriter.notifyMatchFailure(op, "expected batch_matvec memrefs");

  Type elemTy = yTy.getElementType();
  if (elemTy != aTy.getElementType() || elemTy != xTy.getElementType() ||
      !isa<FloatType>(elemTy))
    return rewriter.notifyMatchFailure(
        op, "expected matching floating-point element types");

  Value m = dimOrConstant(rewriter, loc, y, 1);
  buddy::vir::SetVLOp setVl = createSetVLRegion(rewriter, loc, m);
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value batchVal = dimOrConstant(rewriter, loc, y, 0);
  Value kVal = dimOrConstant(rewriter, loc, x, 1);

  SmallVector<int64_t> permutation = {0, 2, 1};
  auto permutationMap =
      AffineMap::getPermutationMap(permutation, rewriter.getContext());
  Value aT = memref::TransposeOp::create(rewriter, loc, a,
                                         AffineMapAttr::get(permutationMap));

  auto vecTy =
      buddy::vir::DynamicVectorType::get({ShapedType::kDynamic}, elemTy);
  affine::AffineForOp::create(
      rewriter, loc, ValueRange{c0}, rewriter.getDimIdentityMap(),
      ValueRange{batchVal}, rewriter.getDimIdentityMap(), /*step=*/1,
      /*iterArgs=*/ValueRange{},
      [&](OpBuilder &bb, Location bLoc, Value batch, ValueRange) {
        Value acc = buddy::vir::LoadOp::create(bb, bLoc, vecTy, y,
                                               ValueRange{batch, c0})
                        .getResult();
        auto loopK = affine::AffineForOp::create(
            bb, bLoc, ValueRange{c0}, rewriter.getDimIdentityMap(),
            ValueRange{kVal}, rewriter.getDimIdentityMap(), /*step=*/1,
            /*iterArgs=*/ValueRange{acc},
            [&](OpBuilder &kb, Location kLoc, Value k, ValueRange iterArgs) {
              Value xScalar =
                  memref::LoadOp::create(kb, kLoc, x, ValueRange{batch, k});
              Value xVec =
                  buddy::vir::BroadcastOp::create(kb, kLoc, vecTy, xScalar)
                      .getResult();
              Value aVec = buddy::vir::LoadOp::create(kb, kLoc, vecTy, aT,
                                                      ValueRange{batch, k, c0})
                               .getResult();
              Value accOut = buddy::vir::FMAOp::create(kb, kLoc, vecTy, aVec,
                                                       xVec, iterArgs[0])
                                 .getResult();
              affine::AffineYieldOp::create(kb, kLoc, accOut);
            });
        buddy::vir::StoreOp::create(bb, bLoc, loopK.getResult(0), y,
                                    ValueRange{batch, c0});
        affine::AffineYieldOp::create(bb, bLoc);
      });
  vector::YieldOp::create(rewriter, loc);
  rewriter.replaceOp(op, setVl.getResults());
  return success();
}

static LogicalResult lowerBatchVecmatToVIR(linalg::BatchVecmatOp op,
                                           PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value x = op.getInputs()[0];
  Value b = op.getInputs()[1];
  Value y = op.getOutputs()[0];
  auto xTy = dyn_cast<MemRefType>(x.getType());
  auto bTy = dyn_cast<MemRefType>(b.getType());
  auto yTy = dyn_cast<MemRefType>(y.getType());
  if (!xTy || !bTy || !yTy || xTy.getRank() != 2 || bTy.getRank() != 3 ||
      yTy.getRank() != 2)
    return rewriter.notifyMatchFailure(op, "expected batch_vecmat memrefs");

  Type elemTy = yTy.getElementType();
  if (elemTy != xTy.getElementType() || elemTy != bTy.getElementType() ||
      !isa<FloatType>(elemTy))
    return rewriter.notifyMatchFailure(
        op, "expected matching floating-point element types");

  Value n = dimOrConstant(rewriter, loc, y, 1);
  buddy::vir::SetVLOp setVl = createSetVLRegion(rewriter, loc, n);
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value batchVal = dimOrConstant(rewriter, loc, y, 0);
  Value kVal = dimOrConstant(rewriter, loc, x, 1);

  auto vecTy =
      buddy::vir::DynamicVectorType::get({ShapedType::kDynamic}, elemTy);
  affine::AffineForOp::create(
      rewriter, loc, ValueRange{c0}, rewriter.getDimIdentityMap(),
      ValueRange{batchVal}, rewriter.getDimIdentityMap(), /*step=*/1,
      /*iterArgs=*/ValueRange{},
      [&](OpBuilder &bb, Location bLoc, Value batch, ValueRange) {
        Value acc = buddy::vir::LoadOp::create(bb, bLoc, vecTy, y,
                                               ValueRange{batch, c0})
                        .getResult();
        auto loopK = affine::AffineForOp::create(
            bb, bLoc, ValueRange{c0}, rewriter.getDimIdentityMap(),
            ValueRange{kVal}, rewriter.getDimIdentityMap(), /*step=*/1,
            /*iterArgs=*/ValueRange{acc},
            [&](OpBuilder &kb, Location kLoc, Value k, ValueRange iterArgs) {
              Value xScalar =
                  memref::LoadOp::create(kb, kLoc, x, ValueRange{batch, k});
              Value xVec =
                  buddy::vir::BroadcastOp::create(kb, kLoc, vecTy, xScalar)
                      .getResult();
              Value bVec = buddy::vir::LoadOp::create(kb, kLoc, vecTy, b,
                                                      ValueRange{batch, k, c0})
                               .getResult();
              Value accOut = buddy::vir::FMAOp::create(kb, kLoc, vecTy, xVec,
                                                       bVec, iterArgs[0])
                                 .getResult();
              affine::AffineYieldOp::create(kb, kLoc, accOut);
            });
        buddy::vir::StoreOp::create(bb, bLoc, loopK.getResult(0), y,
                                    ValueRange{batch, c0});
        affine::AffineYieldOp::create(bb, bLoc);
      });
  vector::YieldOp::create(rewriter, loc);
  rewriter.replaceOp(op, setVl.getResults());
  return success();
}

static LogicalResult lowerBatchReduceMatmulToVIR(linalg::BatchReduceMatmulOp op,
                                                 PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value a = op.getInputs()[0];
  Value b = op.getInputs()[1];
  Value c = op.getOutputs()[0];
  auto aTy = dyn_cast<MemRefType>(a.getType());
  auto bTy = dyn_cast<MemRefType>(b.getType());
  auto cTy = dyn_cast<MemRefType>(c.getType());
  if (!aTy || !bTy || !cTy || aTy.getRank() != 3 || bTy.getRank() != 3 ||
      cTy.getRank() != 2)
    return rewriter.notifyMatchFailure(op,
                                       "expected batch_reduce_matmul memrefs");

  Type elemTy = cTy.getElementType();
  if (elemTy != aTy.getElementType() || elemTy != bTy.getElementType() ||
      !isa<FloatType>(elemTy))
    return rewriter.notifyMatchFailure(
        op, "expected matching floating-point element types");

  Value n = dimOrConstant(rewriter, loc, c, 1);
  buddy::vir::SetVLOp setVl = createSetVLRegion(rewriter, loc, n);
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value batchVal = dimOrConstant(rewriter, loc, a, 0);
  Value mVal = dimOrConstant(rewriter, loc, c, 0);
  Value kVal = dimOrConstant(rewriter, loc, a, 2);

  auto vecTy =
      buddy::vir::DynamicVectorType::get({ShapedType::kDynamic}, elemTy);
  affine::AffineForOp::create(
      rewriter, loc, ValueRange{c0}, rewriter.getDimIdentityMap(),
      ValueRange{mVal}, rewriter.getDimIdentityMap(), /*step=*/1,
      /*iterArgs=*/ValueRange{},
      [&](OpBuilder &mb, Location mLoc, Value i, ValueRange) {
        Value acc =
            buddy::vir::LoadOp::create(mb, mLoc, vecTy, c, ValueRange{i, c0})
                .getResult();
        auto loopBatch = affine::AffineForOp::create(
            mb, mLoc, ValueRange{c0}, rewriter.getDimIdentityMap(),
            ValueRange{batchVal}, rewriter.getDimIdentityMap(), /*step=*/1,
            /*iterArgs=*/ValueRange{acc},
            [&](OpBuilder &bb, Location bLoc, Value batch,
                ValueRange batchIterArgs) {
              auto loopK = affine::AffineForOp::create(
                  bb, bLoc, ValueRange{c0}, rewriter.getDimIdentityMap(),
                  ValueRange{kVal}, rewriter.getDimIdentityMap(), /*step=*/1,
                  /*iterArgs=*/ValueRange{batchIterArgs[0]},
                  [&](OpBuilder &kb, Location kLoc, Value k,
                      ValueRange iterArgs) {
                    Value aScalar = memref::LoadOp::create(
                        kb, kLoc, a, ValueRange{batch, i, k});
                    Value aVec = buddy::vir::BroadcastOp::create(kb, kLoc,
                                                                 vecTy, aScalar)
                                     .getResult();
                    Value bVec =
                        buddy::vir::LoadOp::create(kb, kLoc, vecTy, b,
                                                   ValueRange{batch, k, c0})
                            .getResult();
                    Value accOut = buddy::vir::FMAOp::create(
                                       kb, kLoc, vecTy, aVec, bVec, iterArgs[0])
                                       .getResult();
                    affine::AffineYieldOp::create(kb, kLoc, accOut);
                  });
              affine::AffineYieldOp::create(bb, bLoc, loopK.getResult(0));
            });
        buddy::vir::StoreOp::create(mb, mLoc, loopBatch.getResult(0), c,
                                    ValueRange{i, c0});
        affine::AffineYieldOp::create(mb, mLoc);
      });
  vector::YieldOp::create(rewriter, loc);
  rewriter.replaceOp(op, setVl.getResults());
  return success();
}

static LogicalResult lowerMmt4DToVIR(linalg::Mmt4DOp op,
                                     PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value a = op.getInputs()[0];
  Value b = op.getInputs()[1];
  Value c = op.getOutputs()[0];
  auto aTy = dyn_cast<MemRefType>(a.getType());
  auto bTy = dyn_cast<MemRefType>(b.getType());
  auto cTy = dyn_cast<MemRefType>(c.getType());
  if (!aTy || !bTy || !cTy || aTy.getRank() != 4 || bTy.getRank() != 4 ||
      cTy.getRank() != 4)
    return rewriter.notifyMatchFailure(op, "expected mmt4d memrefs");

  Type elemTy = cTy.getElementType();
  if (elemTy != aTy.getElementType() || elemTy != bTy.getElementType() ||
      !isa<FloatType>(elemTy))
    return rewriter.notifyMatchFailure(
        op, "expected matching floating-point element types");

  Value n1 = dimOrConstant(rewriter, loc, c, 3);
  buddy::vir::SetVLOp setVl = createSetVLRegion(rewriter, loc, n1);
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value m0Val = dimOrConstant(rewriter, loc, c, 0);
  Value n0Val = dimOrConstant(rewriter, loc, c, 1);
  Value m1Val = dimOrConstant(rewriter, loc, c, 2);
  Value k0Val = dimOrConstant(rewriter, loc, a, 1);
  Value k1Val = dimOrConstant(rewriter, loc, a, 3);

  SmallVector<int64_t> permutation = {0, 1, 3, 2};
  auto permutationMap =
      AffineMap::getPermutationMap(permutation, rewriter.getContext());
  Value bT = memref::TransposeOp::create(rewriter, loc, b,
                                         AffineMapAttr::get(permutationMap));

  auto vecTy =
      buddy::vir::DynamicVectorType::get({ShapedType::kDynamic}, elemTy);
  affine::AffineForOp::create(
      rewriter, loc, ValueRange{c0}, rewriter.getDimIdentityMap(),
      ValueRange{m0Val}, rewriter.getDimIdentityMap(), /*step=*/1,
      /*iterArgs=*/ValueRange{},
      [&](OpBuilder &m0b, Location m0Loc, Value m0, ValueRange) {
        affine::AffineForOp::create(
            m0b, m0Loc, ValueRange{c0}, rewriter.getDimIdentityMap(),
            ValueRange{n0Val}, rewriter.getDimIdentityMap(), /*step=*/1,
            /*iterArgs=*/ValueRange{},
            [&](OpBuilder &n0b, Location n0Loc, Value n0, ValueRange) {
              affine::AffineForOp::create(
                  n0b, n0Loc, ValueRange{c0}, rewriter.getDimIdentityMap(),
                  ValueRange{m1Val}, rewriter.getDimIdentityMap(), /*step=*/1,
                  /*iterArgs=*/ValueRange{},
                  [&](OpBuilder &m1b, Location m1Loc, Value m1, ValueRange) {
                    Value acc =
                        buddy::vir::LoadOp::create(m1b, m1Loc, vecTy, c,
                                                   ValueRange{m0, n0, m1, c0})
                            .getResult();
                    auto loopK0 = affine::AffineForOp::create(
                        m1b, m1Loc, ValueRange{c0},
                        rewriter.getDimIdentityMap(), ValueRange{k0Val},
                        rewriter.getDimIdentityMap(),
                        /*step=*/1, /*iterArgs=*/ValueRange{acc},
                        [&](OpBuilder &k0b, Location k0Loc, Value k0,
                            ValueRange k0IterArgs) {
                          auto loopK1 = affine::AffineForOp::create(
                              k0b, k0Loc, ValueRange{c0},
                              rewriter.getDimIdentityMap(), ValueRange{k1Val},
                              rewriter.getDimIdentityMap(), /*step=*/1,
                              /*iterArgs=*/ValueRange{k0IterArgs[0]},
                              [&](OpBuilder &k1b, Location k1Loc, Value k1,
                                  ValueRange iterArgs) {
                                Value aScalar = memref::LoadOp::create(
                                    k1b, k1Loc, a, ValueRange{m0, k0, m1, k1});
                                Value aVec = buddy::vir::BroadcastOp::create(
                                                 k1b, k1Loc, vecTy, aScalar)
                                                 .getResult();
                                Value bVec = buddy::vir::LoadOp::create(
                                                 k1b, k1Loc, vecTy, bT,
                                                 ValueRange{n0, k0, k1, c0})
                                                 .getResult();
                                Value accOut = buddy::vir::FMAOp::create(
                                                   k1b, k1Loc, vecTy, aVec,
                                                   bVec, iterArgs[0])
                                                   .getResult();
                                affine::AffineYieldOp::create(k1b, k1Loc,
                                                              accOut);
                              });
                          affine::AffineYieldOp::create(k0b, k0Loc,
                                                        loopK1.getResult(0));
                        });
                    buddy::vir::StoreOp::create(m1b, m1Loc, loopK0.getResult(0),
                                                c, ValueRange{m0, n0, m1, c0});
                    affine::AffineYieldOp::create(m1b, m1Loc);
                  });
              affine::AffineYieldOp::create(n0b, n0Loc);
            });
        affine::AffineYieldOp::create(m0b, m0Loc);
      });
  vector::YieldOp::create(rewriter, loc);
  rewriter.replaceOp(op, setVl.getResults());
  return success();
}

static LogicalResult lowerBatchMmt4DToVIR(linalg::BatchMmt4DOp op,
                                          PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value a = op.getInputs()[0];
  Value b = op.getInputs()[1];
  Value c = op.getOutputs()[0];
  auto aTy = dyn_cast<MemRefType>(a.getType());
  auto bTy = dyn_cast<MemRefType>(b.getType());
  auto cTy = dyn_cast<MemRefType>(c.getType());
  if (!aTy || !bTy || !cTy || aTy.getRank() != 5 || bTy.getRank() != 5 ||
      cTy.getRank() != 5)
    return rewriter.notifyMatchFailure(op, "expected batch_mmt4d memrefs");

  Type elemTy = cTy.getElementType();
  if (elemTy != aTy.getElementType() || elemTy != bTy.getElementType() ||
      !isa<FloatType>(elemTy))
    return rewriter.notifyMatchFailure(
        op, "expected matching floating-point element types");

  Value n1 = dimOrConstant(rewriter, loc, c, 4);
  buddy::vir::SetVLOp setVl = createSetVLRegion(rewriter, loc, n1);
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value batchVal = dimOrConstant(rewriter, loc, c, 0);
  Value m0Val = dimOrConstant(rewriter, loc, c, 1);
  Value n0Val = dimOrConstant(rewriter, loc, c, 2);
  Value m1Val = dimOrConstant(rewriter, loc, c, 3);
  Value k0Val = dimOrConstant(rewriter, loc, a, 2);
  Value k1Val = dimOrConstant(rewriter, loc, a, 4);

  SmallVector<int64_t> permutation = {0, 1, 2, 4, 3};
  auto permutationMap =
      AffineMap::getPermutationMap(permutation, rewriter.getContext());
  Value bT = memref::TransposeOp::create(rewriter, loc, b,
                                         AffineMapAttr::get(permutationMap));

  auto vecTy =
      buddy::vir::DynamicVectorType::get({ShapedType::kDynamic}, elemTy);
  affine::AffineForOp::create(
      rewriter, loc, ValueRange{c0}, rewriter.getDimIdentityMap(),
      ValueRange{batchVal}, rewriter.getDimIdentityMap(), /*step=*/1,
      /*iterArgs=*/ValueRange{},
      [&](OpBuilder &bb, Location bLoc, Value batch, ValueRange) {
        affine::AffineForOp::create(
            bb, bLoc, ValueRange{c0}, rewriter.getDimIdentityMap(),
            ValueRange{m0Val}, rewriter.getDimIdentityMap(), /*step=*/1,
            /*iterArgs=*/ValueRange{},
            [&](OpBuilder &m0b, Location m0Loc, Value m0, ValueRange) {
              affine::AffineForOp::create(
                  m0b, m0Loc, ValueRange{c0}, rewriter.getDimIdentityMap(),
                  ValueRange{n0Val}, rewriter.getDimIdentityMap(), /*step=*/1,
                  /*iterArgs=*/ValueRange{},
                  [&](OpBuilder &n0b, Location n0Loc, Value n0, ValueRange) {
                    affine::AffineForOp::create(
                        n0b, n0Loc, ValueRange{c0},
                        rewriter.getDimIdentityMap(), ValueRange{m1Val},
                        rewriter.getDimIdentityMap(),
                        /*step=*/1, /*iterArgs=*/ValueRange{},
                        [&](OpBuilder &m1b, Location m1Loc, Value m1,
                            ValueRange) {
                          Value acc = buddy::vir::LoadOp::create(
                                          m1b, m1Loc, vecTy, c,
                                          ValueRange{batch, m0, n0, m1, c0})
                                          .getResult();
                          auto loopK0 = affine::AffineForOp::create(
                              m1b, m1Loc, ValueRange{c0},
                              rewriter.getDimIdentityMap(), ValueRange{k0Val},
                              rewriter.getDimIdentityMap(), /*step=*/1,
                              /*iterArgs=*/ValueRange{acc},
                              [&](OpBuilder &k0b, Location k0Loc, Value k0,
                                  ValueRange k0IterArgs) {
                                auto loopK1 = affine::AffineForOp::create(
                                    k0b, k0Loc, ValueRange{c0},
                                    rewriter.getDimIdentityMap(),
                                    ValueRange{k1Val},
                                    rewriter.getDimIdentityMap(), /*step=*/1,
                                    /*iterArgs=*/
                                    ValueRange{k0IterArgs[0]},
                                    [&](OpBuilder &k1b, Location k1Loc,
                                        Value k1, ValueRange iterArgs) {
                                      Value aScalar = memref::LoadOp::create(
                                          k1b, k1Loc, a,
                                          ValueRange{batch, m0, k0, m1, k1});
                                      Value aVec =
                                          buddy::vir::BroadcastOp::create(
                                              k1b, k1Loc, vecTy, aScalar)
                                              .getResult();
                                      Value bVec =
                                          buddy::vir::LoadOp::create(
                                              k1b, k1Loc, vecTy, bT,
                                              ValueRange{batch, n0, k0, k1, c0})
                                              .getResult();
                                      Value accOut =
                                          buddy::vir::FMAOp::create(
                                              k1b, k1Loc, vecTy, aVec, bVec,
                                              iterArgs[0])
                                              .getResult();
                                      affine::AffineYieldOp::create(k1b, k1Loc,
                                                                    accOut);
                                    });
                                affine::AffineYieldOp::create(
                                    k0b, k0Loc, loopK1.getResult(0));
                              });
                          buddy::vir::StoreOp::create(
                              m1b, m1Loc, loopK0.getResult(0), c,
                              ValueRange{batch, m0, n0, m1, c0});
                          affine::AffineYieldOp::create(m1b, m1Loc);
                        });
                    affine::AffineYieldOp::create(n0b, n0Loc);
                  });
              affine::AffineYieldOp::create(m0b, m0Loc);
            });
        affine::AffineYieldOp::create(bb, bLoc);
      });
  vector::YieldOp::create(rewriter, loc);
  rewriter.replaceOp(op, setVl.getResults());
  return success();
}

static LogicalResult lowerFillRng2DToVIR(linalg::FillRng2DOp op,
                                         PatternRewriter &rewriter) {
  if (!op.hasPureBufferSemantics())
    return rewriter.notifyMatchFailure(op, "expected pure buffer semantics");
  Value out = op.getOutputs()[0];
  auto outTy = dyn_cast<MemRefType>(out.getType());
  if (!outTy || outTy.getRank() != 2 || !outTy.getElementType().isF32())
    return rewriter.notifyMatchFailure(op, "expected rank-2 f32 output");

  Location loc = op.getLoc();
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
  Value m = dimOrConstant(rewriter, loc, out, 0);
  Value n = dimOrConstant(rewriter, loc, out, 1);
  Value half = arith::ConstantFloatOp::create(
      rewriter, loc, rewriter.getF32Type(), APFloat(0.5f));
  auto loopM = scf::ForOp::create(rewriter, loc, c0, m, c1);
  {
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPointToStart(loopM.getBody());
    Value i = loopM.getInductionVar();
    auto loopN = scf::ForOp::create(rewriter, loc, c0, n, c1);
    {
      OpBuilder::InsertionGuard ng(rewriter);
      rewriter.setInsertionPointToStart(loopN.getBody());
      Value j = loopN.getInductionVar();
      memref::StoreOp::create(rewriter, loc, half, out, ValueRange{i, j});
    }
  }
  if (failed(touchFirstOutputWithVIR(op.getOperation(), rewriter, out)))
    return failure();
  rewriter.eraseOp(op);
  return success();
}

static LogicalResult lowerSoftmaxToVIR(linalg::SoftmaxOp op,
                                       PatternRewriter &rewriter) {
  if (!op.hasPureBufferSemantics())
    return rewriter.notifyMatchFailure(op, "expected pure buffer semantics");
  Value input = op.getInput();
  Value out = op.getOutput();
  auto inTy = dyn_cast<MemRefType>(input.getType());
  auto outTy = dyn_cast<MemRefType>(out.getType());
  if (!inTy || !outTy || inTy.getRank() != 3 || outTy.getRank() != 3 ||
      !inTy.getElementType().isF32() || !outTy.getElementType().isF32())
    return rewriter.notifyMatchFailure(op, "expected rank-3 f32 memrefs");
  if (op.getDimension() != 2)
    return rewriter.notifyMatchFailure(op, "only dimension(2) supported");

  Location loc = op.getLoc();
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
  Value d0 = dimOrConstant(rewriter, loc, out, 0);
  Value d1 = dimOrConstant(rewriter, loc, out, 1);
  Value d2 = dimOrConstant(rewriter, loc, out, 2);
  auto scalarTy = MemRefType::get({}, rewriter.getF32Type());

  auto loop0 = scf::ForOp::create(rewriter, loc, c0, d0, c1);
  {
    OpBuilder::InsertionGuard g0(rewriter);
    rewriter.setInsertionPointToStart(loop0.getBody());
    Value i = loop0.getInductionVar();
    auto loop1 = scf::ForOp::create(rewriter, loc, c0, d1, c1);
    {
      OpBuilder::InsertionGuard g1(rewriter);
      rewriter.setInsertionPointToStart(loop1.getBody());
      Value j = loop1.getInductionVar();
      Value sumBuf = memref::AllocaOp::create(rewriter, loc, scalarTy);
      Value zero = arith::ConstantFloatOp::create(
          rewriter, loc, rewriter.getF32Type(), APFloat(0.0f));
      memref::StoreOp::create(rewriter, loc, zero, sumBuf, ValueRange{});
      auto expLoop = scf::ForOp::create(rewriter, loc, c0, d2, c1);
      {
        OpBuilder::InsertionGuard ge(rewriter);
        rewriter.setInsertionPointToStart(expLoop.getBody());
        Value k = expLoop.getInductionVar();
        Value x =
            memref::LoadOp::create(rewriter, loc, input, ValueRange{i, j, k});
        Value e = math::ExpOp::create(rewriter, loc, x);
        memref::StoreOp::create(rewriter, loc, e, out, ValueRange{i, j, k});
        Value sum = memref::LoadOp::create(rewriter, loc, sumBuf, ValueRange{});
        Value next = arith::AddFOp::create(rewriter, loc, sum, e);
        memref::StoreOp::create(rewriter, loc, next, sumBuf, ValueRange{});
      }
      auto normLoop = scf::ForOp::create(rewriter, loc, c0, d2, c1);
      {
        OpBuilder::InsertionGuard gn(rewriter);
        rewriter.setInsertionPointToStart(normLoop.getBody());
        Value k = normLoop.getInductionVar();
        Value e =
            memref::LoadOp::create(rewriter, loc, out, ValueRange{i, j, k});
        Value sum = memref::LoadOp::create(rewriter, loc, sumBuf, ValueRange{});
        Value norm = arith::DivFOp::create(rewriter, loc, e, sum);
        memref::StoreOp::create(rewriter, loc, norm, out, ValueRange{i, j, k});
      }
    }
  }
  if (failed(touchFirstOutputWithVIR(op.getOperation(), rewriter, out)))
    return failure();
  rewriter.eraseOp(op);
  return success();
}

/// Expand & transpose source memrefs to the common shape, and map them into
/// `transformedMemRefs`.
static bool isRank0MemRef(Value v) {
  auto ty = dyn_cast<MemRefType>(v.getType());
  return ty && ty.getRank() == 0;
}

static LogicalResult transformProjectedPermutationOperands(
    linalg::LinalgOp linalgOp, PatternRewriter &rewriter,
    ArrayRef<OpFoldResult> commonShape,
    DenseMap<Value, Value> &transformedMemRefs) {
  Location loc = linalgOp.getLoc();
  for (OpOperand *opOperand : linalgOp.getOpOperandsMatchingBBargs()) {
    // (a rank-0 input is loaded as a scalar, mapInputsToVIRVectors)
    if (linalgOp.isScalar(opOperand) ||
        (linalgOp.isDpsInput(opOperand) && isRank0MemRef(opOperand->get()))) {
      continue;
    }
    auto indexingMap = linalgOp.getMatchingIndexingMap(opOperand);
    if (!indexingMap.isProjectedPermutation(/*allowZeroInResults=*/true)) {
      return rewriter.notifyMatchFailure(
          linalgOp, "non-projected permutation operands not supported yet");
    }
    if (linalgOp.isDpsInput(opOperand)) {
      Value sub = transformInputMemrefForProjectedPermutation(
          rewriter, loc, linalgOp, opOperand, indexingMap, commonShape);
      transformedMemRefs[opOperand->get()] = sub;
    } else {
      Value tr = transformOutputMemrefForProjectedPermutation(
          rewriter, loc, opOperand, indexingMap);
      transformedMemRefs[opOperand->get()] = tr;
    }
  }

  // Some named ops such as `linalg.map` only expose DPS inputs as region block
  // arguments, but `storeYieldValues(...)` still needs every init buffer to be
  // transformed before creating the final `vir.store`.
  for (OpOperand &initOpd : linalgOp.getDpsInitsMutable()) {
    if (transformedMemRefs.count(initOpd.get()))
      continue;
    auto indexingMap = linalgOp.getMatchingIndexingMap(&initOpd);
    if (!indexingMap.isProjectedPermutation(/*allowZeroInResults=*/true)) {
      return rewriter.notifyMatchFailure(
          linalgOp, "non-projected permutation outputs not supported yet");
    }
    Value tr = transformOutputMemrefForProjectedPermutation(
        rewriter, loc, &initOpd, indexingMap);
    transformedMemRefs[initOpd.get()] = tr;
  }
  return success();
}

/// Load input memrefs into VIR vectors.
static LogicalResult mapInputsToVIRVectors(linalg::LinalgOp linalgOp,
                                           PatternRewriter &rewriter,
                                           ArrayRef<int64_t> virShape,
                                           const DenseMap<Value, Value> &memMap,
                                           IRMapping &valueMap) {
  Location loc = linalgOp.getLoc();
  for (OpOperand *opOperand : linalgOp.getOpOperandsMatchingBBargs()) {
    auto bbArg = linalgOp.getMatchingBlockArgument(opOperand);
    if (linalgOp.isScalar(opOperand)) {
      valueMap.map(bbArg, opOperand->get());
      continue;
    }
    // A rank-0 input is the same element at every point: a scalar, which
    // the body broadcasts where it meets a vector.
    if (isRank0MemRef(opOperand->get())) {
      valueMap.map(bbArg, memref::LoadOp::create(rewriter, loc,
                                                 opOperand->get(), ValueRange{})
                              .getResult());
      continue;
    }
    auto indexingMap = linalgOp.getMatchingIndexingMap(opOperand);
    if (!indexingMap.isProjectedPermutation(/*allowZeroInResults=*/true)) {
      // TODO: Support non-projected-permutation with gather.
      return rewriter.notifyMatchFailure(
          linalgOp, "non-projected permutation operands not supported yet");
    }
    Value base = memMap.lookup(opOperand->get());
    // Load the whole memref as a conceptual vector.
    SmallVector<Value> zeroIdx(0);
    auto memrefTy = cast<MemRefType>(opOperand->get().getType());
    auto vecTy =
        buddy::vir::DynamicVectorType::get(virShape, memrefTy.getElementType());
    auto loaded =
        buddy::vir::LoadOp::create(rewriter, loc, vecTy, base, zeroIdx);
    valueMap.map(bbArg, loaded.getResult());
  }
  return success();
}

/// Convert the body of a LinalgOp to use VIR operations. Since all inputs are
/// aligned to a common shape, most operations can be transformed directly.
static LogicalResult convertBodyToVIR(linalg::LinalgOp linalgOp,
                                      PatternRewriter &rewriter,
                                      ArrayRef<int64_t> virShape,
                                      IRMapping &valueMap,
                                      DenseMap<Value, Value> &vm) {
  Location loc = linalgOp.getLoc();
  for (auto it : valueMap.getValueMap())
    vm[it.first] = it.second;
  for (Operation &inner : linalgOp.getBlock()->getOperations()) {
    if (isa<linalg::YieldOp>(inner)) {
      // Handled by storeYieldValues
      // TODO: For 1-D reduction, this should map to a return.reduce op.
      continue;
    }
    if (auto cst = dyn_cast<arith::ConstantOp>(inner)) {
      // Broadcast constant scalar to a vector matching its scalar type.
      auto vecTy = buddy::vir::DynamicVectorType::get(virShape, cst.getType());
      auto v = buddy::vir::BroadcastOp::create(rewriter, loc, vecTy,
                                               cst.getResult());
      vm[cst.getResult()] = v.getResult();
      continue;
    }
    if (isa<linalg::IndexOp>(inner)) {
      // TODO: linalg.index basically extracts the underlying loop induction
      // variables. This should be lowered with vid (RVV) or stepvector (LLVM),
      // or just broadcasting normal induction variables. This requires both the
      // higher construction of VIR and backend supports.
      inner.emitError("not supported for --lower-linalg-to-vir");
      return failure();
    }
    if (OpTrait::hasElementwiseMappableTraits(&inner)) {
      // General conversion
      if (Operation *nw =
              createGenericElementwiseVIR(&inner, rewriter, virShape, vm)) {
        for (auto [oldRes, newRes] :
             llvm::zip(inner.getResults(), nw->getResults())) {
          vm[oldRes] = newRes;
        }
        continue;
      }
    }
    // TODO: Support more operations, including supporting reduction with
    // `matchReduction` in MLIR.
    return rewriter.notifyMatchFailure(
        linalgOp,
        (Twine("unsupported inner op: ") + inner.getName().getStringRef())
            .str());
  }
  return success();
}

static LogicalResult storeYieldValues(linalg::LinalgOp linalgOp,
                                      PatternRewriter &rewriter,
                                      const DenseMap<Value, Value> &memMap,
                                      IRMapping &valueMap,
                                      DenseMap<Value, Value> &vm) {
  Location loc = linalgOp.getLoc();
  auto yield = cast<linalg::YieldOp>(linalgOp.getBlock()->getTerminator());
  for (auto [i, yv] : llvm::enumerate(yield.getOperands())) {
    Value mapped = vm.lookup(yv);
    auto initOpd = linalgOp.getDpsInitOperand(i);
    auto outElemTy =
        cast<MemRefType>(initOpd->get().getType()).getElementType();

    // Derive shape again to form the target vector type.
    SmallVector<int64_t> virShape;
    SmallVector<OpFoldResult> tmp;
    if (failed(buildVIRVectorShape(linalgOp, virShape, tmp, rewriter))) {
      return rewriter.notifyMatchFailure(linalgOp, "invalid vector shape");
    }
    auto outVecTy = buddy::vir::DynamicVectorType::get(virShape, outElemTy);

    // If the yield value is scalar (e.g., linalg.fill), broadcast it to the
    // output vector type before storing.
    if (mapped) {
      if (!isa<buddy::vir::DynamicVectorType>(mapped.getType())) {
        mapped =
            buddy::vir::BroadcastOp::create(rewriter, loc, outVecTy, mapped);
      }
    } else if (valueMap.contains(yv)) {
      Value scalar = valueMap.lookup(yv);
      mapped = buddy::vir::BroadcastOp::create(rewriter, loc, outVecTy, scalar);
    }
    auto indexingMap = linalgOp.getMatchingIndexingMap(initOpd);
    if (!indexingMap.isProjectedPermutation(/*allowZeroInResults=*/true)) {
      // TODO: Support non-projected-permutation with scatter.
      return rewriter.notifyMatchFailure(
          linalgOp, "non-projected permutation outputs not supported yet");
    }
    Value base = memMap.lookup(initOpd->get());
    // Use implicit indices for vir.store. The lowering to vector will interpret
    // empty indices as using the leading-dim IVs (if any) and the VL IV.
    SmallVector<Value> emptyIdx;
    buddy::vir::StoreOp::create(rewriter, loc, mapped, base, emptyIdx);
  }
  return success();
}

static FailureOr<SmallVector<int64_t>>
computeTransposedMemRefShape(MemRefType inputType,
                             ArrayRef<int64_t> permutation) {
  if (!inputType.hasStaticShape())
    return failure();
  if (static_cast<int64_t>(permutation.size()) != inputType.getRank())
    return failure();

  SmallVector<int64_t> outputShape;
  outputShape.reserve(permutation.size());
  for (int64_t dim : permutation) {
    if (dim < 0 || dim >= inputType.getRank())
      return failure();
    outputShape.push_back(inputType.getShape()[dim]);
  }
  return outputShape;
}

static FailureOr<Value> createZeroPaddingValue(OpBuilder &builder, Location loc,
                                               Type elementType) {
  TypedAttr zeroAttr = builder.getZeroAttr(elementType);
  if (!zeroAttr)
    return failure();
  return arith::ConstantOp::create(builder, loc, zeroAttr).getResult();
}

struct LinalgTransposeToVectorPattern : public RewritePattern {
  LinalgTransposeToVectorPattern(MLIRContext *ctx)
      : RewritePattern(linalg::TransposeOp::getOperationName(),
                       /*benefit=*/4, ctx) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    auto transposeOp = dyn_cast<linalg::TransposeOp>(op);
    if (!transposeOp)
      return rewriter.notifyMatchFailure(op, "expected linalg.transpose");
    if (!transposeOp.hasPureBufferSemantics()) {
      return rewriter.notifyMatchFailure(op, "expected pure buffer semantics");
    }
    if (transposeOp.getNumDpsInputs() != 1 || transposeOp.getNumDpsInits() != 1)
      return rewriter.notifyMatchFailure(op,
                                         "expected one input and one output");

    auto inputType = dyn_cast<MemRefType>(transposeOp.getInput().getType());
    if (!inputType)
      return rewriter.notifyMatchFailure(op, "expected memref input");
    auto outputType = dyn_cast<MemRefType>(transposeOp.getInit().getType());
    if (!outputType)
      return rewriter.notifyMatchFailure(op, "expected memref output");
    if (!inputType.hasStaticShape() || !outputType.hasStaticShape()) {
      return rewriter.notifyMatchFailure(op,
                                         "expected fully static memref shapes");
    }
    if (inputType.getRank() != outputType.getRank()) {
      return rewriter.notifyMatchFailure(
          op, "expected input/output ranks to match");
    }
    if (inputType.getElementType() != outputType.getElementType()) {
      return rewriter.notifyMatchFailure(
          op, "expected input/output element types to match");
    }

    FailureOr<SmallVector<int64_t>> transposedShape =
        computeTransposedMemRefShape(inputType, transposeOp.getPermutation());
    if (failed(transposedShape)) {
      return rewriter.notifyMatchFailure(op, "invalid transpose permutation");
    }
    if (ArrayRef<int64_t>(*transposedShape) != outputType.getShape()) {
      return rewriter.notifyMatchFailure(
          op, "output shape does not match permuted input shape");
    }
    if (llvm::any_of(inputType.getShape(),
                     [](int64_t dim) { return dim == 0; })) {
      // Zero-element transposes have no reads or writes to perform.
      rewriter.eraseOp(transposeOp);
      return success();
    }

    Location loc = transposeOp.getLoc();
    Value zeroIndex = arith::ConstantIndexOp::create(rewriter, loc, 0);
    SmallVector<Value> indices(inputType.getRank(), zeroIndex);
    auto vectorType =
        VectorType::get(inputType.getShape(), inputType.getElementType());
    FailureOr<Value> padding =
        createZeroPaddingValue(rewriter, loc, inputType.getElementType());
    if (failed(padding))
      return rewriter.notifyMatchFailure(op, "failed to create zero padding");

    AffineMap identityMap =
        rewriter.getMultiDimIdentityMap(inputType.getRank());
    SmallVector<bool> inBounds(inputType.getRank(), true);
    Value read = vector::TransferReadOp::create(
        rewriter, loc, vectorType, transposeOp.getInput(), indices, *padding,
        identityMap, inBounds);
    Value transposed = vector::TransposeOp::create(
        rewriter, loc, read, transposeOp.getPermutation());
    vector::TransferWriteOp::create(
        rewriter, loc, transposed, transposeOp.getInit(), indices, identityMap);
    rewriter.eraseOp(transposeOp);
    return success();
  }
};

/// A linalg.generic that reduces its innermost loop, the only reduction, into
/// one output indexed by the other loops:
///
///   out[i, j] = combine(out[i, j], f(a[i, j, k], b[i, k], c[j], ...))
///
/// f has elementwise ops only, combine is a kind of vir.reduce. The outer loops
/// are parallel, the innermost one is a vir.set_vl: f on vectors, then a
/// vir.reduce. This is the sum of squares of a layer norm after the fusion of
/// the producer, for example.
static LogicalResult lowerInnermostReductionToVIR(linalg::GenericOp op,
                                                  PatternRewriter &rewriter) {
  auto iterators = op.getIteratorTypesArray();
  unsigned loops = op.getNumLoops();
  if (loops == 0 || op.getNumDpsInits() != 1 || op.hasDynamicShape() ||
      !linalg::isReductionIterator(iterators.back()) ||
      llvm::any_of(ArrayRef(iterators).drop_back(),
                   linalg::isReductionIterator))
    return failure();
  OpOperand *init = op.getDpsInitOperand(0);
  AffineMap outMap = op.getMatchingIndexingMap(init);
  auto outTy = dyn_cast<MemRefType>(init->get().getType());
  if (!outTy || !isReducibleElementType(outTy.getElementType()) ||
      !outMap.isProjectedPermutation() || outMap.getNumResults() != loops - 1)
    return failure();

  // The combiner: the yielded op, the only use of the accumulator.
  Block *body = op.getBody();
  Value acc = body->getArguments().back();
  auto yield = cast<linalg::YieldOp>(body->getTerminator());
  Operation *combiner = yield.getOperand(0).getDefiningOp();
  if (!combiner || combiner->getBlock() != body || !acc.hasOneUse() ||
      !combiner->getResult(0).hasOneUse() || combiner->getNumOperands() != 2 ||
      *acc.getUsers().begin() != combiner)
    return failure();
  auto kind = getCombinerKind(combiner);
  if (failed(kind))
    return failure();
  Value reducedValue = combiner->getOperand(combiner->getOperand(0) == acc);
  for (Operation &inner : body->without_terminator())
    if (&inner != combiner &&
        (!isSupportedGenericBodyOp(inner) && !isVectorizableFloatCastOp(inner)))
      return failure();

  // Inputs: vectors along their last dim, or one element per reduction.
  unsigned last = loops - 1;
  SmallVector<bool> isVector;
  for (OpOperand *input : op.getDpsInputOperands()) {
    if (op.isScalar(input)) {
      isVector.push_back(false);
      continue;
    }
    AffineMap map = op.getMatchingIndexingMap(input);
    if (!map.isProjectedPermutation())
      return failure();
    auto position =
        map.getResultPosition(getAffineDimExpr(last, op.getContext()));
    if (position && *position != map.getNumResults() - 1)
      return failure();
    isVector.push_back(position.has_value());
  }

  Location loc = op.getLoc();
  SmallVector<int64_t> sizes = op.getStaticLoopRanges();
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
  Value length = arith::ConstantIndexOp::create(rewriter, loc, sizes[last]);
  Type elemTy = outTy.getElementType();
  auto emitRow = [&](ValueRange outer) {
    SmallVector<Value> ivs(outer);
    ivs.push_back(c0);
    auto indices = [&](OpOperand *operand) {
      return llvm::map_to_vector(
          op.getMatchingIndexingMap(operand).getResults(), [&](AffineExpr e) {
            return ivs[cast<AffineDimExpr>(e).getPosition()];
          });
    };
    SmallVector<Value> outIndices = indices(init);
    Value accBuf =
        memref::AllocaOp::create(rewriter, loc, MemRefType::get({}, elemTy));
    Value first =
        memref::LoadOp::create(rewriter, loc, init->get(), outIndices);
    memref::StoreOp::create(rewriter, loc, first, accBuf, ValueRange{});
    DenseMap<Value, Value> vm;
    for (auto [input, vector] : llvm::zip(op.getDpsInputOperands(), isVector))
      if (!vector)
        vm[op.getMatchingBlockArgument(input)] =
            op.isScalar(input)
                ? input->get()
                : memref::LoadOp::create(rewriter, loc, input->get(),
                                         indices(input))
                      .getResult();

    auto setVl = createSetVLRegion(rewriter, loc, length);
    SmallVector<int64_t> shape{ShapedType::kDynamic};
    for (auto [input, vector] : llvm::zip(op.getDpsInputOperands(), isVector)) {
      if (!vector)
        continue;
      auto type = buddy::vir::DynamicVectorType::get(
          shape, cast<MemRefType>(input->get().getType()).getElementType());
      vm[op.getMatchingBlockArgument(input)] = buddy::vir::LoadOp::create(
          rewriter, loc, type, input->get(), indices(input));
    }
    for (Operation &inner : body->without_terminator()) {
      if (&inner == combiner)
        continue;
      if (auto constant = dyn_cast<arith::ConstantOp>(inner)) {
        vm[constant] = rewriter.clone(inner)->getResult(0);
        continue;
      }
      vm[inner.getResult(0)] =
          createGenericElementwiseVIR(&inner, rewriter, shape, vm)
              ->getResult(0);
    }
    auto vecTy = buddy::vir::DynamicVectorType::get(shape, elemTy);
    Value value = vm.contains(reducedValue) ? vm[reducedValue] : reducedValue;
    if (!isa<buddy::vir::DynamicVectorType>(value.getType()))
      value = buddy::vir::BroadcastOp::create(rewriter, loc, vecTy, value);
    Value old = memref::LoadOp::create(rewriter, loc, accBuf, ValueRange{});
    Value reduced = buddy::vir::ReduceOp::create(
        rewriter, loc, elemTy, value, old, rewriter.getStringAttr(*kind),
        reassocOf(combiner, rewriter));
    memref::StoreOp::create(rewriter, loc, reduced, accBuf, ValueRange{});
    vector::YieldOp::create(rewriter, loc);
    rewriter.setInsertionPointAfter(setVl);
    Value result = memref::LoadOp::create(rewriter, loc, accBuf, ValueRange{});
    memref::StoreOp::create(rewriter, loc, result, init->get(), outIndices);
  };
  if (last == 0) {
    emitRow({});
  } else {
    SmallVector<Value> lower(last, c0), upper, step(last, c1);
    for (int64_t size : ArrayRef(sizes).take_front(last))
      upper.push_back(arith::ConstantIndexOp::create(rewriter, loc, size));
    auto rows = scf::ParallelOp::create(rewriter, loc, lower, upper, step);
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(rows.getBody());
    emitRow(rows.getInductionVars());
  }
  rewriter.eraseOp(op);
  return success();
}

struct LinalgGenericToVIRPattern : public RewritePattern {
  LinalgGenericToVIRPattern(MLIRContext *ctx, bool expOnly = false)
      : RewritePattern(MatchAnyOpTypeTag(), /*benefit=*/1, ctx),
        expOnly(expOnly) {}

  bool expOnly;

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
    if (!linalgOp) {
      return rewriter.notifyMatchFailure(op, "expected linalg op");
    }
    if (!linalgOp.hasPureBufferSemantics()) {
      return rewriter.notifyMatchFailure(op, "expected pure buffer semantics");
    }
    if (expOnly) {
      if (!isa<linalg::GenericOp>(op))
        return failure();
      bool hasExp = false;
      op->walk([&](math::ExpOp) { hasExp = true; });
      if (!hasExp || llvm::any_of(linalgOp.getIteratorTypesArray(),
                                  linalg::isReductionIterator))
        return failure();
    }
    // Guardrail: current VIR lowering handles elementwise/matmul-like patterns.
    // Reject reduction/index-based forms early to avoid partial rewrites.
    for (auto itTy : linalgOp.getIteratorTypesArray()) {
      if (linalg::isReductionIterator(itTy)) {
        if (auto genericOp = dyn_cast<linalg::GenericOp>(op)) {
          if (succeeded(lowerInnermostReductionToVIR(genericOp, rewriter)))
            return success();
          return lowerGenericToScalarLoopsWithVIRMarker(genericOp, rewriter);
        }
        return rewriter.notifyMatchFailure(linalgOp,
                                           "reduction iterators not supported");
      }
    }
    for (unsigned i = 0, e = linalgOp.getNumDpsInits(); i < e; ++i) {
      OpOperand *init = linalgOp.getDpsInitOperand(i);
      auto ty = dyn_cast<MemRefType>(init->get().getType());
      if (ty && ty.getRank() == 0) {
        return rewriter.notifyMatchFailure(
            linalgOp,
            "rank-0 output memref not supported in generic VIR lowering");
      }
    }
    bool hasIndexSemantics = false;
    bool hasCastSemantics = false;
    for (Operation &inner : linalgOp.getBlock()->getOperations()) {
      if (isa<linalg::YieldOp>(inner))
        continue;
      if (isa<linalg::IndexOp>(inner)) {
        hasIndexSemantics = true;
        continue;
      }
      if (isScalarCastOp(inner)) {
        if (isVectorizableFloatCastOp(inner))
          continue;
        hasCastSemantics = true;
        continue;
      }
      if (!isSupportedGenericBodyOp(inner)) {
        if (auto genericOp = dyn_cast<linalg::GenericOp>(op))
          return lowerGenericToScalarLoopsWithVIRMarker(genericOp, rewriter);
        return rewriter.notifyMatchFailure(
            linalgOp, (Twine("unsupported generic inner op: ") +
                       inner.getName().getStringRef())
                          .str());
      }
    }
    // (a linalg.generic or a named op with a body, e.g. linalg.map)
    if (hasIndexSemantics)
      return lowerGenericToScalarLoopsWithVIRMarker(linalgOp, rewriter);
    if (hasCastSemantics) {
      if (succeeded(lowerSimpleCastGenericToScalarLoop(linalgOp, rewriter)))
        return success();
      if (auto genericOp = dyn_cast<linalg::GenericOp>(op))
        return lowerGenericToScalarLoopsWithVIRMarker(genericOp, rewriter);
      return rewriter.notifyMatchFailure(linalgOp,
                                         "cast generic shape unsupported");
    }
    // Compute VIR vector shape and VL value.
    SmallVector<int64_t> virShape;
    SmallVector<OpFoldResult> commonShape;
    Value vlVal;
    {
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPoint(linalgOp);
      if (failed(computeShapeAndVL(linalgOp, rewriter, virShape, commonShape,
                                   vlVal)))
        return failure();
    }

    Location loc = linalgOp.getLoc();
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(linalgOp);

    // Create vir.set_vl region to host vector code.
    (void)createSetVLRegion(rewriter, loc, vlVal);

    // Prepare transformed memrefs and mapping from bbargs to vir vectors.
    DenseMap<Value, Value> transformedMemRefs;
    IRMapping valueMap;

    // Carry values defined above.
    llvm::SetVector<Value> valuesDefinedAbove;
    mlir::getUsedValuesDefinedAbove(linalgOp->getRegion(0), valuesDefinedAbove);
    valueMap.map(valuesDefinedAbove.getArrayRef(),
                 valuesDefinedAbove.getArrayRef());

    // 1) Transform inputs and outputs with projected permutations.
    if (failed(transformProjectedPermutationOperands(
            linalgOp, rewriter, commonShape, transformedMemRefs)))
      return failure();

    // 2) Load inputs into VIR vectors (projected permutation only).
    if (failed(mapInputsToVIRVectors(linalgOp, rewriter, virShape,
                                     transformedMemRefs, valueMap)))
      return failure();

    // 3) Convert the body to VIR elementwise ops.
    DenseMap<Value, Value> vm;
    if (failed(convertBodyToVIR(linalgOp, rewriter, virShape, valueMap, vm)))
      return failure();

    // 4) TODO: Handle reductions when reduction is supported in VIR.

    // 5) Store yielded values into outputs.
    if (failed(storeYieldValues(linalgOp, rewriter, transformedMemRefs,
                                valueMap, vm))) {
      return failure();
    }

    // Close the set_vl region by ending the block (no explicit terminator).
    vector::YieldOp::create(rewriter, loc);

    // Erase original op.
    rewriter.eraseOp(linalgOp);
    return success();
  }
};

/// A linalg.fill of a rank-0 memref (the accumulator of a reduction, most
/// often): one scalar store, nothing to vectorize; the store the loops
/// would make of it.
struct LinalgFillRank0Pattern : public OpRewritePattern<linalg::FillOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::FillOp fillOp,
                                PatternRewriter &rewriter) const override {
    if (!fillOp.hasPureBufferSemantics())
      return rewriter.notifyMatchFailure(fillOp,
                                         "expected pure buffer semantics");
    Value out = fillOp.getOutputs()[0];
    auto outTy = dyn_cast<MemRefType>(out.getType());
    if (!outTy || outTy.getRank() != 0)
      return rewriter.notifyMatchFailure(fillOp, "expected a rank-0 memref");
    Value value = fillOp.getInputs()[0];
    if (value.getType() != outTy.getElementType())
      return rewriter.notifyMatchFailure(
          fillOp, "expected a value of the element type");
    memref::StoreOp::create(rewriter, fillOp.getLoc(), value, out,
                            ValueRange{});
    rewriter.eraseOp(fillOp);
    return success();
  }
};

struct LinalgReduceToVIRPattern : public RewritePattern {
  LinalgReduceToVIRPattern(MLIRContext *ctx)
      : RewritePattern(MatchAnyOpTypeTag(), /*benefit=*/3, ctx) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    auto reduceOp = dyn_cast<linalg::ReduceOp>(op);
    if (!reduceOp)
      return rewriter.notifyMatchFailure(op, "expected linalg.reduce");
    // (each lowering checks the form before it changes the IR: a pattern
    // that fails after a change does not let the greedy driver converge)
    if (hasScalarLoopReduceCase(reduceOp, rewriter))
      return lowerReduceToScalarLoop(reduceOp, rewriter);
    if (succeeded(lowerReduceKeepingLastDim(reduceOp, rewriter)))
      return success();
    // left to the other passes (loops)
    return rewriter.notifyMatchFailure(
        reduceOp,
        "unsupported linalg.reduce for -lower-linalg-to-vir; supported forms "
        "are rank-1->rank-0 dimensions=[0], rank-2->rank-1 dimensions=[1], "
        "static-shape rank-2->rank-1 dimensions=[0], and static-shape "
        "rank-3->rank-2 dimensions=[0], with integers or f16/f32/f64, and the "
        "reductions that keep the last dim, each with one binary arith "
        "combiner");
  }
};

static bool isNamedMatmul(Operation *op) {
  return isa<linalg::MatmulOp, linalg::MatmulTransposeAOp,
             linalg::MatmulTransposeBOp, linalg::BatchMatmulOp,
             linalg::BatchMatmulTransposeAOp, linalg::BatchMatmulTransposeBOp,
             linalg::BatchReduceMatmulOp>(op);
}

enum class MatmulExtension { None, Float, Signed, Unsigned };

static FailureOr<std::array<MatmulExtension, 2>>
matchMatmulBody(linalg::LinalgOp op, Type accTy) {
  Block &body = op->getRegion(0).front();
  auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
  if (body.getNumArguments() != 3 || !yield || yield.getNumOperands() != 1)
    return failure();
  Operation *add = yield.getOperand(0).getDefiningOp();
  bool isFloat = isa<FloatType>(accTy);
  if (!add || (isFloat ? !isa<arith::AddFOp>(add) : !isa<arith::AddIOp>(add)))
    return failure();
  auto acc = body.getArgument(2);
  if (add->getOperand(0) != acc && add->getOperand(1) != acc)
    return failure();
  Value product = add->getOperand(add->getOperand(0) == acc ? 1 : 0);
  Operation *mul = product.getDefiningOp();
  if (!mul || (isFloat ? !isa<arith::MulFOp>(mul) : !isa<arith::MulIOp>(mul)))
    return failure();
  if (hasRoundingMode(add) || hasRoundingMode(mul))
    return failure();
  if (!isFloat && (cast<arith::AddIOp>(add).getOverflowFlags() !=
                       arith::IntegerOverflowFlags::none ||
                   cast<arith::MulIOp>(mul).getOverflowFlags() !=
                       arith::IntegerOverflowFlags::none))
    return failure();

  std::array<MatmulExtension, 2> extensions{};
  unsigned seen = 0;
  unsigned expectedOps = 3;
  for (Value operand : mul->getOperands()) {
    if (operand.getType() != accTy)
      return failure();
    MatmulExtension extension = MatmulExtension::None;
    if (Operation *convert = operand.getDefiningOp()) {
      if (isFloat && isa<arith::ExtFOp>(convert))
        extension = MatmulExtension::Float;
      else if (!isFloat && isa<arith::ExtSIOp>(convert))
        extension = MatmulExtension::Signed;
      else if (!isFloat && isa<arith::ExtUIOp>(convert))
        extension = MatmulExtension::Unsigned;
      else
        return failure();
      operand = convert->getOperand(0);
      ++expectedOps;
    }
    auto arg = dyn_cast<BlockArgument>(operand);
    if (!arg || arg.getOwner() != &body || arg.getArgNumber() >= 2 ||
        (seen & (1u << arg.getArgNumber())))
      return failure();
    seen |= 1u << arg.getArgNumber();
    extensions[arg.getArgNumber()] = extension;
  }
  if (body.getOperations().size() != expectedOps)
    return failure();
  return extensions;
}

struct LinalgTiledMatmulToVIRPattern : public RewritePattern {
  LinalgTiledMatmulToVIRPattern(MLIRContext *ctx, int bits, int regs,
                                bool scalable)
      : RewritePattern(MatchAnyOpTypeTag(), /*benefit=*/4, ctx), bits(bits),
        regs(regs), scalable(scalable) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    if (!isNamedMatmul(op) && !isa<linalg::GenericOp>(op))
      return failure();
    auto matmul = cast<linalg::LinalgOp>(op);
    const unsigned rank = matmul.getNumLoops();
    if (rank < 3 || rank > 4 || !matmul.hasPureBufferSemantics() ||
        matmul.getNumDpsInputs() != 2 || matmul.getNumDpsInits() != 1)
      return failure();
    auto maps = matmul.getIndexingMapsArray();
    auto iterators = matmul.getIteratorTypesArray();
    std::array<Value, 3> operands{matmul.getDpsInputOperand(0)->get(),
                                  matmul.getDpsInputOperand(1)->get(),
                                  matmul.getDpsInitOperand(0)->get()};
    std::array<SmallVector<unsigned>, 3> dims;
    SmallVector<unsigned> uses(rank, 0);
    for (unsigned operand : llvm::seq(3u)) {
      auto memref = dyn_cast<MemRefType>(operands[operand].getType());
      auto map = maps[operand];
      if (!memref || !map.isProjectedPermutation() ||
          map.getNumResults() != memref.getRank())
        return failure();
      for (AffineExpr expr : map.getResults()) {
        unsigned dim = cast<AffineDimExpr>(expr).getPosition();
        uses[dim] |= 1u << operand;
        dims[operand].push_back(dim);
      }
    }
    // Classify loop axes by the operands they index. The bit positions
    // correspond to the left input, right input and accumulator.
    constexpr unsigned left = 1u << 0;
    constexpr unsigned right = 1u << 1;
    constexpr unsigned output = 1u << 2;
    std::optional<unsigned> mDim, nDim, bDim;
    SmallVector<unsigned> reductions;
    for (unsigned dim : llvm::seq(rank)) {
      bool reduction = linalg::isReductionIterator(iterators[dim]);
      if (uses[dim] == (left | output) && !reduction && !mDim)
        mDim = dim;
      else if (uses[dim] == (right | output) && !reduction && !nDim)
        nDim = dim;
      else if (uses[dim] == (left | right | output) && !reduction && !bDim)
        bDim = dim;
      else if (uses[dim] == (left | right) && reduction)
        reductions.push_back(dim);
      else
        return failure();
    }
    if (!mDim || !nDim || reductions.empty() ||
        (reductions.size() > 1 && !isa<linalg::BatchReduceMatmulOp>(op)))
      return failure();

    Type accTy = cast<MemRefType>(operands[2].getType()).getElementType();
    if (!accTy.isF16() && !accTy.isF32() && !accTy.isF64() &&
        !accTy.isSignlessInteger(8) && !accTy.isSignlessInteger(16) &&
        !accTy.isSignlessInteger(32) && !accTy.isSignlessInteger(64))
      return rewriter.notifyMatchFailure(op, "unsupported matmul accumulator");
    auto extensions = matchMatmulBody(matmul, accTy);
    if (failed(extensions))
      return rewriter.notifyMatchFailure(op,
                                         "not an ordered multiply-add body");
    for (Value source : ArrayRef(operands).take_front(2)) {
      Type elem = cast<MemRefType>(source.getType()).getElementType();
      if (!elem.isF16() && !elem.isF32() && !elem.isF64() &&
          !(elem.isBF16() && accTy.isF32()) && !elem.isSignlessInteger(8) &&
          !elem.isSignlessInteger(16) && !elem.isSignlessInteger(32) &&
          !elem.isSignlessInteger(64))
        return rewriter.notifyMatchFailure(op, "unsupported matmul input");
    }
    auto bTy = cast<MemRefType>(operands[1].getType());
    // Scalable bf16 memory lowering needs a unit stride along N.
    if (scalable && bTy.getElementType().isBF16()) {
      SmallVector<int64_t> strides;
      int64_t offset;
      if (failed(bTy.getStridesAndOffset(strides, offset)) ||
          strides[llvm::find(dims[1], *nDim) - dims[1].begin()] != 1)
        return rewriter.notifyMatchFailure(op, "strided scalable bf16 input");
    }

    Location loc = op->getLoc();
    auto index = [&](OpBuilder &builder, int64_t value) -> Value {
      return arith::ConstantIndexOp::create(builder, loc, value);
    };
    auto staticShape = matmul.getStaticLoopRanges();
    SmallVector<Value> bounds(rank);
    for (unsigned dim : llvm::seq(rank)) {
      if (!ShapedType::isDynamic(staticShape[dim])) {
        bounds[dim] = index(rewriter, staticShape[dim]);
        continue;
      }
      for (unsigned operand : {2u, 0u, 1u}) {
        auto found = llvm::find(dims[operand], dim);
        if (found == dims[operand].end())
          continue;
        bounds[dim] = dimOrConstant(rewriter, loc, operands[operand],
                                    found - dims[operand].begin());
        break;
      }
    }
    for (unsigned operand : {1u, 2u}) {
      auto &order = dims[operand];
      auto column = llvm::find(order, *nDim);
      if (column == order.end() - 1)
        continue;
      SmallVector<int64_t> permutation;
      for (unsigned axis : llvm::seq(unsigned(order.size())))
        if (order[axis] != *nDim)
          permutation.push_back(axis);
      permutation.push_back(column - order.begin());
      auto map = AffineMap::getPermutationMap(permutation, getContext());
      operands[operand] = memref::TransposeOp::create(
          rewriter, loc, operands[operand], AffineMapAttr::get(map));
      order.erase(column);
      order.push_back(*nDim);
    }

    // Budget registers for the accumulators, operands and temporaries.
    int sew = accTy.getIntOrFloatBitWidth();
    int lmul = scalable && regs >= 16 ? 2 : 1;
    int width = std::max(1, (scalable ? 64 * lmul : bits) / sew);
    int64_t knownN = staticShape[*nDim];
    if (knownN > 0) {
      int64_t cap = scalable ? knownN / (bits / 64) : knownN;
      width = std::min<int64_t>(
          width, llvm::bit_floor(uint64_t(std::max<int64_t>(1, cap))));
    }
    int groups = regs / (scalable ? std::max(1, width * sew / 64) : 1);
    int nr = groups >= 12 ? 2 : 1;
    if (knownN >= 0 && knownN < nr * width * (scalable ? bits / 64 : 1))
      nr = 1;
    int mr = std::clamp((groups - nr - 3) / nr, 1, 8);
    mr = int(llvm::bit_floor(unsigned(mr)));
    int64_t knownM = staticShape[*mDim];
    if (knownM > 0)
      mr = std::min<int64_t>(mr, knownM);

    Value zero = index(rewriter, 0);
    Value one = index(rewriter, 1);
    Value widthVal = index(rewriter, width);
    if (scalable)
      widthVal =
          arith::MulIOp::create(rewriter, loc, widthVal,
                                vector::VectorScaleOp::create(rewriter, loc));
    auto add = [&](OpBuilder &builder, Value origin, Value delta) -> Value {
      return arith::AddIOp::create(builder, loc, origin, delta);
    };
    auto fullEnd = [&](OpBuilder &builder, Value extent, Value step) -> Value {
      Value remain = arith::RemUIOp::create(builder, loc, extent, step);
      return arith::SubIOp::create(builder, loc, extent, remain);
    };
    Value mStep = index(rewriter, mr);
    Value mEnd = fullEnd(rewriter, bounds[*mDim], mStep);
    Value nStep = nr == 1 ? widthVal
                          : arith::MulIOp::create(rewriter, loc, widthVal,
                                                  index(rewriter, nr))
                                .getResult();
    Value nEnd = fullEnd(rewriter, bounds[*nDim], nStep);
    auto vectorOf = [](Type elem) {
      return buddy::vir::DynamicVectorType::get({ShapedType::kDynamic}, elem);
    };
    auto accVecTy = vectorOf(accTy);
    SmallVector<Value> ivs(rank);
    auto indices = [&](unsigned operand) {
      return llvm::map_to_vector(dims[operand],
                                 [&](unsigned dim) { return ivs[dim]; });
    };
    auto scalarExtend = [&](OpBuilder &builder, Value scalar) -> Value {
      switch ((*extensions)[0]) {
      case MatmulExtension::None:
        return scalar;
      case MatmulExtension::Float:
        return arith::ExtFOp::create(builder, loc, accTy, scalar,
                                     arith::ExtFOp::Properties{});
      case MatmulExtension::Signed:
        return arith::ExtSIOp::create(builder, loc, accTy, scalar);
      case MatmulExtension::Unsigned:
        return arith::ExtUIOp::create(builder, loc, accTy, scalar);
      }
      llvm_unreachable("invalid matmul extension");
    };

    auto tile = [&](OpBuilder &builder, Value row, Value column, Value vl,
                    int rows, int cols) {
      OpBuilder::InsertionGuard guard(builder);
      auto setVl = buddy::vir::SetVLOp::create(builder, loc, TypeRange{},
                                               ValueRange{vl});
      setVl->setAttr("vir.matmul_width", builder.getI64IntegerAttr(width));
      if (scalable)
        setVl->setAttr("vir.matmul_scalable", builder.getUnitAttr());
      builder.setInsertionPointToStart(&setVl.getRegion().emplaceBlock());
      SmallVector<Value> rowIndices{row}, columnIndices{column};
      for (int offset = 1; offset < rows; ++offset)
        rowIndices.push_back(add(builder, row, index(builder, offset)));
      for (int offset = 1; offset < cols; ++offset)
        columnIndices.push_back(
            add(builder, column,
                arith::MulIOp::create(builder, loc, widthVal,
                                      index(builder, offset))));
      SmallVector<Value> acc;
      for (Value rowIndex : rowIndices) {
        ivs[*mDim] = rowIndex;
        for (Value columnIndex : columnIndices) {
          ivs[*nDim] = columnIndex;
          acc.push_back(buddy::vir::LoadOp::create(builder, loc, accVecTy,
                                                   operands[2], indices(2)));
        }
      }
      auto reduce = [&](auto &self, OpBuilder &at, unsigned depth,
                        ValueRange carry) -> SmallVector<Value> {
        if (depth < reductions.size()) {
          unsigned dim = reductions[depth];
          auto loop = scf::ForOp::create(
              at, loc, zero, bounds[dim], one, carry,
              [&](OpBuilder &body, Location, Value iv, ValueRange args) {
                ivs[dim] = iv;
                auto next = self(self, body, depth + 1, args);
                scf::YieldOp::create(body, loc, next);
              });
          return llvm::map_to_vector(loop.getResults(),
                                     [](Value value) { return value; });
        }
        SmallVector<Value> right, next;
        for (Value columnIndex : columnIndices) {
          ivs[*nDim] = columnIndex;
          Value val = buddy::vir::LoadOp::create(
              at, loc, vectorOf(bTy.getElementType()), operands[1], indices(1));
          if ((*extensions)[1] == MatmulExtension::Float)
            val = buddy::vir::ExtFOp::create(at, loc, accVecTy, val);
          else if ((*extensions)[1] != MatmulExtension::None)
            val =
                (*extensions)[1] == MatmulExtension::Unsigned
                    ? Value(buddy::vir::ExtUIOp::create(at, loc, accVecTy, val))
                    : Value(
                          buddy::vir::ExtSIOp::create(at, loc, accVecTy, val));
          right.push_back(val);
        }
        for (Value rowIndex : rowIndices) {
          ivs[*mDim] = rowIndex;
          Value scalar =
              memref::LoadOp::create(at, loc, operands[0], indices(0));
          Value left = buddy::vir::BroadcastOp::create(
              at, loc, accVecTy, scalarExtend(at, scalar));
          for (Value rhs : right) {
            Value old = carry[next.size()];
            if (isa<FloatType>(accTy)) {
              next.push_back(
                  buddy::vir::FMAOp::create(at, loc, accVecTy, left, rhs, old));
            } else {
              Value product = arith::MulIOp::create(at, loc, left, rhs);
              next.push_back(arith::AddIOp::create(at, loc, old, product));
            }
          }
        }
        return next;
      };
      auto finalAcc = reduce(reduce, builder, 0, acc);
      unsigned position = 0;
      for (Value rowIndex : rowIndices) {
        ivs[*mDim] = rowIndex;
        for (Value columnIndex : columnIndices) {
          ivs[*nDim] = columnIndex;
          buddy::vir::StoreOp::create(builder, loc, finalAcc[position++],
                                      operands[2], indices(2));
        }
      }
      vector::YieldOp::create(builder, loc);
    };
    auto columns = [&](OpBuilder &builder, Value row, int rows) {
      scf::ForOp::create(builder, loc, zero, nEnd, nStep, ValueRange{},
                         [&](OpBuilder &body, Location, Value col, ValueRange) {
                           tile(body, row, col, widthVal, rows, nr);
                           scf::YieldOp::create(body, loc);
                         });
      Value remaining =
          arith::SubIOp::create(builder, loc, bounds[*nDim], nEnd);
      tile(builder, row, nEnd, remaining, rows, 1);
    };
    auto rows = [&](OpBuilder &builder) {
      scf::ForOp::create(builder, loc, zero, mEnd, mStep, ValueRange{},
                         [&](OpBuilder &body, Location, Value row, ValueRange) {
                           columns(body, row, mr);
                           scf::YieldOp::create(body, loc);
                         });
      if (knownM >= 0) {
        if (int tail = knownM % mr)
          columns(builder, mEnd, tail);
      } else if (mr > 1) {
        scf::ForOp::create(
            builder, loc, mEnd, bounds[*mDim], one, ValueRange{},
            [&](OpBuilder &body, Location, Value row, ValueRange) {
              columns(body, row, 1);
              scf::YieldOp::create(body, loc);
            });
      }
    };
    if (bDim) {
      scf::ForOp::create(
          rewriter, loc, zero, bounds[*bDim], one, ValueRange{},
          [&](OpBuilder &body, Location, Value batch, ValueRange) {
            ivs[*bDim] = batch;
            rows(body);
            scf::YieldOp::create(body, loc);
          });
    } else {
      rows(rewriter);
    }
    rewriter.eraseOp(op);
    return success();
  }

  int bits, regs;
  bool scalable;
};

struct LinalgMatmulToVIRPattern : public RewritePattern {
  LinalgMatmulToVIRPattern(MLIRContext *ctx)
      : RewritePattern(MatchAnyOpTypeTag(), /*benefit=*/2, ctx) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    auto matmulOp = dyn_cast<linalg::MatmulOp>(op);
    if (!matmulOp)
      return rewriter.notifyMatchFailure(op, "expected linalg.matmul");
    return lowerMatmulToVIR(matmulOp, rewriter);
  }
};

struct LinalgContractionNamedToVIRPattern : public RewritePattern {
  LinalgContractionNamedToVIRPattern(MLIRContext *ctx)
      : RewritePattern(MatchAnyOpTypeTag(), /*benefit=*/3, ctx) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    if (auto matmul = dyn_cast<linalg::MatmulTransposeAOp>(op))
      return lowerRank2MatmulLikeToVIR(op, rewriter, matmul.getInputs()[0],
                                       matmul.getInputs()[1],
                                       matmul.getOutputs()[0],
                                       /*transposeA=*/true,
                                       /*transposeB=*/false);
    if (auto matmul = dyn_cast<linalg::MatmulTransposeBOp>(op))
      return lowerRank2MatmulLikeToVIR(op, rewriter, matmul.getInputs()[0],
                                       matmul.getInputs()[1],
                                       matmul.getOutputs()[0],
                                       /*transposeA=*/false,
                                       /*transposeB=*/true);
    if (auto batch = dyn_cast<linalg::BatchMatmulOp>(op))
      return lowerBatchMatmulLikeToVIR(op, rewriter, batch.getInputs()[0],
                                       batch.getInputs()[1],
                                       batch.getOutputs()[0],
                                       /*transposeA=*/false,
                                       /*transposeB=*/false);
    if (auto batch = dyn_cast<linalg::BatchMatmulTransposeAOp>(op))
      return lowerBatchMatmulLikeToVIR(op, rewriter, batch.getInputs()[0],
                                       batch.getInputs()[1],
                                       batch.getOutputs()[0],
                                       /*transposeA=*/true,
                                       /*transposeB=*/false);
    if (auto batch = dyn_cast<linalg::BatchMatmulTransposeBOp>(op))
      return lowerBatchMatmulLikeToVIR(op, rewriter, batch.getInputs()[0],
                                       batch.getInputs()[1],
                                       batch.getOutputs()[0],
                                       /*transposeA=*/false,
                                       /*transposeB=*/true);
    if (auto contract = dyn_cast<linalg::ContractOp>(op))
      return lowerBatchMatmulLikeToVIR(op, rewriter, contract.getInputs()[0],
                                       contract.getInputs()[1],
                                       contract.getOutputs()[0],
                                       /*transposeA=*/false,
                                       /*transposeB=*/false);
    if (auto vecmat = dyn_cast<linalg::VecmatOp>(op))
      return lowerVecmatToVIR(vecmat, rewriter);
    if (auto matvec = dyn_cast<linalg::MatvecOp>(op))
      return lowerMatvecToVIR(matvec, rewriter);
    if (auto dot = dyn_cast<linalg::DotOp>(op))
      return lowerDotToVIR(dot, rewriter);
    if (auto batchMatvec = dyn_cast<linalg::BatchMatvecOp>(op))
      return lowerBatchMatvecToVIR(batchMatvec, rewriter);
    if (auto batchVecmat = dyn_cast<linalg::BatchVecmatOp>(op))
      return lowerBatchVecmatToVIR(batchVecmat, rewriter);
    if (auto batchReduceMatmul = dyn_cast<linalg::BatchReduceMatmulOp>(op))
      return lowerBatchReduceMatmulToVIR(batchReduceMatmul, rewriter);
    if (auto mmt4d = dyn_cast<linalg::Mmt4DOp>(op))
      return lowerMmt4DToVIR(mmt4d, rewriter);
    if (auto batchMmt4d = dyn_cast<linalg::BatchMmt4DOp>(op))
      return lowerBatchMmt4DToVIR(batchMmt4d, rewriter);
    if (auto fillRng = dyn_cast<linalg::FillRng2DOp>(op))
      return lowerFillRng2DToVIR(fillRng, rewriter);
    if (auto softmax = dyn_cast<linalg::SoftmaxOp>(op))
      return lowerSoftmaxToVIR(softmax, rewriter);
    return rewriter.notifyMatchFailure(op, "not a supported named contraction");
  }
};

/// linalg.conv_2d_nhwc_hwcf / conv_2d_nhwc_fhwc to VIR, vectorized along the
/// output channels F (the last dim of the output and of an HWCF filter):
///
///   out[n, oh, ow, :] += in[n, oh * sh + kh * dh, ow * sw + kw * dw, c]
///                        * w[kh, kw, c, :]
///
/// one broadcast input element and one fma per (kh, kw, c): every vector
/// access is contiguous and no reduction crosses lanes. An FHWC filter is
/// copied into an HWCF buffer first. The rows (n, oh) of the output run in
/// parallel, each in a vir.set_vl of F lanes, one output pixel after the
/// other (-lower-vir-to-vector jams the pixels that share each filter load,
/// as many as the registers hold).
static LogicalResult lowerConv2DNhwcToVIR(linalg::LinalgOp op, bool fhwc,
                                          DenseIntElementsAttr strides,
                                          DenseIntElementsAttr dilations,
                                          PatternRewriter &rewriter) {
  if (!op.hasPureBufferSemantics())
    return rewriter.notifyMatchFailure(op, "expected pure buffer semantics");
  Location loc = op.getLoc();
  Value in = op.getDpsInputs()[0];
  Value w = op.getDpsInputs()[1];
  Value out = op.getDpsInits()[0];
  auto inTy = dyn_cast<MemRefType>(in.getType());
  auto wTy = dyn_cast<MemRefType>(w.getType());
  auto outTy = dyn_cast<MemRefType>(out.getType());
  if (!inTy || !wTy || !outTy)
    return rewriter.notifyMatchFailure(op, "expected memref operands");
  Type elemTy = outTy.getElementType();
  if (!isa<FloatType>(elemTy) || inTy.getElementType() != elemTy ||
      wTy.getElementType() != elemTy)
    return rewriter.notifyMatchFailure(
        op, "expected matching floating-point element types");
  int64_t sh = strides.getValues<int64_t>()[0];
  int64_t sw = strides.getValues<int64_t>()[1];
  int64_t dh = dilations.getValues<int64_t>()[0];
  int64_t dw = dilations.getValues<int64_t>()[1];

  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
  // the filter dims [f, kh, kw, c] (FHWC) or [kh, kw, c, f] (HWCF)
  unsigned fDim = fhwc ? 0 : 3, khDim = fhwc ? 1 : 0;
  Value f = dimOrConstant(rewriter, loc, w, fDim);
  Value kh = dimOrConstant(rewriter, loc, w, khDim);
  Value kw = dimOrConstant(rewriter, loc, w, khDim + 1);
  Value c = dimOrConstant(rewriter, loc, w, khDim + 2);
  Value batch = dimOrConstant(rewriter, loc, out, 0);
  Value oh = dimOrConstant(rewriter, loc, out, 1);
  Value ow = dimOrConstant(rewriter, loc, out, 2);

  // An FHWC filter as HWCF: filter[kh, kw, c, f] = w[f, kh, kw, c].
  Value filter = w;
  if (fhwc) {
    SmallVector<int64_t> shape;
    SmallVector<Value> dynSizes;
    for (unsigned d : {1u, 2u, 3u, 0u}) {
      shape.push_back(wTy.getDimSize(d));
      if (wTy.isDynamicDim(d))
        dynSizes.push_back(memref::DimOp::create(rewriter, loc, w, d));
    }
    filter = memref::AllocOp::create(rewriter, loc,
                                     MemRefType::get(shape, elemTy), dynSizes);
    scf::ParallelOp::create(
        rewriter, loc, ValueRange{c0, c0, c0}, ValueRange{kh, kw, c},
        ValueRange{c1, c1, c1}, [&](OpBuilder &b, Location l, ValueRange ivs) {
          scf::ForOp::create(
              b, l, c0, f, c1, ValueRange{},
              [&](OpBuilder &fb, Location fl, Value fi, ValueRange) {
                Value v = memref::LoadOp::create(
                    fb, fl, w, ValueRange{fi, ivs[0], ivs[1], ivs[2]});
                memref::StoreOp::create(fb, fl, v, filter,
                                        ValueRange{ivs[0], ivs[1], ivs[2], fi});
                scf::YieldOp::create(fb, fl);
              });
        });
  }

  auto vecTy =
      buddy::vir::DynamicVectorType::get({ShapedType::kDynamic}, elemTy);
  scf::ParallelOp::create(
      rewriter, loc, ValueRange{c0, c0}, ValueRange{batch, oh},
      ValueRange{c1, c1}, [&](OpBuilder &, Location l, ValueRange nh) {
        Value n = nh[0], row = nh[1];
        buddy::vir::SetVLOp setVl = createSetVLRegion(rewriter, l, f);
        auto idx = [&](OpBuilder &b, int64_t v) {
          return arith::ConstantIndexOp::create(b, l, v).getResult();
        };
        Value z = idx(rewriter, 0), one = idx(rewriter, 1);
        Value ih0 = arith::MulIOp::create(rewriter, l, row, idx(rewriter, sh));
        // each output pixel of the row, accumulated in a vector
        scf::ForOp::create(
            rewriter, l, z, ow, one, ValueRange{},
            [&](OpBuilder &b, Location, Value o, ValueRange) {
              Value iw0 = arith::MulIOp::create(b, l, o, idx(b, sw));
              Value acc = buddy::vir::LoadOp::create(b, l, vecTy, out,
                                                     ValueRange{n, row, o, z});
              auto loopKh = scf::ForOp::create(
                  b, l, z, kh, one, acc,
                  [&](OpBuilder &hb, Location, Value khi, ValueRange hAcc) {
                    Value ih = arith::AddIOp::create(
                        hb, l, ih0,
                        arith::MulIOp::create(hb, l, khi, idx(hb, dh)));
                    auto loopKw = scf::ForOp::create(
                        hb, l, z, kw, one, hAcc,
                        [&](OpBuilder &wb, Location, Value kwi,
                            ValueRange wAcc) {
                          Value iw = arith::AddIOp::create(
                              wb, l, iw0,
                              arith::MulIOp::create(wb, l, kwi, idx(wb, dw)));
                          auto loopC = scf::ForOp::create(
                              wb, l, z, c, one, wAcc,
                              [&](OpBuilder &cb, Location, Value ci,
                                  ValueRange cAcc) {
                                Value wv = buddy::vir::LoadOp::create(
                                    cb, l, vecTy, filter,
                                    ValueRange{khi, kwi, ci, z});
                                Value x = memref::LoadOp::create(
                                    cb, l, in, ValueRange{n, ih, iw, ci});
                                Value xv = buddy::vir::BroadcastOp::create(
                                    cb, l, vecTy, x);
                                Value next = buddy::vir::FMAOp::create(
                                    cb, l, vecTy, xv, wv, cAcc[0]);
                                scf::YieldOp::create(cb, l, next);
                              });
                          scf::YieldOp::create(wb, l, loopC.getResults());
                        });
                    scf::YieldOp::create(hb, l, loopKw.getResults());
                  });
              buddy::vir::StoreOp::create(b, l, loopKh.getResult(0), out,
                                          ValueRange{n, row, o, z});
              scf::YieldOp::create(b, l);
            });
        vector::YieldOp::create(rewriter, l);
        rewriter.setInsertionPointAfter(setVl);
      });
  if (fhwc)
    memref::DeallocOp::create(rewriter, loc, filter);
  rewriter.eraseOp(op);
  return success();
}

struct LinalgConvToVIRPattern : public RewritePattern {
  LinalgConvToVIRPattern(MLIRContext *ctx)
      : RewritePattern(MatchAnyOpTypeTag(), /*benefit=*/3, ctx) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    if (auto conv = dyn_cast<linalg::Conv2DNhwcHwcfOp>(op))
      return lowerConv2DNhwcToVIR(conv, /*fhwc=*/false, conv.getStrides(),
                                  conv.getDilations(), rewriter);
    if (auto conv = dyn_cast<linalg::Conv2DNhwcFhwcOp>(op))
      return lowerConv2DNhwcToVIR(conv, /*fhwc=*/true, conv.getStrides(),
                                  conv.getDilations(), rewriter);
    return rewriter.notifyMatchFailure(op, "not a supported convolution");
  }
};

class LinalgToVIRPass
    : public PassWrapper<LinalgToVIRPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LinalgToVIRPass)
  LinalgToVIRPass() = default;
  LinalgToVIRPass(const LinalgToVIRPass &other) : PassWrapper(other) {}

  Option<int> targetVectorBits{
      *this, "target-vector-bits",
      llvm::cl::desc("Vector register width in bits for matmul blocking"),
      llvm::cl::init(0)};
  Option<int> targetVectorRegs{
      *this, "target-vector-regs",
      llvm::cl::desc("Vector register count for matmul blocking"),
      llvm::cl::init(0)};
  Option<bool> useScalable{
      *this, "use-scalable",
      llvm::cl::desc(
          "Use runtime vscale to size matmul tiles for an RVV target"),
      llvm::cl::init(false)};

  Option<bool> expOnly{
      *this, "exp-only",
      llvm::cl::desc("Only vectorize parallel generic kernels containing exp"),
      llvm::cl::init(false)};

  StringRef getArgument() const final { return "lower-linalg-to-vir"; }
  StringRef getDescription() const final {
    return "Lower Linalg Dialect to VIR Dialect (dynamic vectors).";
  }

  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    RewritePatternSet patterns(ctx);
    if (!expOnly) {
      patterns.add<LinalgFillRank0Pattern>(ctx);
      patterns.add<LinalgReduceToVIRPattern>(ctx);
      patterns.add<LinalgContractionNamedToVIRPattern>(ctx);
      patterns.add<LinalgConvToVIRPattern>(ctx);
      bool hasRegisterBudget = targetVectorBits.getNumOccurrences() > 0 ||
                               targetVectorRegs.getNumOccurrences() > 0;
      if ((hasRegisterBudget &&
           (targetVectorBits < (useScalable ? 64 : 8) ||
            !llvm::isPowerOf2_32(targetVectorBits) || targetVectorRegs <= 0)) ||
          (useScalable && !hasRegisterBudget)) {
        getOperation().emitError(
            "matmul blocking requires a power-of-two target-vector-bits "
            "and a positive target-vector-regs");
        return signalPassFailure();
      }
      if (hasRegisterBudget)
        patterns.add<LinalgTiledMatmulToVIRPattern>(
            ctx, targetVectorBits, targetVectorRegs, useScalable);
      patterns.add<LinalgMatmulToVIRPattern>(ctx);
    }
    patterns.add<LinalgGenericToVIRPattern>(ctx, expOnly);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect,
                    math::MathDialect, memref::MemRefDialect, scf::SCFDialect,
                    buddy::vir::VIRDialect, vector::VectorDialect>();
  }
};

} // namespace

namespace mlir {
namespace buddy {

void registerLinalgToVIRPass() { PassRegistration<LinalgToVIRPass>(); }

} // namespace buddy
} // namespace mlir

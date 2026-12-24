//===- AttentionSoftmaxFusion.cpp - Attention softmax and erf -------===//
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

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace {

//===----------------------------------------------------------------------===//
// Tensor-level softmax fusion before bufferization
//===----------------------------------------------------------------------===//

static bool isZeroFloatSplat(Value v) {
  auto cst = v.getDefiningOp<arith::ConstantOp>();
  if (!cst)
    return false;
  auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
  if (!dense || !dense.isSplat())
    return false;
  if (!isa<FloatType>(dense.getElementType()))
    return false;
  return dense.getSplatValue<APFloat>().isZero();
}

static bool isPureParallelGeneric(linalg::GenericOp op) {
  return llvm::all_of(op.getIteratorTypesArray(), linalg::isParallelIterator);
}

static Operation *getSingleBodyOp(linalg::GenericOp op) {
  Block *body = op.getBody();
  if (!body || body->getOperations().size() != 2)
    return nullptr;
  auto yield = dyn_cast<linalg::YieldOp>(body->getTerminator());
  if (!yield || yield.getNumOperands() != 1)
    return nullptr;
  Operation &front = body->front();
  if (front.getNumResults() != 1 || yield.getOperand(0) != front.getResult(0))
    return nullptr;
  return &front;
}

// Fold elementwise addf with a broadcast zero constant tensor: add(x, 0) -> x.
struct FoldAddZeroTensorPattern : public OpRewritePattern<linalg::GenericOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics() || op.getNumDpsInputs() != 2 ||
        op.getNumDpsInits() != 1 || op.getNumResults() != 1 ||
        !isPureParallelGeneric(op))
      return failure();
    auto addOp = dyn_cast_or_null<arith::AddFOp>(getSingleBodyOp(op));
    // Adding +0.0 to -0.0 changes its sign under default rounding.
    if (!addOp ||
        !bitEnumContainsAll(addOp.getFastmath(), arith::FastMathFlags::nsz))
      return failure();
    Block *body = op.getBody();
    Value arg0 = body->getArgument(0);
    Value arg1 = body->getArgument(1);
    if (!((addOp.getLhs() == arg0 && addOp.getRhs() == arg1) ||
          (addOp.getLhs() == arg1 && addOp.getRhs() == arg0)))
      return failure();
    auto maps = op.getIndexingMapsArray();
    if (maps.size() != 3 || !maps[2].isIdentity())
      return failure();

    Value in0 = op.getDpsInputs()[0];
    Value in1 = op.getDpsInputs()[1];
    Type outTy = op.getResult(0).getType();
    if (isZeroFloatSplat(in1) && in0.getType() == outTy &&
        maps[0].isIdentity()) {
      rewriter.replaceOp(op, in0);
      return success();
    }
    if (isZeroFloatSplat(in0) && in1.getType() == outTy &&
        maps[1].isIdentity()) {
      rewriter.replaceOp(op, in1);
      return success();
    }
    return failure();
  }
};

// Check the reduction's actual SSA operands and yielded value, not only
// its opcode. A non-neutral seed changes the softmax denominator.
static bool combinesBothArgs(Operation *op, Block *body) {
  return (op->getOperand(0) == body->getArgument(0) &&
          op->getOperand(1) == body->getArgument(1)) ||
         (op->getOperand(0) == body->getArgument(1) &&
          op->getOperand(1) == body->getArgument(0));
}

static bool matchesReduction(linalg::ReduceOp op, bool isMax) {
  if (!op || !op.hasPureTensorSemantics() || op.getNumDpsInputs() != 1 ||
      op.getNumDpsInits() != 1)
    return false;
  Block *body = op.getBody();
  if (body->getOperations().size() != 2)
    return false;
  Operation &combine = body->front();
  if (!(isMax ? isa<arith::MaximumFOp>(combine)
              : isa<arith::AddFOp>(combine)) ||
      !combinesBothArgs(&combine, body) ||
      body->getTerminator()->getOperand(0) != combine.getResult(0))
    return false;

  Value init = op.getDpsInits()[0];
  if (auto fill = init.getDefiningOp<linalg::FillOp>())
    init = fill.getInputs()[0];
  APFloat seed(0.0f);
  if (!matchPattern(init, m_ConstantFloat(&seed)))
    return false;
  if (!isMax)
    return seed.isZero();
  // TOSA uses the lowest finite value, including for masked rows.
  return seed.isNegative() && (seed.isInfinity() || seed.isLargest());
}

static bool hasIdentityMaps(linalg::GenericOp op) {
  return llvm::all_of(op.getIndexingMapsArray(),
                      [](AffineMap map) { return map.isIdentity(); });
}

// Match PyTorch/TOSA decomposed softmax:
//   max  = reduce_max(x, dim=last)
//   sub1 = x - expand(max)
//   exp1 = math.exp(sub1)
//   sum  = reduce_add(exp1, dim=last)
//   logS = math.log(expand(sum))
//   lse  = expand(max) + logS
//   sub2 = x - lse
//   out  = math.exp(sub2)
// and rewrite `out` directly into `linalg.softmax dimension(last) ins(x)`.
struct FoldLogSoftmaxExpPattern : public OpRewritePattern<math::ExpOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(math::ExpOp exp2Op,
                                PatternRewriter &rewriter) const override {
    auto resTy = dyn_cast<RankedTensorType>(exp2Op.getType());
    if (!resTy || !resTy.hasStaticShape() || resTy.getRank() < 2)
      return failure();
    Type elemTy = resTy.getElementType();
    if (!elemTy.isF16() && !elemTy.isF32())
      return failure();
    int64_t rank = resTy.getRank();
    int64_t lastDim = rank - 1;

    auto matchBroadcastLastDimSub = [&](linalg::GenericOp subOp, Value &lhs,
                                        Value &rhs) -> bool {
      if (!subOp || !subOp.hasPureTensorSemantics() ||
          subOp.getNumDpsInputs() != 2 || subOp.getNumDpsInits() != 1 ||
          !isPureParallelGeneric(subOp))
        return false;
      auto sub = dyn_cast_or_null<arith::SubFOp>(getSingleBodyOp(subOp));
      if (!sub || sub.getLhs() != subOp.getBody()->getArgument(0) ||
          sub.getRhs() != subOp.getBody()->getArgument(1))
        return false;
      auto maps = subOp.getIndexingMapsArray();
      if (maps.size() != 3 || !maps[0].isIdentity() || !maps[2].isIdentity())
        return false;
      // RHS must broadcast along the last dimension: (d0, ..., d_{r-2}, 0).
      auto rhsTy =
          dyn_cast<RankedTensorType>(subOp.getDpsInputs()[1].getType());
      if (!rhsTy || rhsTy.getRank() != rank || rhsTy.getDimSize(lastDim) != 1)
        return false;
      AffineMap rhsMap = maps[1];
      if (rhsMap.getNumResults() != rank)
        return false;
      for (int64_t d = 0; d < lastDim; ++d) {
        if (rhsMap.getResult(d) != rewriter.getAffineDimExpr(d))
          return false;
      }
      auto zeroExpr = dyn_cast<AffineConstantExpr>(rhsMap.getResult(lastDim));
      if (!zeroExpr || zeroExpr.getValue() != 0)
        return false;
      lhs = subOp.getDpsInputs()[0];
      rhs = subOp.getDpsInputs()[1];
      return lhs.getType() == resTy;
    };

    // 1. exp2(sub2(x, lse))
    auto sub2Op = exp2Op.getOperand().getDefiningOp<linalg::GenericOp>();
    Value x, lse;
    if (!matchBroadcastLastDimSub(sub2Op, x, lse))
      return failure();

    // 2. lse = add(maxExp, logSum) (either operand order)
    auto lseOp = lse.getDefiningOp<linalg::GenericOp>();
    if (!lseOp || !lseOp.hasPureTensorSemantics() ||
        lseOp.getNumDpsInputs() != 2 || !isPureParallelGeneric(lseOp))
      return failure();
    auto lseAdd = dyn_cast_or_null<arith::AddFOp>(getSingleBodyOp(lseOp));
    if (!lseAdd || !combinesBothArgs(lseAdd, lseOp.getBody()) ||
        !hasIdentityMaps(lseOp))
      return failure();
    Value lseIn0 = lseOp.getDpsInputs()[0];
    Value lseIn1 = lseOp.getDpsInputs()[1];

    auto matchLogSum = [&](Value cand, Value &sumExpOut) -> bool {
      auto logOp = cand.getDefiningOp<linalg::GenericOp>();
      if (!logOp || !logOp.hasPureTensorSemantics() ||
          logOp.getNumDpsInputs() != 1 || !isPureParallelGeneric(logOp))
        return false;
      auto log = dyn_cast_or_null<math::LogOp>(getSingleBodyOp(logOp));
      if (!log || !hasIdentityMaps(logOp) ||
          log.getOperand() != logOp.getBody()->getArgument(0))
        return false;
      sumExpOut = logOp.getDpsInputs()[0];
      return true;
    };

    Value maxExp, sumExp;
    if (matchLogSum(lseIn1, sumExp)) {
      maxExp = lseIn0;
    } else if (matchLogSum(lseIn0, sumExp)) {
      maxExp = lseIn1;
    } else {
      return failure();
    }

    // 3. sumExp = expand_shape(reduce_add(exp1))
    auto sumExpandOp = sumExp.getDefiningOp<tensor::ExpandShapeOp>();
    if (!sumExpandOp)
      return failure();
    auto sumRedOp = sumExpandOp.getSrc().getDefiningOp<linalg::ReduceOp>();
    if (!matchesReduction(sumRedOp, /*isMax=*/false) ||
        sumRedOp.getDimensions() != ArrayRef<int64_t>{lastDim})
      return failure();
    // 4. exp1 = math.exp(sub1(x, maxExp))
    auto exp1Op = sumRedOp.getDpsInputs()[0].getDefiningOp<math::ExpOp>();
    if (!exp1Op)
      return failure();
    auto sub1Op = exp1Op.getOperand().getDefiningOp<linalg::GenericOp>();
    Value x1, maxExp1;
    if (!matchBroadcastLastDimSub(sub1Op, x1, maxExp1) || x1 != x ||
        maxExp1 != maxExp)
      return failure();

    // 5. maxExp = expand_shape(reduce_max(x))
    auto maxExpandOp = maxExp.getDefiningOp<tensor::ExpandShapeOp>();
    if (!maxExpandOp)
      return failure();
    auto maxRedOp = maxExpandOp.getSrc().getDefiningOp<linalg::ReduceOp>();
    if (!matchesReduction(maxRedOp, /*isMax=*/true) ||
        maxRedOp.getDpsInputs()[0] != x ||
        maxRedOp.getDimensions() != ArrayRef<int64_t>{lastDim})
      return failure();
    Location loc = exp2Op.getLoc();
    Value emptyOut =
        tensor::EmptyOp::create(rewriter, loc, resTy.getShape(), elemTy);
    auto softmax =
        linalg::SoftmaxOp::create(rewriter, loc, TypeRange{resTy}, x, emptyOut,
                                  static_cast<uint64_t>(lastDim));
    rewriter.replaceOp(exp2Op, softmax.getResults());
    return success();
  }
};

// Match the stabilized softmax emitted by torch.softmax before TOSA
// broadcasts become indexing maps. Keep surrounding casts so the reduction
// still uses the original FP32 values.
struct FoldTosaSoftmaxPattern : public OpRewritePattern<tosa::MulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tosa::MulOp mul,
                                PatternRewriter &rewriter) const override {
    auto ty = dyn_cast<RankedTensorType>(mul.getType());
    if (!ty || !ty.hasStaticShape() || ty.getRank() < 2 ||
        !ty.getElementType().isF32() || ty.getDimSize(ty.getRank() - 1) < 16 ||
        ty.getDimSize(ty.getRank() - 1) > 8192 || !ty.getNumElements())
      return failure();

    auto exp = mul.getInput1().getDefiningOp<tosa::ExpOp>();
    auto inv = mul.getInput2().getDefiningOp<tosa::ReciprocalOp>();
    if (!exp || !inv || !inv->hasOneUse() || !exp.getResult().hasNUses(2) ||
        exp.getType() != ty)
      return failure();
    auto sum = inv->getOperand(0).getDefiningOp<tosa::ReduceSumOp>();
    auto sub = exp->getOperand(0).getDefiningOp<tosa::SubOp>();
    if (!sum || !sub || !sum->hasOneUse() || !sub->hasOneUse() ||
        sum.getInput() != exp.getResult() || sub.getType() != ty)
      return failure();
    auto max = sub.getInput2().getDefiningOp<tosa::ReduceMaxOp>();
    Value input = sub.getInput1();
    auto axis = static_cast<unsigned>(ty.getRank() - 1);
    if (!max || !max->hasOneUse() || max.getInput() != input ||
        input.getType() != ty || max.getAxis() != axis ||
        sum.getAxis() != axis ||
        max.getNanMode() != tosa::NanPropagationMode::PROPAGATE)
      return failure();
    SmallVector<int64_t> reduced(ty.getShape());
    reduced.back() = 1;
    auto rowTy = RankedTensorType::get(reduced, ty.getElementType());
    if (max.getType() != rowTy || sum.getType() != rowTy ||
        inv.getType() != rowTy)
      return failure();
    auto init = tensor::EmptyOp::create(rewriter, mul.getLoc(), ty.getShape(),
                                        ty.getElementType());
    rewriter.replaceOpWithNewOp<linalg::SoftmaxOp>(mul, TypeRange{ty}, input,
                                                   init.getResult(), axis);
    return success();
  }
};

class FuseAttentionSoftmaxPass
    : public PassWrapper<FuseAttentionSoftmaxPass,
                         OperationPass<func::FuncOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseAttentionSoftmaxPass)
  StringRef getArgument() const final { return "fuse-attention-softmax"; }
  StringRef getDescription() const final {
    return "Fold broadcast-zero mask adds and fuse decomposed "
           "TOSA softmax or log_softmax+exp into linalg.softmax";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect,
                    math::MathDialect, tensor::TensorDialect>();
  }
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<FoldAddZeroTensorPattern, FoldLogSoftmaxExpPattern,
                 FoldTosaSoftmaxPattern>(&getContext());
    GreedyRewriteConfig config;
    config.setUseTopDownTraversal(true);
    if (failed(
            applyPatternsGreedily(getOperation(), std::move(patterns), config)))
      signalPassFailure();
  }
};

//===----------------------------------------------------------------------===//
// Shared row layout for bufferized vector kernels
//===----------------------------------------------------------------------===//

static bool hasMatchingRows(MemRefType input, MemRefType output) {
  if (!input || !output || !input.hasStaticShape() || input.getRank() < 2 ||
      input.getShape() != output.getShape() ||
      input.getElementType() != output.getElementType())
    return false;
  Type elem = input.getElementType();
  return elem.isF16() || elem.isF32();
}

// Decompose a flat row index into the outer (all but last) indices.
static SmallVector<Value> outerIndices(OpBuilder &b, Location loc,
                                       ArrayRef<int64_t> shape, Value flatRow) {
  int64_t rank = shape.size();
  SmallVector<Value> indices(rank - 1);
  Value rem = flatRow;
  for (int64_t d = rank - 2; d >= 0; --d) {
    if (d == 0) {
      indices[d] = rem;
    } else {
      Value dimCst = arith::ConstantIndexOp::create(b, loc, shape[d]);
      indices[d] = arith::RemUIOp::create(b, loc, rem, dimCst);
      rem = arith::DivUIOp::create(b, loc, rem, dimCst);
    }
  }
  return indices;
}

static SmallVector<Value> withCol(ArrayRef<Value> outer, Value col) {
  SmallVector<Value> r(outer.begin(), outer.end());
  r.push_back(col);
  return r;
}

//===----------------------------------------------------------------------===//
// Softmax vectorization
//===----------------------------------------------------------------------===//

// Lower bufferized linalg.softmax (last dim, static shape, f16/f32) into a
// parallel L1-cache-resident RVV FP32 3-pass kernel with vector math.exp.
struct LowerSoftmaxToVectorPattern
    : public OpRewritePattern<linalg::SoftmaxOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::SoftmaxOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getNumResults() != 0)
      return failure();
    Value input = op.getInput();
    Value output = op.getOutput();
    auto inTy = dyn_cast<MemRefType>(input.getType());
    auto outTy = dyn_cast<MemRefType>(output.getType());
    if (!hasMatchingRows(inTy, outTy) || !inTy.isStrided() ||
        !outTy.isStrided())
      return failure();
    int64_t rank = inTy.getRank();
    if (static_cast<int64_t>(op.getDimension()) != rank - 1)
      return failure();
    Type elemTy = inTy.getElementType();
    bool isF16 = elemTy.isF16();

    ArrayRef<int64_t> shape = inTy.getShape();
    int64_t N = shape.back();
    if (N < 16 || N > 8192)
      return failure();
    int64_t outerRows = 1;
    for (int64_t d = 0; d < rank - 1; ++d)
      outerRows *= shape[d];
    if (outerRows < 1)
      return failure();

    constexpr int64_t VF = 32;
    int64_t mainN = (N / VF) * VF;
    int64_t tailN = N - mainN;
    int64_t bufSize = ((N + VF - 1) / VF) * VF;

    Location loc = op.getLoc();
    Type f32Ty = rewriter.getF32Type();
    auto idxCst = [&](int64_t v) -> Value {
      return arith::ConstantIndexOp::create(rewriter, loc, v);
    };
    Value c0 = idxCst(0), c1 = idxCst(1), cVF = idxCst(VF);
    Value cOuter = idxCst(outerRows), cMainN = idxCst(mainN);
    Value fZero = arith::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF32Type(), APFloat(0.0f));
    Value fOne = arith::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF32Type(), APFloat(1.0f));
    Value fNegInf = arith::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF32Type(),
        APFloat::getInf(APFloat::IEEEsingle(), /*Negative=*/true));
    Value elemZero = arith::ConstantOp::create(rewriter, loc, elemTy,
                                               rewriter.getZeroAttr(elemTy));

    auto loadVecTy = VectorType::get({VF}, elemTy);
    auto f32VecTy = VectorType::get({VF}, f32Ty);
    auto maskTy = VectorType::get({VF}, rewriter.getI1Type());

    Value vZeroF32 =
        vector::BroadcastOp::create(rewriter, loc, f32VecTy, fZero);
    Value vNegInf =
        vector::BroadcastOp::create(rewriter, loc, f32VecTy, fNegInf);
    Value vZeroElem =
        vector::BroadcastOp::create(rewriter, loc, loadVecTy, elemZero);

    // Bufferized function arguments can have unknown inner strides.
    // Transfers respect those strides and pad/drop out-of-bounds tail lanes.
    // Keep direct loads and stores on the contiguous fast path.
    auto read = [&](OpBuilder &b, Location l, ValueRange idxs,
                    Value mask = {}) -> Value {
      if (!inTy.isLastDimUnitStride())
        return vector::TransferReadOp::create(b, l, loadVecTy, input, idxs,
                                              elemZero);
      if (mask)
        return vector::MaskedLoadOp::create(b, l, loadVecTy, input, idxs, mask,
                                            vZeroElem);
      return vector::LoadOp::create(b, l, loadVecTy, input, idxs);
    };
    auto write = [&](OpBuilder &b, Location l, Value v, ValueRange idxs,
                     Value mask = {}) {
      if (!outTy.isLastDimUnitStride())
        vector::TransferWriteOp::create(b, l, v, output, idxs);
      else if (mask)
        vector::MaskedStoreOp::create(b, l, output, idxs, mask, v);
      else
        vector::StoreOp::create(b, l, v, output, idxs);
    };

    auto emitRow = [&](OpBuilder &b, Location l, Value rowIdx) {
      SmallVector<Value> outer = outerIndices(b, l, shape, rowIdx);
      Value buf =
          memref::AllocaOp::create(b, l, MemRefType::get({bufSize}, f32Ty));

      // Pass 1: Load row into L1 stack buffer + max.
      Value rowMax;
      if (mainN > 0) {
        auto maxFor = scf::ForOp::create(
            b, l, c0, cMainN, cVF, ValueRange{vNegInf},
            [&](OpBuilder &fb, Location fl, Value k, ValueRange it) {
              auto idxs = withCol(outer, k);
              Value raw = read(fb, fl, idxs);
              Value vf =
                  isF16 ? Value(arith::ExtFOp::create(fb, fl, f32VecTy, raw))
                        : raw;
              vector::StoreOp::create(fb, fl, vf, buf, ValueRange{k});
              Value vmax = arith::MaxNumFOp::create(fb, fl, it[0], vf);
              scf::YieldOp::create(fb, fl, vmax);
            });
        rowMax = vector::ReductionOp::create(
            b, l, vector::CombiningKind::MAXNUMF, maxFor.getResult(0), fNegInf);
      } else {
        rowMax = fNegInf;
      }

      Value tailMask;
      if (tailN > 0) {
        tailMask = vector::CreateMaskOp::create(
            b, l, maskTy,
            ValueRange{arith::ConstantIndexOp::create(b, l, tailN)});
        auto idxs = withCol(outer, cMainN);
        Value raw = read(b, l, idxs, tailMask);
        Value vf =
            isF16 ? Value(arith::ExtFOp::create(b, l, f32VecTy, raw)) : raw;
        Value maskedForMax =
            arith::SelectOp::create(b, l, tailMask, vf, vNegInf);
        vector::StoreOp::create(b, l, maskedForMax, buf, ValueRange{cMainN});
        rowMax = vector::ReductionOp::create(
            b, l, vector::CombiningKind::MAXNUMF, maskedForMax, rowMax);
      }

      // Pass 2: exp(buf - rowMax) via vector math.exp + sum.
      Value vRowMax = vector::BroadcastOp::create(b, l, f32VecTy, rowMax);
      Value rowSum;
      if (mainN > 0) {
        auto sumFor = scf::ForOp::create(
            b, l, c0, cMainN, cVF, ValueRange{vZeroF32},
            [&](OpBuilder &fb, Location fl, Value k, ValueRange it) {
              Value vf =
                  vector::LoadOp::create(fb, fl, f32VecTy, buf, ValueRange{k});
              Value diff = arith::SubFOp::create(fb, fl, vf, vRowMax);
              Value ex = math::ExpOp::create(fb, fl, diff);
              vector::StoreOp::create(fb, fl, ex, buf, ValueRange{k});
              Value vsum = arith::AddFOp::create(fb, fl, it[0], ex);
              scf::YieldOp::create(fb, fl, vsum);
            });
        rowSum = vector::ReductionOp::create(b, l, vector::CombiningKind::ADD,
                                             sumFor.getResult(0), fZero,
                                             arith::FastMathFlags::reassoc);
      } else {
        rowSum = fZero;
      }

      if (tailN > 0) {
        Value vf =
            vector::LoadOp::create(b, l, f32VecTy, buf, ValueRange{cMainN});
        Value diff = arith::SubFOp::create(b, l, vf, vRowMax);
        Value ex = math::ExpOp::create(b, l, diff);
        Value maskedEx = arith::SelectOp::create(b, l, tailMask, ex, vZeroF32);
        vector::StoreOp::create(b, l, maskedEx, buf, ValueRange{cMainN});
        rowSum = vector::ReductionOp::create(b, l, vector::CombiningKind::ADD,
                                             maskedEx, rowSum,
                                             arith::FastMathFlags::reassoc);
      }

      // Pass 3: Normalize by invSum and store to output.
      Value invSum = arith::DivFOp::create(b, l, fOne, rowSum);
      Value vInvSum = vector::BroadcastOp::create(b, l, f32VecTy, invSum);
      if (mainN > 0) {
        scf::ForOp::create(
            b, l, c0, cMainN, cVF, ValueRange{},
            [&](OpBuilder &fb, Location fl, Value k, ValueRange) {
              Value ex =
                  vector::LoadOp::create(fb, fl, f32VecTy, buf, ValueRange{k});
              Value prob = arith::MulFOp::create(fb, fl, ex, vInvSum);
              Value outV =
                  isF16
                      ? Value(arith::TruncFOp::create(fb, fl, loadVecTy, prob))
                      : prob;
              auto idxs = withCol(outer, k);
              write(fb, fl, outV, idxs);
              scf::YieldOp::create(fb, fl);
            });
      }
      if (tailN > 0) {
        Value ex =
            vector::LoadOp::create(b, l, f32VecTy, buf, ValueRange{cMainN});
        Value prob = arith::MulFOp::create(b, l, ex, vInvSum);
        Value outV = isF16
                         ? Value(arith::TruncFOp::create(b, l, loadVecTy, prob))
                         : prob;
        auto idxs = withCol(outer, cMainN);
        write(b, l, outV, idxs, tailMask);
      }
    };

    if (outerRows > 1) {
      scf::ParallelOp::create(rewriter, loc, ValueRange{c0}, ValueRange{cOuter},
                              ValueRange{c1},
                              [&](OpBuilder &pb, Location pl, ValueRange ivs) {
                                emitRow(pb, pl, ivs[0]);
                              });
    } else {
      emitRow(rewriter, loc, c0);
    }

    rewriter.eraseOp(op);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Elementwise vectorization
//===----------------------------------------------------------------------===//

// Vectorize the actual scalar computation produced by elementwise fusion.
// In particular, never infer a GELU formula from the presence of math.erf.
struct LowerUnaryToVectorPattern : public OpRewritePattern<linalg::GenericOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics() || op.getNumDpsInputs() != 1 ||
        op.getNumDpsInits() != 1 || !isPureParallelGeneric(op))
      return failure();
    Block *body = op.getBody();
    if (!hasIdentityMaps(op) || !body->getArgument(1).use_empty() ||
        body->getTerminator()->getOperand(0).getParentBlock() != body)
      return failure();
    bool hasErfOrClamp = false;
    for (Operation &scalar : body->without_terminator()) {
      if (!isa<arith::ExtFOp, arith::TruncFOp, arith::MulFOp, arith::AddFOp,
               arith::MinimumFOp, arith::MaximumFOp, math::ErfOp>(scalar))
        return failure();
      if (llvm::any_of(scalar.getOperandTypes(),
                       [](Type ty) { return !ty.isF16() && !ty.isF32(); }))
        return failure();
      Type ty = scalar.getResult(0).getType();
      if (!ty.isF16() && !ty.isF32())
        return failure();
      hasErfOrClamp |=
          isa<math::ErfOp, arith::MinimumFOp, arith::MaximumFOp>(scalar);
    }
    if (!hasErfOrClamp)
      return failure();

    Value input = op.getDpsInputs()[0];
    Value output = op.getDpsInits()[0];
    auto inTy = dyn_cast<MemRefType>(input.getType());
    auto outTy = dyn_cast<MemRefType>(output.getType());
    if (!hasMatchingRows(inTy, outTy) || !inTy.isLastDimUnitStride() ||
        !outTy.isLastDimUnitStride())
      return failure();
    Type elemTy = inTy.getElementType();

    ArrayRef<int64_t> shape = inTy.getShape();
    int64_t rank = shape.size();
    int64_t N = shape.back();
    if (N < 32)
      return failure();
    int64_t outerRows = 1;
    for (int64_t d = 0; d < rank - 1; ++d)
      outerRows *= shape[d];

    constexpr int64_t VF = 32;
    int64_t mainN = (N / VF) * VF;
    int64_t tailN = N - mainN;

    Location loc = op.getLoc();
    auto vecTy = VectorType::get({VF}, elemTy);
    auto maskTy = VectorType::get({VF}, rewriter.getI1Type());
    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
    Value cVF = arith::ConstantIndexOp::create(rewriter, loc, VF);
    Value cOuter = arith::ConstantIndexOp::create(rewriter, loc, outerRows);
    Value cMainN = arith::ConstantIndexOp::create(rewriter, loc, mainN);
    auto compute = [&](OpBuilder &b, Location l, Value inputVec) {
      IRMapping mapping;
      mapping.map(body->getArgument(0), inputVec);
      for (Operation &scalar : body->without_terminator()) {
        for (Value v : scalar.getOperands()) {
          if (!mapping.contains(v))
            mapping.map(v, vector::BroadcastOp::create(
                               b, l, VectorType::get({VF}, v.getType()), v)
                               .getResult());
        }
        Operation *vec = scalar.clone(mapping);
        vec->getResult(0).setType(
            VectorType::get({VF}, scalar.getResult(0).getType()));
        b.insert(vec);
      }
      return mapping.lookup(body->getTerminator()->getOperand(0));
    };

    auto emitRow = [&](OpBuilder &b, Location l, Value rowIdx) {
      SmallVector<Value> outer = outerIndices(b, l, shape, rowIdx);
      scf::ForOp::create(b, l, c0, cMainN, cVF, ValueRange{},
                         [&](OpBuilder &fb, Location fl, Value k, ValueRange) {
                           auto idxs = withCol(outer, k);
                           Value v = vector::LoadOp::create(fb, fl, vecTy,
                                                            input, idxs);
                           Value r = compute(fb, fl, v);
                           vector::StoreOp::create(fb, fl, r, output, idxs);
                           scf::YieldOp::create(fb, fl);
                         });
      if (tailN > 0) {
        Value mask = vector::CreateMaskOp::create(
            b, l, maskTy,
            ValueRange{arith::ConstantIndexOp::create(b, l, tailN)});
        auto idxs = withCol(outer, cMainN);
        Value vZero =
            arith::ConstantOp::create(b, l, vecTy, b.getZeroAttr(vecTy));
        Value v =
            vector::MaskedLoadOp::create(b, l, vecTy, input, idxs, mask, vZero);
        Value r = compute(b, l, v);
        vector::MaskedStoreOp::create(b, l, output, idxs, mask, r);
      }
    };

    if (outerRows > 1) {
      scf::ParallelOp::create(rewriter, loc, ValueRange{c0}, ValueRange{cOuter},
                              ValueRange{c1},
                              [&](OpBuilder &pb, Location pl, ValueRange ivs) {
                                emitRow(pb, pl, ivs[0]);
                              });
    } else {
      emitRow(rewriter, loc, c0);
    }

    rewriter.eraseOp(op);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Optional FP32 vector math approximation
//===----------------------------------------------------------------------===//

// Apply the approximation only after vectorization, leaving scalar tails
// intact.
static LogicalResult approximateVectorErf(func::FuncOp func) {
  SmallVector<Operation *> erfs;
  func.walk([&](math::ErfOp op) {
    auto type = dyn_cast<VectorType>(op.getType());
    if (type && type.getElementType().isF32())
      erfs.push_back(op);
  });
  if (erfs.empty())
    return success();
  RewritePatternSet approx(func.getContext());
  populatePolynomialApproximateErfPattern(approx);
  GreedyRewriteConfig config;
  config.setStrictness(GreedyRewriteStrictness::ExistingOps);
  return applyOpPatternsGreedily(erfs, std::move(approx), config);
}

class LowerVectorSoftmaxErfPass
    : public PassWrapper<LowerVectorSoftmaxErfPass,
                         OperationPass<func::FuncOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerVectorSoftmaxErfPass)
  LowerVectorSoftmaxErfPass() = default;
  LowerVectorSoftmaxErfPass(const LowerVectorSoftmaxErfPass &other)
      : PassWrapper(other) {}
  Option<bool> approximateErf{*this, "approximate-erf",
                              llvm::cl::desc("Approximate vector FP32 erf"),
                              llvm::cl::init(false)};
  StringRef getArgument() const final { return "lower-vector-softmax-erf"; }
  StringRef getDescription() const final {
    return "Lower bufferized linalg.softmax and elementwise math.erf to "
           "parallel RVV-friendly vector loops";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect,
                    math::MathDialect, memref::MemRefDialect, scf::SCFDialect,
                    vector::VectorDialect>();
  }
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<LowerSoftmaxToVectorPattern, LowerUnaryToVectorPattern>(
        &getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      return signalPassFailure();
    if (approximateErf && failed(approximateVectorErf(getOperation())))
      signalPassFailure();
  }
};
} // namespace

namespace mlir::buddy {
void registerFuseAttentionSoftmaxPass() {
  PassRegistration<FuseAttentionSoftmaxPass>();
}
void registerLowerVectorSoftmaxErfPass() {
  PassRegistration<LowerVectorSoftmaxErfPass>();
}
} // namespace mlir::buddy

//===- TiledAttention.cpp - K3 FP16 tiled attention lowering --------------===//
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

#include "Dialect/IME/IMEOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;
using namespace buddy::ime;

namespace mlir::ime_lowering {
void insertFP16IMECheck(RewriterBase &rewriter, Location loc, ModuleOp module,
                        bool a100, func::FuncOp caller);

namespace {

// Match QKᵀ, scale and optional mask, last-axis softmax, then PV.
// Collect matches before rewriting so shared zero seeds remain visible.
struct AttentionChain {
  linalg::BatchMatmulOp bmm1, bmm2;
  Operation *bmm1Init;
  linalg::FillOp bmm2Fill;
  linalg::GenericOp scaleOp;
  linalg::SoftmaxOp softmax;
  linalg::TransposeOp keyTranspose;
  linalg::GenericOp narrow;
  Value mask;
  int64_t B, M, N, D;
  SmallVector<memref::AllocOp> deadAllocs;
  SmallVector<memref::DeallocOp> deadDeallocs;
};

static bool isMask3DMap(AffineMap map) {
  if (map.getNumDims() != 3 || map.getNumResults() != 3)
    return false;
  MLIRContext *ctx = map.getContext();
  return map ==
         AffineMap::get(3, 0,
                        {getAffineConstantExpr(0, ctx),
                         getAffineDimExpr(1, ctx), getAffineDimExpr(2, ctx)},
                        ctx);
}

static bool isZeroFill(linalg::FillOp fill, Value output) {
  APFloat seed(0.0f);
  return fill && fill.getOutputs()[0] == output &&
         matchPattern(fill.getInputs()[0], m_ConstantFloat(&seed)) &&
         seed.isZero();
}

// One-shot bufferization can share a large zero tensor across layers.
// A copy is a neutral seed only if its source is a private zero-filled
// allocation with no other writers or escaping views before that copy.
static bool copiesZero(memref::CopyOp copy, Value output) {
  if (!copy || copy.getTarget() != output)
    return false;
  Value src = copy.getSource();
  if (!src.getDefiningOp<memref::AllocOp>() || src == output)
    return false;
  bool filled = false;
  for (Operation *user : src.getUsers()) {
    if (isa<memref::DeallocOp>(user))
      continue;
    if (user->getBlock() != copy->getBlock())
      return false;
    if (!user->isBeforeInBlock(copy))
      continue;
    if (auto read = dyn_cast<memref::CopyOp>(user))
      if (read.getSource() == src && read.getTarget() != src)
        continue;
    if (!isZeroFill(dyn_cast<linalg::FillOp>(user), src))
      return false;
    filled = true;
  }
  return filled;
}

// The fused loop reads Q, K, V and the broadcast mask while writing O.
// Require a fresh output whose first uses are the fill and second matmul.
// Any earlier use (including a view, call or pointer extraction) could make
// an alias available to another tile. Reject unknown ordering as well.
static bool hasPrivateOutput(Value output, linalg::FillOp fill,
                             linalg::BatchMatmulOp matmul) {
  auto alloc = output.getDefiningOp<memref::AllocOp>();
  if (!alloc || alloc->getBlock() != matmul->getBlock())
    return false;
  for (Operation *user : output.getUsers()) {
    if (user == fill || user == matmul)
      continue;
    Operation *ancestor = matmul->getBlock()->findAncestorOpInBlock(*user);
    if (!ancestor || !matmul->isBeforeInBlock(ancestor))
      return false;
  }
  return true;
}

// Only absorb an elementwise FP32 -> FP16 conversion. Additional operations
// (e.g. dropout or a second scale) must stay on the unfused path.
static bool isProbabilityCast(linalg::GenericOp op, Value input,
                              MemRefType outputType) {
  if (!op || op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1 ||
      op.getInputs()[0] != input ||
      op.getOutputs()[0].getType() != outputType || op.getNumLoops() != 3 ||
      op.getNumParallelLoops() != 3 ||
      !llvm::all_of(op.getIndexingMapsArray(),
                    [](AffineMap map) { return map.isIdentity(); }))
    return false;
  Block *body = op.getBody();
  if (!llvm::hasSingleElement(body->without_terminator()))
    return false;
  auto trunc = dyn_cast<arith::TruncFOp>(body->front());
  return trunc && !trunc.getRoundingmode() &&
         trunc.getIn() == body->getArgument(0) &&
         body->getTerminator()->getOperand(0) == trunc.getResult();
}

static bool matchAttentionChain(linalg::BatchMatmulOp bmm1,
                                AttentionChain &chain) {
  Value Q = bmm1.getInputs()[0], K = bmm1.getInputs()[1],
        S0 = bmm1.getOutputs()[0];
  Operation *bmm1Init = bmm1->getPrevNode();
  if (!isZeroFill(dyn_cast_or_null<linalg::FillOp>(bmm1Init), S0) &&
      !copiesZero(dyn_cast_or_null<memref::CopyOp>(bmm1Init), S0))
    return false;

  // A materialized K transpose is equivalent to a transpose indexing map
  // only when K cannot change before the fused read. Skip allocations, but
  // never cross an intervening write, call or deallocation.
  if (!isa<linalg::BatchMatmulTransposeBOp>(bmm1.getOperation())) {
    if (!linalg::BatchMatmulOp::isDefaultIndexingMaps(
            bmm1.getIndexingMapsAttr()))
      return false;
    Operation *prev = bmm1Init->getPrevNode();
    while (isa_and_nonnull<memref::AllocOp>(prev))
      prev = prev->getPrevNode();
    auto transpose = dyn_cast_or_null<linalg::TransposeOp>(prev);
    if (!transpose || transpose.getInit() != K || K == S0 ||
        transpose.getPermutation() != ArrayRef<int64_t>({0, 2, 1}))
      return false;
    chain.keyTranspose = transpose;
    K = transpose.getInput();
  }
  auto qTy = dyn_cast<MemRefType>(Q.getType()),
       kTy = dyn_cast<MemRefType>(K.getType()),
       s0Ty = dyn_cast<MemRefType>(S0.getType());
  if (!qTy || !kTy || !s0Ty || !qTy.hasStaticShape() || !kTy.hasStaticShape() ||
      !s0Ty.hasStaticShape() || qTy.getRank() != 3 || kTy.getRank() != 3 ||
      s0Ty.getRank() != 3 || !qTy.getElementType().isF16() ||
      !kTy.getElementType().isF16() || !s0Ty.getElementType().isF16() ||
      !qTy.getLayout().isIdentity() || !kTy.getLayout().isIdentity() ||
      !s0Ty.getLayout().isIdentity())
    return false;

  int64_t B = qTy.getDimSize(0), M = qTy.getDimSize(1), D = qTy.getDimSize(2);
  int64_t N = kTy.getDimSize(1);
  if (kTy.getDimSize(0) != B || kTy.getDimSize(2) != D ||
      s0Ty.getDimSize(0) != B || s0Ty.getDimSize(1) != M ||
      s0Ty.getDimSize(2) != N || D < 8 || D % 8 != 0)
    return false;

  // Use the vector softmax path only for supported rows and bound scratch.
  if (B <= 0 || M < 8 || N < 16 || N > 4096 || D > 256)
    return false;
  // Keep the read of Q/K/mask on the same side of every unknown write,
  // call and deallocation. Intermediate buffers must be private allocations.
  Operation *cursor = bmm1;
  auto next = [&]() -> Operation * {
    while ((cursor = cursor->getNextNode())) {
      if (isa<memref::AllocOp, memref::DeallocOp>(cursor) ||
          isMemoryEffectFree(cursor))
        continue;
      return cursor;
    }
    return nullptr;
  };
  auto scaleOp = dyn_cast_or_null<linalg::GenericOp>(next());
  if (!scaleOp || scaleOp.getNumDpsInits() != 1 || scaleOp.getNumLoops() != 3 ||
      scaleOp.getNumParallelLoops() != 3 ||
      !scaleOp.getBody()->getArguments().back().use_empty())
    return false;
  for (Operation &op : scaleOp.getBody()->without_terminator())
    if (!isa<arith::MulFOp, arith::AddFOp, arith::DivFOp, arith::SubFOp,
             arith::MinimumFOp, arith::MaximumFOp, arith::ConstantOp,
             arith::ExtFOp, arith::TruncFOp>(op))
      return false;
  auto scaleMaps = scaleOp.getIndexingMapsArray();
  auto identity = AffineMap::getMultiDimIdentityMap(3, bmm1.getContext());
  if (scaleOp.getNumDpsInputs() < 1 || scaleOp.getNumDpsInputs() > 2 ||
      scaleOp.getInputs()[0] != S0 || scaleMaps[0] != identity ||
      scaleMaps.back() != identity)
    return false;
  Value mask;
  if (scaleOp.getNumDpsInputs() == 2) {
    mask = scaleOp.getInputs()[1];
    auto maskTy = dyn_cast<MemRefType>(mask.getType());
    if (!maskTy || !maskTy.hasStaticShape() || maskTy.getRank() != 3 ||
        !maskTy.getElementType().isF16() || maskTy.getDimSize(0) != 1 ||
        maskTy.getDimSize(1) != M || maskTy.getDimSize(2) != N ||
        !isMask3DMap(scaleMaps[1]))
      return false;
  }
  Value S1 = scaleOp.getOutputs()[0];

  // Only consume an explicit last-axis softmax. Recognition of decomposed
  // reductions and their neutral elements belongs to fuse-attention-softmax,
  // before bufferization. A matching shape alone cannot prove the operation.
  auto softmax = dyn_cast_or_null<linalg::SoftmaxOp>(next());
  if (!softmax || softmax.getDimension() != 2 || softmax.getInput() != S1 ||
      softmax.getOutput().getType() != S1.getType())
    return false;
  Value P = softmax.getOutput();
  SmallVector<Value> intermediates{S0, S1, P};
  if (chain.keyTranspose)
    intermediates.push_back(chain.keyTranspose.getInit());
  if (S1.getType() != s0Ty) {
    auto wide = dyn_cast<MemRefType>(S1.getType());
    if (!wide || !wide.getElementType().isF32() ||
        wide.getShape() != s0Ty.getShape() || !wide.getLayout().isIdentity() ||
        wide.getMemorySpace() != s0Ty.getMemorySpace())
      return false;
    chain.narrow = dyn_cast_or_null<linalg::GenericOp>(next());
    if (!isProbabilityCast(chain.narrow, P, s0Ty))
      return false;
    P = chain.narrow.getOutputs()[0];
    intermediates.push_back(P);
  }
  auto bmm2Fill = dyn_cast_or_null<linalg::FillOp>(next());
  if (!bmm2Fill)
    return false;
  auto bmm2 = dyn_cast_or_null<linalg::BatchMatmulOp>(next());
  if (!bmm2 ||
      !linalg::BatchMatmulOp::isDefaultIndexingMaps(
          bmm2.getIndexingMapsAttr()) ||
      bmm2.getInputs()[0] != P)
    return false;
  Value V = bmm2.getInputs()[1], O = bmm2.getOutputs()[0];
  if (V.getType() != kTy || O.getType() != qTy || !isZeroFill(bmm2Fill, O) ||
      O == V || !hasPrivateOutput(O, bmm2Fill, bmm2))
    return false;

  for (Value buf : intermediates) {
    auto alloc = buf.getDefiningOp<memref::AllocOp>();
    if (!alloc || buf == V || buf == mask || buf == O || buf == Q || buf == K)
      return false;
    if (llvm::is_contained(chain.deadAllocs, alloc))
      continue;
    chain.deadAllocs.push_back(alloc);
    for (Operation *user : buf.getUsers()) {
      if (auto free = dyn_cast<memref::DeallocOp>(user))
        chain.deadDeallocs.push_back(free);
      else if (user != bmm1Init && user != bmm1 && user != scaleOp &&
               user != softmax && user != bmm2 && user != chain.narrow &&
               user != chain.keyTranspose)
        return false;
    }
  }
  for (Operation *op = bmm1->getNextNode(); op != bmm2; op = op->getNextNode())
    if (auto free = dyn_cast<memref::DeallocOp>(op))
      if (!llvm::is_contained(chain.deadDeallocs, free))
        return false;

  chain.bmm1 = bmm1;
  chain.bmm1Init = bmm1Init;
  chain.scaleOp = scaleOp;
  chain.softmax = softmax;
  chain.bmm2Fill = bmm2Fill;
  chain.bmm2 = bmm2;
  chain.mask = mask;
  chain.B = B;
  chain.M = M;
  chain.N = N;
  chain.D = D;

  return true;
}

// Packing and both GEMMs share the same 32-column panel layout.
static Value panel(OpBuilder &rewriter, Location loc, Value packed, Value batch,
                   Value tile, int64_t count, int64_t size) {
  Value numPanels = arith::ConstantIndexOp::create(rewriter, loc, count);
  Value stride = arith::ConstantIndexOp::create(rewriter, loc, size);
  Value panelIdx = arith::AddIOp::create(
      rewriter, loc, arith::MulIOp::create(rewriter, loc, batch, numPanels),
      tile);
  Value offset = arith::MulIOp::create(rewriter, loc, panelIdx, stride);
  return memref::SubViewOp::create(
      rewriter, loc, packed, SmallVector<OpFoldResult>{offset},
      SmallVector<OpFoldResult>{rewriter.getIndexAttr(size)},
      SmallVector<OpFoldResult>{rewriter.getIndexAttr(1)});
}

static void zeroPanel(OpBuilder &rewriter, Location loc, Value buffer) {
  auto type = cast<MemRefType>(buffer.getType());
  Value zero = arith::ConstantOp::create(
      rewriter, loc,
      rewriter.getZeroAttr(VectorType::get({32}, type.getElementType())));
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value c32 = arith::ConstantIndexOp::create(rewriter, loc, 32);
  Value end = arith::ConstantIndexOp::create(rewriter, loc, type.getDimSize(0));
  auto loop = scf::ForOp::create(rewriter, loc, c0, end, c32);
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(loop.getBody());
  vector::StoreOp::create(rewriter, loc, zero, buffer,
                          ValueRange{loop.getInductionVar()});
}

// Pre-pack K^T [D, N] into [B, numKP, D/8, 32, 8].
static Value packKeys(OpBuilder &rewriter, Location loc, Value K) {
  auto type = cast<MemRefType>(K.getType());
  int64_t B = type.getDimSize(0), N = type.getDimSize(1),
          D = type.getDimSize(2);
  Type f16 = type.getElementType();
  auto index = [&](int64_t v) -> Value {
    return arith::ConstantIndexOp::create(rewriter, loc, v);
  };
  Value c0 = index(0), c1 = index(1), c8 = index(8), c32 = index(32);
  Value vB = index(B), vN = index(N);
  OpFoldResult idx0 = rewriter.getIndexAttr(0), idx1 = rewriter.getIndexAttr(1);
  SmallVector<ReassociationIndices> reassocBN = {{0, 1}, {2}};
  int64_t numKP = (N + 31) / 32, tiledN32 = N / 32;
  Value vD = index(D);
  auto vec8hTy = VectorType::get({8}, f16);
  Value kFlat = memref::CollapseShapeOp::create(rewriter, loc, K, reassocBN);
  Value packedK = memref::AllocOp::create(
      rewriter, loc, MemRefType::get({B * numKP * D * 32}, f16));
  if (tiledN32 > 0) {
    Value vTiledKP = index(tiledN32);
    auto packKLoop =
        scf::ParallelOp::create(rewriter, loc, ValueRange{c0, c0},
                                ValueRange{vB, vTiledKP}, ValueRange{c1, c1});
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPointToStart(packKLoop.getBody());
    Value b = packKLoop.getInductionVars()[0];
    Value p = packKLoop.getInductionVars()[1];
    Value bOff = arith::MulIOp::create(rewriter, loc, b, vN);
    Value kSlice = memref::SubViewOp::create(
        rewriter, loc, kFlat, SmallVector<OpFoldResult>{bOff, idx0},
        SmallVector<OpFoldResult>{rewriter.getIndexAttr(tiledN32 * 32),
                                  rewriter.getIndexAttr(D)},
        SmallVector<OpFoldResult>{idx1, idx1});
    Value ktView = memref::TransposeOp::create(
        rewriter, loc, kSlice,
        AffineMapAttr::get(AffineMap::getPermutationMap(
            ArrayRef<unsigned>{1, 0}, rewriter.getContext())));
    Value kPanel = panel(rewriter, loc, packedK, b, p, numKP, D * 32);
    Value col = arith::MulIOp::create(rewriter, loc, p, c32);
    PackBF16Op::create(rewriter, loc, kPanel, ktView, col,
                       rewriter.getI64IntegerAttr(D));
  }
  if (N % 32 != 0) {
    Value vColBase = index(tiledN32 * 32);
    Value vRemN = index(N - tiledN32 * 32);
    Value vTailKPIdx = index(numKP - 1);
    auto tailKLoop = scf::ParallelOp::create(rewriter, loc, ValueRange{c0},
                                             ValueRange{vB}, ValueRange{c1});
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPointToStart(tailKLoop.getBody());
    Value b = tailKLoop.getInductionVars()[0];
    Value kPanel = panel(rewriter, loc, packedK, b, vTailKPIdx, numKP, D * 32);
    zeroPanel(rewriter, loc, kPanel);
    auto cLoop = scf::ForOp::create(rewriter, loc, c0, vRemN, c1);
    rewriter.setInsertionPointToStart(cLoop.getBody());
    Value cc = cLoop.getInductionVar();
    Value nIdx = arith::AddIOp::create(rewriter, loc, vColBase, cc);
    Value cOff = arith::MulIOp::create(rewriter, loc, cc, c8);
    auto kbLoop = scf::ForOp::create(rewriter, loc, c0, vD, c8);
    rewriter.setInsertionPointToStart(kbLoop.getBody());
    Value kb = kbLoop.getInductionVar();
    Value dstOff = arith::AddIOp::create(
        rewriter, loc, arith::MulIOp::create(rewriter, loc, kb, c32), cOff);
    Value vec = vector::LoadOp::create(rewriter, loc, vec8hTy, K,
                                       ValueRange{b, nIdx, kb});
    vector::StoreOp::create(rewriter, loc, vec, kPanel, ValueRange{dstOff});
  }
  return packedK;
}

// Pre-pack V [N, D] into [B, numVP, paddedN8/8, 32, 8].
static Value packValues(OpBuilder &rewriter, Location loc, Value V) {
  auto type = cast<MemRefType>(V.getType());
  int64_t B = type.getDimSize(0), N = type.getDimSize(1),
          D = type.getDimSize(2);
  Type f16 = type.getElementType();
  auto index = [&](int64_t v) -> Value {
    return arith::ConstantIndexOp::create(rewriter, loc, v);
  };
  Value c0 = index(0), c1 = index(1), c8 = index(8), c32 = index(32);
  Value vB = index(B), vN = index(N);
  OpFoldResult idx0 = rewriter.getIndexAttr(0), idx1 = rewriter.getIndexAttr(1);
  SmallVector<ReassociationIndices> reassocBN = {{0, 1}, {2}};
  int64_t numVP = (D + 31) / 32, tiledD32 = D / 32;
  int64_t completeN8 = (N / 8) * 8, paddedN8 = ((N + 7) / 8) * 8;
  Value vFlat = memref::CollapseShapeOp::create(rewriter, loc, V, reassocBN);
  Value packedV = memref::AllocOp::create(
      rewriter, loc, MemRefType::get({B * numVP * paddedN8 * 32}, f16));
  if (tiledD32 > 0) {
    Value vTiledVP = index(tiledD32);
    auto packVLoop =
        scf::ParallelOp::create(rewriter, loc, ValueRange{c0, c0},
                                ValueRange{vB, vTiledVP}, ValueRange{c1, c1});
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPointToStart(packVLoop.getBody());
    Value b = packVLoop.getInductionVars()[0];
    Value p = packVLoop.getInductionVars()[1];
    Value vPanel = panel(rewriter, loc, packedV, b, p, numVP, paddedN8 * 32);
    Value col = arith::MulIOp::create(rewriter, loc, p, c32);
    if (completeN8 > 0) {
      Value bOff = arith::MulIOp::create(rewriter, loc, b, vN);
      Value vSlice = memref::SubViewOp::create(
          rewriter, loc, vFlat, SmallVector<OpFoldResult>{bOff, idx0},
          SmallVector<OpFoldResult>{rewriter.getIndexAttr(completeN8),
                                    rewriter.getIndexAttr(tiledD32 * 32)},
          SmallVector<OpFoldResult>{idx1, idx1});
      Value subPanel = memref::SubViewOp::create(
          rewriter, loc, vPanel, SmallVector<OpFoldResult>{idx0},
          SmallVector<OpFoldResult>{rewriter.getIndexAttr(completeN8 * 32)},
          SmallVector<OpFoldResult>{idx1});
      PackBF16Op::create(rewriter, loc, subPanel, vSlice, col,
                         rewriter.getI64IntegerAttr(completeN8));
    }
    if (completeN8 < N) {
      Value tailOff = index(completeN8 * 32);
      Value tailPanel = memref::SubViewOp::create(
          rewriter, loc, vPanel, SmallVector<OpFoldResult>{tailOff},
          SmallVector<OpFoldResult>{rewriter.getIndexAttr(8 * 32)},
          SmallVector<OpFoldResult>{idx1});
      zeroPanel(rewriter, loc, tailPanel);
      Value vCompN = index(completeN8);
      Value remN = index(N - completeN8);
      auto rLoop = scf::ForOp::create(rewriter, loc, c0, remN, c1);
      rewriter.setInsertionPointToStart(rLoop.getBody());
      Value r = rLoop.getInductionVar();
      Value nIdx = arith::AddIOp::create(rewriter, loc, vCompN, r);
      auto ccLoop = scf::ForOp::create(rewriter, loc, c0, c32, c1);
      rewriter.setInsertionPointToStart(ccLoop.getBody());
      Value cc = ccLoop.getInductionVar();
      Value dIdx = arith::AddIOp::create(rewriter, loc, col, cc);
      Value dstOff = arith::AddIOp::create(
          rewriter, loc, arith::MulIOp::create(rewriter, loc, cc, c8), r);
      Value val =
          memref::LoadOp::create(rewriter, loc, V, ValueRange{b, nIdx, dIdx});
      memref::StoreOp::create(rewriter, loc, val, tailPanel,
                              ValueRange{dstOff});
    }
  }
  if (D % 32 != 0) {
    Value vColBase = index(tiledD32 * 32);
    Value vRemD = index(D - tiledD32 * 32);
    Value vTailVPIdx = index(numVP - 1);
    auto tailVLoop = scf::ParallelOp::create(rewriter, loc, ValueRange{c0},
                                             ValueRange{vB}, ValueRange{c1});
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPointToStart(tailVLoop.getBody());
    Value b = tailVLoop.getInductionVars()[0];
    Value vPanel =
        panel(rewriter, loc, packedV, b, vTailVPIdx, numVP, paddedN8 * 32);
    zeroPanel(rewriter, loc, vPanel);
    Value vCompN = index(completeN8);
    auto packTailRow = [&](Value nIdx, Value rOff) {
      OpBuilder::InsertionGuard guard(rewriter);
      auto ccLoop = scf::ForOp::create(rewriter, loc, c0, vRemD, c1);
      rewriter.setInsertionPointToStart(ccLoop.getBody());
      Value cc = ccLoop.getInductionVar();
      Value dIdx = arith::AddIOp::create(rewriter, loc, vColBase, cc);
      Value dstOff = arith::AddIOp::create(
          rewriter, loc, rOff, arith::MulIOp::create(rewriter, loc, cc, c8));
      Value val =
          memref::LoadOp::create(rewriter, loc, V, ValueRange{b, nIdx, dIdx});
      memref::StoreOp::create(rewriter, loc, val, vPanel, ValueRange{dstOff});
    };
    if (completeN8 > 0) {
      auto kbLoop = scf::ForOp::create(rewriter, loc, c0, vCompN, c8);
      rewriter.setInsertionPointToStart(kbLoop.getBody());
      Value kb = kbLoop.getInductionVar();
      Value blkBase = arith::MulIOp::create(rewriter, loc, kb, c32);
      auto rLoop = scf::ForOp::create(rewriter, loc, c0, c8, c1);
      rewriter.setInsertionPointToStart(rLoop.getBody());
      Value r = rLoop.getInductionVar();
      Value nIdx = arith::AddIOp::create(rewriter, loc, kb, r);
      Value rOff = arith::AddIOp::create(rewriter, loc, blkBase, r);
      packTailRow(nIdx, rOff);
    }
    if (completeN8 < N) {
      rewriter.setInsertionPoint(tailVLoop.getBody()->getTerminator());
      Value remN = index(N - completeN8);
      Value blkBase = index(completeN8 * 32);
      auto rLoop = scf::ForOp::create(rewriter, loc, c0, remN, c1);
      rewriter.setInsertionPointToStart(rLoop.getBody());
      Value r = rLoop.getInductionVar();
      Value nIdx = arith::AddIOp::create(rewriter, loc, vCompN, r);
      Value rOff = arith::AddIOp::create(rewriter, loc, blkBase, r);
      packTailRow(nIdx, rOff);
    }
  }
  return packedV;
}

} // namespace

void rewriteTiledAttention(ModuleOp module, bool verifyFP16) {
  SmallVector<AttentionChain, 0> chains;
  module.walk([&](linalg::BatchMatmulOp op) {
    AttentionChain chain;
    if (matchAttentionChain(op, chain))
      chains.push_back(std::move(chain));
  });
  IRRewriter rewriter(module.getContext());

  for (AttentionChain &c : chains) {
    Location loc = c.bmm2.getLoc();
    rewriter.setInsertionPoint(c.bmm2);
    if (verifyFP16)
      insertFP16IMECheck(rewriter, loc, module, /*a100=*/true,
                         c.bmm2->getParentOfType<func::FuncOp>());

    Value Q = c.bmm1.getInputs()[0], K = c.bmm1.getInputs()[1];
    if (c.keyTranspose)
      K = c.keyTranspose.getInput();
    Value V = c.bmm2.getInputs()[1], O = c.bmm2.getOutputs()[0];
    Type f16 = rewriter.getF16Type();
    auto index = [&](int64_t v) -> Value {
      return arith::ConstantIndexOp::create(rewriter, loc, v);
    };
    Value c0 = index(0), c1 = index(1), c8 = index(8), c32 = index(32);
    Value zeroF16 = arith::ConstantOp::create(rewriter, loc, f16,
                                              rewriter.getFloatAttr(f16, 0.0));
    auto vec8hTy = VectorType::get({8}, f16);
    auto vec32hTy = VectorType::get({32}, f16);
    Value zeroVec8h =
        vector::BroadcastOp::create(rewriter, loc, vec8hTy, zeroF16);
    Value zeroVec32h =
        vector::BroadcastOp::create(rewriter, loc, vec32hTy, zeroF16);
    int64_t B = c.B, M = c.M, N = c.N, D = c.D;
    int64_t paddedM8 = ((M + 7) / 8) * 8, numQ = paddedM8 / 8;
    int64_t paddedN8 = ((N + 7) / 8) * 8;
    int64_t paddedN32 = ((N + 31) / 32) * 32;
    int64_t paddedD32 = ((D + 31) / 32) * 32;
    Value vB = index(B), vM = index(M), vN = index(N), vD = index(D);
    Value vNumQ = index(numQ), vPaddedN8 = index(paddedN8);
    OpFoldResult idx0 = rewriter.getIndexAttr(0);
    OpFoldResult idx1 = rewriter.getIndexAttr(1);

    Value packedK = packKeys(rewriter, loc, K);
    Value packedV = packValues(rewriter, loc, V);

    // Parallel attention tiles: Q_tile @ K^T -> Softmax(f32) -> P @ V
    auto faLoop =
        scf::ParallelOp::create(rewriter, loc, ValueRange{c0, c0},
                                ValueRange{vB, vNumQ}, ValueRange{c1, c1});
    {
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(faLoop.getBody());
      Value b = faLoop.getInductionVars()[0];
      Value qTile = faLoop.getInductionVars()[1];
      Value qBase = arith::MulIOp::create(rewriter, loc, qTile, c8);

      auto scope = memref::AllocaScopeOp::create(rewriter, loc, TypeRange{});
      Block *sb = rewriter.createBlock(&scope.getBodyRegion());
      rewriter.setInsertionPointToStart(sb);

      Value packedQ = memref::AllocaOp::create(rewriter, loc,
                                               MemRefType::get({8 * D}, f16));
      Value sTile = memref::AllocaOp::create(
          rewriter, loc, MemRefType::get({8, paddedN32}, f16));
      Value packedP = memref::AllocaOp::create(
          rewriter, loc, MemRefType::get({8 * paddedN8}, f16));
      Value oTile = memref::AllocaOp::create(
          rewriter, loc, MemRefType::get({8, paddedD32}, f16));

      Value remQ = arith::SubIOp::create(rewriter, loc, vM, qBase);
      Value hasFull8 = arith::CmpIOp::create(
          rewriter, loc, arith::CmpIPredicate::sge, remQ, c8);
      Value validRows =
          arith::SelectOp::create(rewriter, loc, hasFull8, c8, remQ);

      // Pack Q[b, qBase..qBase+8, 0..D] into packedQ.
      auto qPackR = scf::ForOp::create(rewriter, loc, c0, c8, c1);
      {
        OpBuilder::InsertionGuard gq(rewriter);
        rewriter.setInsertionPointToStart(qPackR.getBody());
        Value r = qPackR.getInductionVar();
        Value qIdx = arith::AddIOp::create(rewriter, loc, qBase, r);
        Value rOff = arith::MulIOp::create(rewriter, loc, r, c8);
        auto packRow = [&](bool pad) {
          OpBuilder::InsertionGuard guard(rewriter);
          auto loop = scf::ForOp::create(rewriter, loc, c0, vD, c8);
          rewriter.setInsertionPointToStart(loop.getBody());
          Value kb = loop.getInductionVar();
          Value dstOff = arith::AddIOp::create(
              rewriter, loc, arith::MulIOp::create(rewriter, loc, kb, c8),
              rOff);
          Value vec = zeroVec8h;
          if (!pad)
            vec = vector::LoadOp::create(rewriter, loc, vec8hTy, Q,
                                         ValueRange{b, qIdx, kb});
          vector::StoreOp::create(rewriter, loc, vec, packedQ,
                                  ValueRange{dstOff});
        };
        if (M % 8 == 0) {
          packRow(/*pad=*/false);
        } else {
          Value inBound = arith::CmpIOp::create(
              rewriter, loc, arith::CmpIPredicate::ult, r, validRows);
          auto ifOp = scf::IfOp::create(rewriter, loc, inBound, true);
          rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
          packRow(/*pad=*/false);
          rewriter.setInsertionPointToStart(&ifOp.getElseRegion().front());
          packRow(/*pad=*/true);
        }
      }

      // Both products accumulate into a zeroed 8-row tile, one packed
      // 32-column panel at a time.
      auto emitProduct = [&](Value lhs, Value rhs, Value dst, int64_t k) {
        OpBuilder::InsertionGuard guard(rewriter);
        int64_t n = cast<MemRefType>(dst.getType()).getDimSize(1);
        Value width = index(n), panels = index(n / 32);
        auto rows = scf::ForOp::create(rewriter, loc, c0, c8, c1);
        rewriter.setInsertionPointToStart(rows.getBody());
        auto cols = scf::ForOp::create(rewriter, loc, c0, width, c32);
        rewriter.setInsertionPointToStart(cols.getBody());
        vector::StoreOp::create(
            rewriter, loc, zeroVec32h, dst,
            ValueRange{rows.getInductionVar(), cols.getInductionVar()});
        rewriter.setInsertionPointAfter(rows);
        auto loop = scf::ForOp::create(rewriter, loc, c0, panels, c1);
        rewriter.setInsertionPointToStart(loop.getBody());
        Value p = loop.getInductionVar();
        Value packed = panel(rewriter, loc, rhs, b, p, n / 32, k * 32);
        Value col = arith::MulIOp::create(rewriter, loc, p, c32);
        GemmF16Op::create(rewriter, loc, dst, lhs, packed, c0, col,
                          rewriter.getI64IntegerAttr(k),
                          rewriter.getI64IntegerAttr(n));
      };
      emitProduct(packedQ, packedK, sTile, D);

      // Preserve the original softmax precision, including FP32 arithmetic
      // in the scale op. Reuse one row per tile instead of a full score tensor.
      Value wideRow;
      if (c.narrow)
        wideRow = memref::AllocaOp::create(
            rewriter, loc, MemRefType::get({1, N}, rewriter.getF32Type()));

      // Apply the original scale and mask before normalizing each valid row.
      {
        auto rLoop = scf::ForOp::create(rewriter, loc, c0, validRows, c1);
        OpBuilder::InsertionGuard gr(rewriter);
        rewriter.setInsertionPointToStart(rLoop.getBody());
        Value r = rLoop.getInductionVar();
        Value qIdx = arith::AddIOp::create(rewriter, loc, qBase, r);

        auto scaleLoop = scf::ForOp::create(rewriter, loc, c0, vN, c1);
        {
          OpBuilder::InsertionGuard gm(rewriter);
          rewriter.setInsertionPointToStart(scaleLoop.getBody());
          Value j = scaleLoop.getInductionVar();
          Value sVal =
              memref::LoadOp::create(rewriter, loc, sTile, ValueRange{r, j});
          IRMapping mapper;
          Block *scaleBlock = c.scaleOp.getBody();
          mapper.map(scaleBlock->getArgument(0), sVal);
          if (c.mask) {
            Value mVal = memref::LoadOp::create(rewriter, loc, c.mask,
                                                ValueRange{c0, qIdx, j});
            mapper.map(scaleBlock->getArgument(1), mVal);
          }
          for (Operation &bodyOp : scaleBlock->without_terminator())
            rewriter.clone(bodyOp, mapper);
          auto yieldOp = cast<linalg::YieldOp>(scaleBlock->getTerminator());
          Value scaled = mapper.lookupOrDefault(yieldOp.getOperand(0));
          memref::StoreOp::create(rewriter, loc, scaled,
                                  wideRow ? wideRow : sTile,
                                  ValueRange{wideRow ? c0 : r, j});
        }
        // Exclude panel padding. A single row lets lower-vector-softmax-erf
        // reuse its FP32 kernel without introducing nested parallelism.
        Value row = wideRow;
        if (!row)
          row = memref::SubViewOp::create(
              rewriter, loc, sTile, SmallVector<OpFoldResult>{r, idx0},
              SmallVector<OpFoldResult>{idx1, rewriter.getIndexAttr(N)},
              SmallVector<OpFoldResult>{idx1, idx1});
        linalg::SoftmaxOp::create(rewriter, loc, TypeRange{}, row, row, 1);
        if (wideRow) {
          auto loop = scf::ForOp::create(rewriter, loc, c0, vN, c1);
          OpBuilder::InsertionGuard guard(rewriter);
          rewriter.setInsertionPointToStart(loop.getBody());
          Value j = loop.getInductionVar();
          Value prob =
              memref::LoadOp::create(rewriter, loc, row, ValueRange{c0, j});
          Value half = arith::TruncFOp::create(rewriter, loc, f16, prob);
          memref::StoreOp::create(rewriter, loc, half, sTile, ValueRange{r, j});
        }
        if (N < paddedN8) {
          auto zeroColTail =
              scf::ForOp::create(rewriter, loc, vN, vPaddedN8, c1);
          OpBuilder::InsertionGuard gn(rewriter);
          rewriter.setInsertionPointToStart(zeroColTail.getBody());
          memref::StoreOp::create(rewriter, loc, zeroF16, sTile,
                                  ValueRange{r, zeroColTail.getInductionVar()});
        }
      }
      if (M % 8 != 0) {
        auto zeroRowTail = scf::ForOp::create(rewriter, loc, validRows, c8, c1);
        OpBuilder::InsertionGuard gz(rewriter);
        rewriter.setInsertionPointToStart(zeroRowTail.getBody());
        Value r = zeroRowTail.getInductionVar();
        auto zeroCol = scf::ForOp::create(rewriter, loc, c0, vPaddedN8, c8);
        rewriter.setInsertionPointToStart(zeroCol.getBody());
        vector::StoreOp::create(rewriter, loc, zeroVec8h, sTile,
                                ValueRange{r, zeroCol.getInductionVar()});
      }

      // Pack the probabilities for P @ V.
      {
        auto nbLoop = scf::ForOp::create(rewriter, loc, c0, vPaddedN8, c8);
        OpBuilder::InsertionGuard gp(rewriter);
        rewriter.setInsertionPointToStart(nbLoop.getBody());
        Value nb = nbLoop.getInductionVar();
        Value nbOff = arith::MulIOp::create(rewriter, loc, nb, c8);
        auto rLoop = scf::ForOp::create(rewriter, loc, c0, c8, c1);
        rewriter.setInsertionPointToStart(rLoop.getBody());
        Value r = rLoop.getInductionVar();
        Value dstOff = arith::AddIOp::create(
            rewriter, loc, nbOff, arith::MulIOp::create(rewriter, loc, r, c8));
        Value vec = vector::LoadOp::create(rewriter, loc, vec8hTy, sTile,
                                           ValueRange{r, nb});
        vector::StoreOp::create(rewriter, loc, vec, packedP,
                                ValueRange{dstOff});
      }
      emitProduct(packedP, packedV, oTile, paddedN8);

      // Store oTile[0..validRows, 0..D] -> O[b, qBase + r, d].
      {
        auto rLoop = scf::ForOp::create(rewriter, loc, c0, validRows, c1);
        OpBuilder::InsertionGuard go(rewriter);
        rewriter.setInsertionPointToStart(rLoop.getBody());
        Value r = rLoop.getInductionVar();
        Value qIdx = arith::AddIOp::create(rewriter, loc, qBase, r);
        auto dLoop = scf::ForOp::create(rewriter, loc, c0, vD, c8);
        rewriter.setInsertionPointToStart(dLoop.getBody());
        Value d = dLoop.getInductionVar();
        Value vec = vector::LoadOp::create(rewriter, loc, vec8hTy, oTile,
                                           ValueRange{r, d});
        vector::StoreOp::create(rewriter, loc, vec, O, ValueRange{b, qIdx, d});
      }

      rewriter.setInsertionPointToEnd(sb);
      memref::AllocaScopeReturnOp::create(rewriter, loc, ValueRange{});
    }

    memref::DeallocOp::create(rewriter, loc, packedV);
    memref::DeallocOp::create(rewriter, loc, packedK);

    // Erase the materialized Attention intermediate ops & heap allocations.
    for (Operation *op : SmallVector<Operation *>{
             c.bmm2, c.bmm2Fill, c.softmax, c.scaleOp, c.bmm1, c.bmm1Init})
      rewriter.eraseOp(op);
    if (c.narrow)
      rewriter.eraseOp(c.narrow);
    if (c.keyTranspose)
      rewriter.eraseOp(c.keyTranspose);
    for (auto dealloc : c.deadDeallocs)
      rewriter.eraseOp(dealloc);
    for (auto alloc : c.deadAllocs)
      rewriter.eraseOp(alloc);
  }
}

} // namespace mlir::ime_lowering

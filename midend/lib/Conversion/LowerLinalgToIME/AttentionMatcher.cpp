//===- AttentionMatcher.cpp - K3 FP16 IME attention lowering
//----------------------===//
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
#include "Attention.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace mlir::ime_lowering {
static bool isDefaultBmmMaps(linalg::BatchMatmulOp op) {
  auto maps = op.getIndexingMapsArray();
  if (maps.size() != 3)
    return false;
  MLIRContext *ctx = op.getContext();
  AffineExpr b = getAffineDimExpr(0, ctx), m = getAffineDimExpr(1, ctx);
  AffineExpr n = getAffineDimExpr(2, ctx), k = getAffineDimExpr(3, ctx);
  return maps[0] == AffineMap::get(4, 0, {b, m, k}, ctx) &&
         maps[1] == AffineMap::get(4, 0, {b, k, n}, ctx) &&
         maps[2] == AffineMap::get(4, 0, {b, m, n}, ctx);
}

static bool isIdentity3DMap(AffineMap map) {
  if (map.getNumDims() != 3 || map.getNumResults() != 3)
    return false;
  return map == AffineMap::getMultiDimIdentityMap(3, map.getContext());
}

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

// Only consume an explicit last-axis softmax. Recognition of decomposed
// reductions and their neutral elements belongs to fuse-attention-softmax,
// before bufferization. A matching shape alone cannot prove the operation.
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

bool matchFlashAttentionChain(linalg::BatchMatmulOp bmm1,
                              FlashAttentionChain &chain) {
  if (!isTransposeBBatchMatmul(bmm1))
    return false;
  Value Q = bmm1.getInputs()[0], K = bmm1.getInputs()[1],
        S0 = bmm1.getOutputs()[0];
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
      s0Ty.getDimSize(2) != N || D < 8 || D % 8 != 0 || M < 1 || N < 1)
    return false;

  // Limit per-thread scratch space and avoid tiles with empty dimensions.
  if (B <= 0 || M < 8 || N > 4096 || D > 256)
    return false;
  Operation *bmm1Init = bmm1->getPrevNode();
  if (!isZeroFill(dyn_cast_or_null<linalg::FillOp>(bmm1Init), S0) &&
      !copiesZero(dyn_cast_or_null<memref::CopyOp>(bmm1Init), S0))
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
  if (scaleOp.getNumDpsInputs() < 1 || scaleOp.getNumDpsInputs() > 2 ||
      scaleOp.getInputs()[0] != S0 || !isIdentity3DMap(scaleMaps[0]) ||
      !isIdentity3DMap(scaleMaps.back()))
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

  auto softmax = dyn_cast_or_null<linalg::SoftmaxOp>(next());
  if (!softmax || softmax.getDimension() != 2 || softmax.getInput() != S1 ||
      S1.getType() != s0Ty || softmax.getOutput().getType() != s0Ty)
    return false;
  Value P = softmax.getOutput();
  auto bmm2Fill = dyn_cast_or_null<linalg::FillOp>(next());
  if (!bmm2Fill)
    return false;
  auto bmm2 = dyn_cast_or_null<linalg::BatchMatmulOp>(next());
  if (!bmm2 || !isDefaultBmmMaps(bmm2) || bmm2.getInputs()[0] != P)
    return false;
  Value V = bmm2.getInputs()[1], O = bmm2.getOutputs()[0];
  if (V.getType() != kTy || O.getType() != qTy || !isZeroFill(bmm2Fill, O) ||
      O == V || !hasPrivateOutput(O, bmm2Fill, bmm2))
    return false;

  for (Value buf : {S0, S1, P}) {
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
               user != softmax && user != bmm2)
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
  chain.Q = Q;
  chain.K = K;
  chain.V = V;
  chain.mask = mask;
  chain.O = O;
  chain.B = B;
  chain.M = M;
  chain.N = N;
  chain.D = D;

  return true;
}

} // namespace mlir::ime_lowering

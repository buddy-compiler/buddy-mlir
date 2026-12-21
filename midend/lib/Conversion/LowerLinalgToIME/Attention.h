//===- Attention.h - K3 FP16 IME attention lowering ----------------------===//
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
#ifndef BUDDY_LOWERLINALGTOIME_ATTENTION_H
#define BUDDY_LOWERLINALGTOIME_ATTENTION_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::ime_lowering {

struct FlashAttentionChain {
  linalg::BatchMatmulOp bmm1, bmm2;
  Operation *bmm1Init;
  linalg::FillOp bmm2Fill;
  linalg::GenericOp scaleOp;
  linalg::SoftmaxOp softmax;
  Value Q, K, V, mask, O;
  int64_t B, M, N, D;
  SmallVector<memref::AllocOp> deadAllocs;
  SmallVector<memref::DeallocOp> deadDeallocs;
};

bool matchFlashAttentionChain(linalg::BatchMatmulOp bmm1,
                              FlashAttentionChain &chain);
void rewriteFlashAttentionBlocks(ModuleOp module, bool verifyFP16);

// Shared by the standalone GEMM, patch embedding and attention paths.
void insertFP16IMECheck(RewriterBase &rewriter, Location loc, ModuleOp module,
                        bool a100, func::FuncOp caller);
inline bool isTransposeBBatchMatmul(linalg::BatchMatmulOp op) {
  auto maps = op.getIndexingMapsArray();
  if (maps.size() != 3)
    return false;
  auto ctx = op.getContext();
  auto b = getAffineDimExpr(0, ctx);
  auto m = getAffineDimExpr(1, ctx);
  auto n = getAffineDimExpr(2, ctx);
  auto k = getAffineDimExpr(3, ctx);
  return maps == SmallVector<AffineMap>{AffineMap::get(4, 0, {b, m, k}, ctx),
                                        AffineMap::get(4, 0, {b, n, k}, ctx),
                                        AffineMap::get(4, 0, {b, m, n}, ctx)};
}

inline Value createZeroCopyTransposedView(OpBuilder &builder, Location loc,
                                          Value src) {
  AffineExpr d0 = builder.getAffineDimExpr(0);
  AffineExpr d1 = builder.getAffineDimExpr(1);
  AffineMap perm = AffineMap::get(2, 0, {d1, d0}, builder.getContext());
  return memref::TransposeOp::create(builder, loc, src,
                                     AffineMapAttr::get(perm));
}

} // namespace mlir::ime_lowering
#endif

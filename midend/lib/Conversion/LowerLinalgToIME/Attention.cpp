//===- Attention.cpp - K3 FP16 IME attention lowering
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
#include "Dialect/IME/IMEOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"

namespace mlir::ime_lowering {
using namespace ::buddy::ime;
static void emitZeroFill1DF16(OpBuilder &builder, Location loc, Value buf,
                              int64_t elements) {
  Value c0 = arith::ConstantIndexOp::create(builder, loc, 0);
  Value c1 = arith::ConstantIndexOp::create(builder, loc, 1);
  Value zeroF16 = arith::ConstantOp::create(
      builder, loc, builder.getF16Type(),
      builder.getFloatAttr(builder.getF16Type(), 0.0));
  int64_t vecEnd = (elements / 32) * 32;
  if (vecEnd > 0) {
    Value vEnd = arith::ConstantIndexOp::create(builder, loc, vecEnd);
    Value c32 = arith::ConstantIndexOp::create(builder, loc, 32);
    auto vecTy = VectorType::get({32}, builder.getF16Type());
    Value vZero = vector::BroadcastOp::create(builder, loc, vecTy, zeroF16);
    auto loop = scf::ForOp::create(builder, loc, c0, vEnd, c32);
    OpBuilder::InsertionGuard g(builder);
    builder.setInsertionPointToStart(loop.getBody());
    vector::StoreOp::create(builder, loc, vZero, buf,
                            ValueRange{loop.getInductionVar()});
  }
  if (vecEnd < elements) {
    Value vEnd = arith::ConstantIndexOp::create(builder, loc, vecEnd);
    Value total = arith::ConstantIndexOp::create(builder, loc, elements);
    auto tail = scf::ForOp::create(builder, loc, vEnd, total, c1);
    OpBuilder::InsertionGuard g(builder);
    builder.setInsertionPointToStart(tail.getBody());
    memref::StoreOp::create(builder, loc, zeroF16, buf,
                            ValueRange{tail.getInductionVar()});
  }
}

void rewriteTiledAttention(ModuleOp module, bool verifyFP16) {
  std::vector<AttentionChain> chains;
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
    int64_t paddedN32 = ((N + 31) / 32) * 32, numKP = paddedN32 / 32;
    int64_t paddedD32 = ((D + 31) / 32) * 32, numVP = paddedD32 / 32;
    int64_t tiledN32 = N / 32;
    int64_t completeN8 = (N / 8) * 8;
    int64_t tiledD32 = D / 32;

    Value vB = index(B), vM = index(M), vN = index(N), vD = index(D);
    Value vNumQ = index(numQ), vNumKP = index(numKP), vNumVP = index(numVP);
    Value vPaddedN8 = index(paddedN8);
    Value kPanelStride = index(D * 32);
    Value vPanelStride = index(paddedN8 * 32);

    SmallVector<ReassociationIndices> reassocBN = {{0, 1}, {2}};
    Value kFlat =
        memref::CollapseShapeOp::create(rewriter, loc, c.K, reassocBN);
    Value vFlat =
        memref::CollapseShapeOp::create(rewriter, loc, c.V, reassocBN);

    Value packedK = memref::AllocOp::create(
        rewriter, loc, MemRefType::get({B * numKP * D * 32}, f16));
    Value packedV = memref::AllocOp::create(
        rewriter, loc, MemRefType::get({B * numVP * paddedN8 * 32}, f16));

    OpFoldResult idx0 = rewriter.getIndexAttr(0);
    OpFoldResult idx1 = rewriter.getIndexAttr(1);

    // Packing and both GEMMs must use exactly the same panel layout.
    auto panel = [&](Value packed, Value batch, Value tile, Value count,
                     Value stride, int64_t size) -> Value {
      Value panelIdx = arith::AddIOp::create(
          rewriter, loc, arith::MulIOp::create(rewriter, loc, batch, count),
          tile);
      Value offset = arith::MulIOp::create(rewriter, loc, panelIdx, stride);
      return memref::SubViewOp::create(
          rewriter, loc, packed, SmallVector<OpFoldResult>{offset},
          SmallVector<OpFoldResult>{rewriter.getIndexAttr(size)},
          SmallVector<OpFoldResult>{idx1});
    };

    // Pre-pack K^T [D, N] into [B, numKP, D/8, 32, 8].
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
      Value ktView = createZeroCopyTransposedView(rewriter, loc, kSlice);
      Value kPanel = panel(packedK, b, p, vNumKP, kPanelStride, D * 32);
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
      Value kPanel =
          panel(packedK, b, vTailKPIdx, vNumKP, kPanelStride, D * 32);
      emitZeroFill1DF16(rewriter, loc, kPanel, D * 32);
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
      Value vec = vector::LoadOp::create(rewriter, loc, vec8hTy, c.K,
                                         ValueRange{b, nIdx, kb});
      vector::StoreOp::create(rewriter, loc, vec, kPanel, ValueRange{dstOff});
    }

    // Pre-pack V [N, D] into [B, numVP, paddedN8/8, 32, 8].
    if (tiledD32 > 0) {
      Value vTiledVP = index(tiledD32);
      auto packVLoop =
          scf::ParallelOp::create(rewriter, loc, ValueRange{c0, c0},
                                  ValueRange{vB, vTiledVP}, ValueRange{c1, c1});
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(packVLoop.getBody());
      Value b = packVLoop.getInductionVars()[0];
      Value p = packVLoop.getInductionVars()[1];
      Value vPanel = panel(packedV, b, p, vNumVP, vPanelStride, paddedN8 * 32);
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
        emitZeroFill1DF16(rewriter, loc, tailPanel, 8 * 32);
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
        Value val = memref::LoadOp::create(rewriter, loc, c.V,
                                           ValueRange{b, nIdx, dIdx});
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
          panel(packedV, b, vTailVPIdx, vNumVP, vPanelStride, paddedN8 * 32);
      emitZeroFill1DF16(rewriter, loc, vPanel, paddedN8 * 32);
      Value vCompN = index(completeN8);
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
        auto ccLoop = scf::ForOp::create(rewriter, loc, c0, vRemD, c1);
        rewriter.setInsertionPointToStart(ccLoop.getBody());
        Value cc = ccLoop.getInductionVar();
        Value dIdx = arith::AddIOp::create(rewriter, loc, vColBase, cc);
        Value dstOff = arith::AddIOp::create(
            rewriter, loc, rOff, arith::MulIOp::create(rewriter, loc, cc, c8));
        Value val = memref::LoadOp::create(rewriter, loc, c.V,
                                           ValueRange{b, nIdx, dIdx});
        memref::StoreOp::create(rewriter, loc, val, vPanel, ValueRange{dstOff});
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
        auto ccLoop = scf::ForOp::create(rewriter, loc, c0, vRemD, c1);
        rewriter.setInsertionPointToStart(ccLoop.getBody());
        Value cc = ccLoop.getInductionVar();
        Value dIdx = arith::AddIOp::create(rewriter, loc, vColBase, cc);
        Value dstOff = arith::AddIOp::create(
            rewriter, loc, rOff, arith::MulIOp::create(rewriter, loc, cc, c8));
        Value val = memref::LoadOp::create(rewriter, loc, c.V,
                                           ValueRange{b, nIdx, dIdx});
        memref::StoreOp::create(rewriter, loc, val, vPanel, ValueRange{dstOff});
      }
    }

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
        if (M % 8 == 0) {
          auto qPackK = scf::ForOp::create(rewriter, loc, c0, vD, c8);
          rewriter.setInsertionPointToStart(qPackK.getBody());
          Value kb = qPackK.getInductionVar();
          Value dstOff = arith::AddIOp::create(
              rewriter, loc, arith::MulIOp::create(rewriter, loc, kb, c8),
              rOff);
          Value vec = vector::LoadOp::create(rewriter, loc, vec8hTy, c.Q,
                                             ValueRange{b, qIdx, kb});
          vector::StoreOp::create(rewriter, loc, vec, packedQ,
                                  ValueRange{dstOff});
        } else {
          Value inBound = arith::CmpIOp::create(
              rewriter, loc, arith::CmpIPredicate::ult, r, validRows);
          auto ifOp = scf::IfOp::create(rewriter, loc, inBound, true);
          rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
          auto qPackK = scf::ForOp::create(rewriter, loc, c0, vD, c8);
          rewriter.setInsertionPointToStart(qPackK.getBody());
          Value kb = qPackK.getInductionVar();
          Value dstOff = arith::AddIOp::create(
              rewriter, loc, arith::MulIOp::create(rewriter, loc, kb, c8),
              rOff);
          Value vec = vector::LoadOp::create(rewriter, loc, vec8hTy, c.Q,
                                             ValueRange{b, qIdx, kb});
          vector::StoreOp::create(rewriter, loc, vec, packedQ,
                                  ValueRange{dstOff});

          rewriter.setInsertionPointToStart(&ifOp.getElseRegion().front());
          auto qZeroK = scf::ForOp::create(rewriter, loc, c0, vD, c8);
          rewriter.setInsertionPointToStart(qZeroK.getBody());
          Value kbZ = qZeroK.getInductionVar();
          Value dstOffZ = arith::AddIOp::create(
              rewriter, loc, arith::MulIOp::create(rewriter, loc, kbZ, c8),
              rOff);
          vector::StoreOp::create(rewriter, loc, zeroVec8h, packedQ,
                                  ValueRange{dstOffZ});
        }
      }

      // Both products accumulate into a zeroed 8-row tile, one packed
      // 32-column panel at a time.
      auto emitProduct = [&](Value lhs, Value rhs, Value dst, int64_t k) {
        OpBuilder::InsertionGuard guard(rewriter);
        int64_t n = cast<MemRefType>(dst.getType()).getDimSize(1);
        Value width = index(n), panels = index(n / 32), stride = index(k * 32);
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
        Value packed = panel(rhs, b, p, panels, stride, k * 32);
        Value col = arith::MulIOp::create(rewriter, loc, p, c32);
        GemmF16Op::create(rewriter, loc, dst, lhs, packed, c0, col,
                          rewriter.getI64IntegerAttr(k),
                          rewriter.getI64IntegerAttr(n));
      };
      emitProduct(packedQ, packedK, sTile, D);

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
          Value scaledF16 = mapper.lookupOrDefault(yieldOp.getOperand(0));
          memref::StoreOp::create(rewriter, loc, scaledF16, sTile,
                                  ValueRange{r, j});
        }
        // Exclude panel padding. A single row lets lower-vector-softmax-erf
        // reuse its FP32 kernel without introducing nested parallelism.
        Value row = memref::SubViewOp::create(
            rewriter, loc, sTile, SmallVector<OpFoldResult>{r, idx0},
            SmallVector<OpFoldResult>{idx1, rewriter.getIndexAttr(N)},
            SmallVector<OpFoldResult>{idx1, idx1});
        linalg::SoftmaxOp::create(rewriter, loc, TypeRange{}, row, row, 1);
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
        vector::StoreOp::create(rewriter, loc, vec, c.O,
                                ValueRange{b, qIdx, d});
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
    for (auto dealloc : c.deadDeallocs)
      rewriter.eraseOp(dealloc);
    for (auto alloc : c.deadAllocs)
      rewriter.eraseOp(alloc);
  }
}

} // namespace mlir::ime_lowering

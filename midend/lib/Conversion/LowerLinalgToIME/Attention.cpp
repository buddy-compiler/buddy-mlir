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
#include "mlir/Dialect/Math/IR/Math.h"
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

void rewriteFlashAttentionBlocks(ModuleOp module, bool verifyFP16) {
  std::vector<FlashAttentionChain> chains;
  module.walk([&](linalg::BatchMatmulOp op) {
    FlashAttentionChain chain;
    if (matchFlashAttentionChain(op, chain))
      chains.push_back(std::move(chain));
  });
  IRRewriter rewriter(module.getContext());

  for (FlashAttentionChain &c : chains) {
    Location loc = c.bmm2.getLoc();
    rewriter.setInsertionPoint(c.bmm2);
    if (verifyFP16)
      insertFP16IMECheck(rewriter, loc, module, /*a100=*/true,
                         c.bmm2->getParentOfType<func::FuncOp>());

    Type f16 = rewriter.getF16Type();
    Type f32 = rewriter.getF32Type();
    auto index = [&](int64_t v) -> Value {
      return arith::ConstantIndexOp::create(rewriter, loc, v);
    };
    Value c0 = index(0), c1 = index(1), c8 = index(8), c32 = index(32);
    Value zeroF16 = arith::ConstantOp::create(rewriter, loc, f16,
                                              rewriter.getFloatAttr(f16, 0.0));
    Value zeroF32 = arith::ConstantOp::create(rewriter, loc, f32,
                                              rewriter.getFloatAttr(f32, 0.0));
    Value oneF32 = arith::ConstantOp::create(rewriter, loc, f32,
                                             rewriter.getFloatAttr(f32, 1.0));
    Value negInfF32 = arith::ConstantOp::create(
        rewriter, loc, f32, rewriter.getFloatAttr(f32, -1.0e30));
    auto vec8hTy = VectorType::get({8}, f16);
    auto vec32hTy = VectorType::get({32}, f16);
    auto vec32fTy = VectorType::get({32}, f32);
    Value zeroVec8h =
        vector::BroadcastOp::create(rewriter, loc, vec8hTy, zeroF16);
    Value zeroVec32h =
        vector::BroadcastOp::create(rewriter, loc, vec32hTy, zeroF16);
    Value zeroVec32f =
        vector::BroadcastOp::create(rewriter, loc, vec32fTy, zeroF32);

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
    Value vPaddedN8 = index(paddedN8), vPaddedN32 = index(paddedN32),
          vPaddedD32 = index(paddedD32);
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

    // 2D Parallel Flash-Attention Loop: Q_tile @ K^T -> Softmax(f32) -> P @ V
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
      Value sF32Row = memref::AllocaOp::create(
          rewriter, loc, MemRefType::get({paddedN32}, f32));
      Value packedP = memref::AllocaOp::create(
          rewriter, loc, MemRefType::get({8 * paddedN8}, f16));
      Value oTile = memref::AllocaOp::create(
          rewriter, loc, MemRefType::get({8, paddedD32}, f16));

      Value remQ = arith::SubIOp::create(rewriter, loc, vM, qBase);
      Value hasFull8 = arith::CmpIOp::create(
          rewriter, loc, arith::CmpIPredicate::sge, remQ, c8);
      Value validRows =
          arith::SelectOp::create(rewriter, loc, hasFull8, c8, remQ);

      // 1. Pack Q[b, qBase..qBase+8, 0..D] into packedQ.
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

      // 2. Zero sTile [8, paddedN32] and compute S = Q_tile @ K_b^T.
      {
        auto zrLoop = scf::ForOp::create(rewriter, loc, c0, c8, c1);
        OpBuilder::InsertionGuard gz(rewriter);
        rewriter.setInsertionPointToStart(zrLoop.getBody());
        Value r = zrLoop.getInductionVar();
        auto zcLoop = scf::ForOp::create(rewriter, loc, c0, vPaddedN32, c32);
        rewriter.setInsertionPointToStart(zcLoop.getBody());
        vector::StoreOp::create(rewriter, loc, zeroVec32h, sTile,
                                ValueRange{r, zcLoop.getInductionVar()});
      }
      {
        auto kpLoop = scf::ForOp::create(rewriter, loc, c0, vNumKP, c1);
        OpBuilder::InsertionGuard gk(rewriter);
        rewriter.setInsertionPointToStart(kpLoop.getBody());
        Value p = kpLoop.getInductionVar();
        Value kPanel = panel(packedK, b, p, vNumKP, kPanelStride, D * 32);
        Value col = arith::MulIOp::create(rewriter, loc, p, c32);
        GemmF16Op::create(rewriter, loc, sTile, packedQ, kPanel, c0, col,
                          rewriter.getI64IntegerAttr(D),
                          rewriter.getI64IntegerAttr(paddedN32));
      }

      // 3. Softmax in L1 cache (FP32 max/exp/sum, vectorized math.exp).
      int64_t vecN = (N / 32) * 32;
      Value vVecN = index(vecN);
      {
        auto rLoop = scf::ForOp::create(rewriter, loc, c0, validRows, c1);
        OpBuilder::InsertionGuard gr(rewriter);
        rewriter.setInsertionPointToStart(rLoop.getBody());
        Value r = rLoop.getInductionVar();
        Value qIdx = arith::AddIOp::create(rewriter, loc, qBase, r);

        // Apply scaleOp body + extend to f32 + track row max.
        auto maxLoop = scf::ForOp::create(rewriter, loc, c0, vN, c1,
                                          ValueRange{negInfF32});
        {
          OpBuilder::InsertionGuard gm(rewriter);
          rewriter.setInsertionPointToStart(maxLoop.getBody());
          Value j = maxLoop.getInductionVar();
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
          Value sF32 = arith::ExtFOp::create(rewriter, loc, f32, scaledF16);
          memref::StoreOp::create(rewriter, loc, sF32, sF32Row, ValueRange{j});
          Value nextMax = arith::MaximumFOp::create(
              rewriter, loc, maxLoop.getRegionIterArgs()[0], sF32);
          scf::YieldOp::create(rewriter, loc, nextMax);
        }
        Value maxVal = maxLoop.getResult(0);
        Value sumVal = zeroF32;
        if (vecN > 0) {
          Value bMaxVec =
              vector::BroadcastOp::create(rewriter, loc, vec32fTy, maxVal);
          auto expVecLoop = scf::ForOp::create(rewriter, loc, c0, vVecN, c32,
                                               ValueRange{zeroVec32f});
          {
            OpBuilder::InsertionGuard ge(rewriter);
            rewriter.setInsertionPointToStart(expVecLoop.getBody());
            Value j = expVecLoop.getInductionVar();
            Value sVec = vector::LoadOp::create(rewriter, loc, vec32fTy,
                                                sF32Row, ValueRange{j});
            Value diff = arith::SubFOp::create(rewriter, loc, sVec, bMaxVec);
            Value eVec = math::ExpOp::create(rewriter, loc, diff);
            vector::StoreOp::create(rewriter, loc, eVec, sF32Row,
                                    ValueRange{j});
            Value acc = arith::AddFOp::create(
                rewriter, loc, expVecLoop.getRegionIterArgs()[0], eVec);
            scf::YieldOp::create(rewriter, loc, acc);
          }
          sumVal = vector::ReductionOp::create(rewriter, loc,
                                               vector::CombiningKind::ADD,
                                               expVecLoop.getResult(0));
        }
        if (vecN < N) {
          auto expTailLoop = scf::ForOp::create(rewriter, loc, vVecN, vN, c1,
                                                ValueRange{sumVal});
          {
            OpBuilder::InsertionGuard gt(rewriter);
            rewriter.setInsertionPointToStart(expTailLoop.getBody());
            Value j = expTailLoop.getInductionVar();
            Value sVal =
                memref::LoadOp::create(rewriter, loc, sF32Row, ValueRange{j});
            Value diff = arith::SubFOp::create(rewriter, loc, sVal, maxVal);
            Value eVal = math::ExpOp::create(rewriter, loc, diff);
            memref::StoreOp::create(rewriter, loc, eVal, sF32Row,
                                    ValueRange{j});
            Value nextSum = arith::AddFOp::create(
                rewriter, loc, expTailLoop.getRegionIterArgs()[0], eVal);
            scf::YieldOp::create(rewriter, loc, nextSum);
          }
          sumVal = expTailLoop.getResult(0);
        }

        Value invSum = arith::DivFOp::create(rewriter, loc, oneF32, sumVal);
        if (vecN > 0) {
          Value bInvVec =
              vector::BroadcastOp::create(rewriter, loc, vec32fTy, invSum);
          auto normVec = scf::ForOp::create(rewriter, loc, c0, vVecN, c32);
          OpBuilder::InsertionGuard gn(rewriter);
          rewriter.setInsertionPointToStart(normVec.getBody());
          Value j = normVec.getInductionVar();
          Value eVec = vector::LoadOp::create(rewriter, loc, vec32fTy, sF32Row,
                                              ValueRange{j});
          Value pVecF32 = arith::MulFOp::create(rewriter, loc, eVec, bInvVec);
          Value pVecF16 =
              arith::TruncFOp::create(rewriter, loc, vec32hTy, pVecF32);
          vector::StoreOp::create(rewriter, loc, pVecF16, sTile,
                                  ValueRange{r, j});
        }
        if (vecN < N) {
          auto normTail = scf::ForOp::create(rewriter, loc, vVecN, vN, c1);
          OpBuilder::InsertionGuard gn(rewriter);
          rewriter.setInsertionPointToStart(normTail.getBody());
          Value j = normTail.getInductionVar();
          Value eVal =
              memref::LoadOp::create(rewriter, loc, sF32Row, ValueRange{j});
          Value pF32 = arith::MulFOp::create(rewriter, loc, eVal, invSum);
          Value pF16 = arith::TruncFOp::create(rewriter, loc, f16, pF32);
          memref::StoreOp::create(rewriter, loc, pF16, sTile, ValueRange{r, j});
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

      // 4. Pack sTile[0..8, 0..paddedN8] -> packedP, zero oTile, compute P @ V.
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
      {
        auto zrLoop = scf::ForOp::create(rewriter, loc, c0, c8, c1);
        OpBuilder::InsertionGuard gz(rewriter);
        rewriter.setInsertionPointToStart(zrLoop.getBody());
        Value r = zrLoop.getInductionVar();
        auto zcLoop = scf::ForOp::create(rewriter, loc, c0, vPaddedD32, c32);
        rewriter.setInsertionPointToStart(zcLoop.getBody());
        vector::StoreOp::create(rewriter, loc, zeroVec32h, oTile,
                                ValueRange{r, zcLoop.getInductionVar()});
      }
      {
        auto vpLoop = scf::ForOp::create(rewriter, loc, c0, vNumVP, c1);
        OpBuilder::InsertionGuard gv(rewriter);
        rewriter.setInsertionPointToStart(vpLoop.getBody());
        Value p = vpLoop.getInductionVar();
        Value vPanel =
            panel(packedV, b, p, vNumVP, vPanelStride, paddedN8 * 32);
        Value col = arith::MulIOp::create(rewriter, loc, p, c32);
        GemmF16Op::create(rewriter, loc, oTile, packedP, vPanel, c0, col,
                          rewriter.getI64IntegerAttr(paddedN8),
                          rewriter.getI64IntegerAttr(paddedD32));
      }

      // 5. Store oTile[0..validRows, 0..D] -> O[b, qBase + r, d].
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

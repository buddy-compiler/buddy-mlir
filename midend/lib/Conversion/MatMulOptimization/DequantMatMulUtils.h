//===- DequantMatMulUtils.h -----------------------------------------------===//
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
// Shared recognition of INT8 dequantization feeding matmul.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_DEQUANT_MATMUL_UTILS_H
#define BUDDY_DEQUANT_MATMUL_UTILS_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include <optional>
#include <utility>

namespace {
using namespace mlir;

struct DequantChain {
  Value i8Weight;   // Original i8 weight memref
  Value scale;      // Scale memref (f32)
  Value dequantBuf; // Intermediate dequantized buffer (to be eliminated)
  Value castBuf;    // Intermediate cast buffer (to be eliminated)
  linalg::GenericOp castOp;
  linalg::GenericOp mulOp;
  int scaleAxis; // Which axis the scale broadcasts over (non-1 dim)
};

static bool isSingleSitofpGeneric(linalg::GenericOp op) {
  if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1)
    return false;
  auto &body = op.getRegion().front();
  if (body.getNumArguments() != 2)
    return false;
  auto sitofpOp = dyn_cast<arith::SIToFPOp>(
      body.getTerminator()->getOperand(0).getDefiningOp());
  if (!sitofpOp)
    return false;
  if (sitofpOp.getOperand() != body.getArgument(0))
    return false;
  auto inType = dyn_cast<MemRefType>(op.getInputs()[0].getType());
  if (!inType)
    return false;
  return inType.getElementType().isInteger(8);
}

static bool isSingleMulfGeneric(linalg::GenericOp op) {
  if (op.getNumDpsInputs() != 2 || op.getNumDpsInits() != 1)
    return false;
  auto &body = op.getRegion().front();
  if (body.getNumArguments() != 3)
    return false;
  auto mulfOp = dyn_cast<arith::MulFOp>(
      body.getTerminator()->getOperand(0).getDefiningOp());
  if (!mulfOp)
    return false;
  auto lhs = mulfOp.getLhs();
  auto rhs = mulfOp.getRhs();
  return (lhs == body.getArgument(0) && rhs == body.getArgument(1)) ||
         (lhs == body.getArgument(1) && rhs == body.getArgument(0));
}

static std::optional<DequantChain> findDequantChain(Value matmulB,
                                                    bool allowFused = false) {
  // Elementwise fusion can combine the cast and per-column scale. Keep
  // recognition opt-in so existing unpacked kernel selection is unchanged.
  if (allowFused) {
    for (Operation *user : matmulB.getUsers()) {
      auto gen = dyn_cast<linalg::GenericOp>(user);
      if (!gen || gen.getNumDpsInputs() != 2 || gen.getNumDpsInits() != 1 ||
          gen.getOutputs()[0] != matmulB)
        continue;
      auto &body = gen.getRegion().front();
      if (body.getNumArguments() != 3 || body.getOperations().size() != 3)
        continue;
      auto mul =
          body.getTerminator()->getOperand(0).getDefiningOp<arith::MulFOp>();
      if (!mul)
        continue;
      for (unsigned wi = 0; wi != 2; ++wi) {
        unsigned si = 1 - wi;
        auto cast = mul.getLhs().getDefiningOp<arith::SIToFPOp>();
        Value scale = mul.getRhs();
        if (!cast) {
          cast = mul.getRhs().getDefiningOp<arith::SIToFPOp>();
          scale = mul.getLhs();
        }
        auto wt = dyn_cast<MemRefType>(gen.getInputs()[wi].getType());
        auto st = dyn_cast<MemRefType>(gen.getInputs()[si].getType());
        if (!cast || cast.getIn() != body.getArgument(wi) ||
            scale != body.getArgument(si) || !wt || !st ||
            !wt.getElementType().isInteger(8) || st.getRank() != 2 ||
            st.getDimSize(0) != 1)
          continue;
        return DequantChain{gen.getInputs()[wi],
                            gen.getInputs()[si],
                            matmulB,
                            Value{},
                            linalg::GenericOp{},
                            gen,
                            1};
      }
    }
  }
  // matmulB is the B operand of linalg.matmul (a memref)
  // We need to find linalg.generic ops that write into this memref.
  // Pattern: alloc -> cast_generic(i8_weight) -> mul_generic(cast_result,
  // scale)
  //          -> matmul uses mul_generic's output

  linalg::GenericOp mulGeneric = nullptr;
  for (auto *user : matmulB.getUsers()) {
    auto genOp = dyn_cast<linalg::GenericOp>(user);
    if (!genOp)
      continue;
    // Check if matmulB is one of the outputs of this generic
    for (auto output : genOp.getDpsInits()) {
      if (output == matmulB && isSingleMulfGeneric(genOp)) {
        mulGeneric = genOp;
        break;
      }
    }
    if (mulGeneric)
      break;
  }
  if (!mulGeneric)
    return std::nullopt;

  // Identify which input is the cast result and which is the scale
  Value castResult = mulGeneric.getInputs()[0];
  Value scaleInput = mulGeneric.getInputs()[1];

  // Find the cast generic that writes to castResult
  linalg::GenericOp castGeneric = nullptr;
  for (auto *user : castResult.getUsers()) {
    auto genOp = dyn_cast<linalg::GenericOp>(user);
    if (!genOp)
      continue;
    for (auto output : genOp.getDpsInits()) {
      if (output == castResult && isSingleSitofpGeneric(genOp)) {
        castGeneric = genOp;
        break;
      }
    }
    if (castGeneric)
      break;
  }

  if (!castGeneric) {
    // Try swapping: maybe scale is input[0] and cast is input[1]
    std::swap(castResult, scaleInput);
    for (auto *user : castResult.getUsers()) {
      auto genOp = dyn_cast<linalg::GenericOp>(user);
      if (!genOp)
        continue;
      for (auto output : genOp.getDpsInits()) {
        if (output == castResult && isSingleSitofpGeneric(genOp)) {
          castGeneric = genOp;
          break;
        }
      }
      if (castGeneric)
        break;
    }
    if (!castGeneric)
      return std::nullopt;
  }

  Value i8Weight = castGeneric.getInputs()[0];

  // Determine scale axis by looking at the mul generic's indexing maps
  auto indexingMaps = mulGeneric.getIndexingMapsArray();
  // indexingMaps[0] -> first input (cast result or scale)
  // indexingMaps[1] -> second input
  // indexingMaps[2] -> output
  // Find which input corresponds to the scale
  (void)indexingMaps; // Used for future extension

  // Find the scale axis (the non-broadcasted dimension)
  auto scaleType = dyn_cast<MemRefType>(scaleInput.getType());
  int scaleAxis = -1;
  if (scaleType) {
    for (int i = 0; i < (int)scaleType.getRank(); i++) {
      if (scaleType.getDimSize(i) != 1) {
        scaleAxis = i;
        break;
      }
    }
  }

  DequantChain chain;
  chain.i8Weight = i8Weight;
  chain.scale = scaleInput;
  chain.dequantBuf = matmulB;
  chain.castBuf = castResult;
  chain.castOp = castGeneric;
  chain.mulOp = mulGeneric;
  chain.scaleAxis = scaleAxis;
  return chain;
}

// Packed bytes cannot be consumed by a surviving row-major dequant operation.
static bool hasExclusivePackedDequant(DequantChain chain, Operation *matmul) {
  MLIRContext *ctx = matmul->getContext();
  AffineExpr d0 = getAffineDimExpr(0, ctx), d1 = getAffineDimExpr(1, ctx);
  auto identity = AffineMap::getMultiDimIdentityMap(2, ctx);
  auto broadcast =
      AffineMap::get(2, 0, {getAffineConstantExpr(0, ctx), d1}, ctx);
  auto castMaps = chain.castOp ? chain.castOp.getIndexingMapsArray()
                               : SmallVector<AffineMap>{identity, identity};
  auto mulMaps = chain.mulOp.getIndexingMapsArray();
  unsigned scaleIndex = chain.mulOp.getInputs()[0] == chain.scale ? 0 : 1;
  if (castMaps.size() != 2 || castMaps[0] != identity ||
      castMaps[1] != identity || mulMaps.size() != 3 ||
      mulMaps[scaleIndex] != broadcast || mulMaps[1 - scaleIndex] != identity ||
      mulMaps[2] != identity)
    return false;
  AffineExpr d2 = getAffineDimExpr(2, ctx);
  auto maps = cast<linalg::MatmulOp>(matmul).getIndexingMapsArray();
  if (maps.size() != 3 || maps[0] != AffineMap::get(3, 0, {d0, d2}, ctx) ||
      maps[1] != AffineMap::get(3, 0, {d2, d1}, ctx) ||
      maps[2] != AffineMap::get(3, 0, {d0, d1}, ctx))
    return false;
  auto privateBuffer = [](Value buffer, Operation *writer, Operation *reader) {
    if (!buffer.getDefiningOp<memref::AllocOp>())
      return false;
    for (Operation *user : buffer.getUsers())
      if (user != writer && user != reader && !isa<memref::DeallocOp>(user))
        return false;
    return true;
  };
  return (!chain.castOp ||
          privateBuffer(chain.castBuf, chain.castOp, chain.mulOp)) &&
         privateBuffer(chain.dequantBuf, chain.mulOp, matmul);
}
} // namespace

#endif // BUDDY_DEQUANT_MATMUL_UTILS_H

//===- LinalgTensorMatmulPadTilePass.cpp - Tensor matmul tiling -*- C++ -*-===//
//
// Part of the Buddy Compiler project, under the Apache License v2.0.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Tile tensor matmul before bufferization into complete matrix-unit tiles
// (M = N = 128, 512-bit A/B rows). Each axis is peeled: complete tiles slice
// the operands directly; only the single tail tile of an axis copies its valid
// part into a zero-padded complete tile. A C tail accumulates in such a tile
// and writes back only its valid part. Only matmul that -linalg-to-xsai-ame
// takes once complete (isXSAIAMEMatmul) are tiled; buffer matmul are left
// unchanged, as tiling happens only before bufferization.
//
//===----------------------------------------------------------------------===//

#include "Dialect/XSAIAME/XSAIAMETileRules.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <array>

using namespace mlir;

namespace {
// Valid Linalg operands share M/N/K. Static extents must agree; dynamic ones
// are taken from whichever operand knows them.
static bool hasCompatibleStaticExtent(int64_t lhs, int64_t rhs) {
  return ShapedType::isDynamic(lhs) || ShapedType::isDynamic(rhs) || lhs == rhs;
}

static int64_t commonExtent(int64_t lhs, int64_t rhs) {
  return ShapedType::isDynamic(lhs) ? rhs : lhs;
}

// Constant sizes give static dimensions, run-time tail sizes dynamic ones.
static Value tensorSlice(OpBuilder &builder, Location loc, Value source,
                         ArrayRef<OpFoldResult> offsets,
                         ArrayRef<OpFoldResult> sizes) {
  SmallVector<int64_t, 2> shape;
  for (OpFoldResult size : sizes)
    shape.push_back(getConstantIntValue(size).value_or(ShapedType::kDynamic));
  auto type = RankedTensorType::get(
      shape, cast<RankedTensorType>(source.getType()).getElementType());
  SmallVector<OpFoldResult, 2> strides(2, builder.getIndexAttr(1));
  return tensor::ExtractSliceOp::create(builder, loc, type, source, offsets,
                                        sizes, strides);
}

// Copy the valid part of a tail tile into a zeroed complete tile. Zero K
// columns of A and rows of B contribute nothing; padded M/N results are
// discarded.
static Value completeTile(OpBuilder &builder, Location loc, Value valid,
                          RankedTensorType tileType,
                          ArrayRef<OpFoldResult> sizes) {
  if (valid.getType() == tileType)
    return valid;
  SmallVector<OpFoldResult, 2> low(2, builder.getIndexAttr(0)), high;
  for (auto [size, extent] : llvm::zip(sizes, tileType.getShape())) {
    if (std::optional<int64_t> known = getConstantIntValue(size)) {
      high.push_back(builder.getIndexAttr(extent - *known));
      continue;
    }
    Value complete = arith::ConstantIndexOp::create(builder, loc, extent);
    high.push_back(
        arith::SubIOp::create(builder, loc, complete, cast<Value>(size))
            .getResult());
  }
  Type element = tileType.getElementType();
  Value zero = arith::ConstantOp::create(builder, loc, element,
                                         builder.getZeroAttr(element));
  return tensor::PadOp::create(builder, loc, tileType, valid, low, high, zero)
      .getResult();
}

// The operand tile at offsets: a direct slice for a complete tile, a
// zero-padded copy for a tail.
static Value operandTile(OpBuilder &builder, Location loc, Value source,
                         RankedTensorType tileType,
                         ArrayRef<OpFoldResult> offsets,
                         ArrayRef<OpFoldResult> sizes) {
  return completeTile(builder, loc,
                      tensorSlice(builder, loc, source, offsets, sizes),
                      tileType, sizes);
}

using TileBody = function_ref<Value(OpBuilder &, Location, Value offset,
                                    OpFoldResult size, Value acc)>;

// Peel one axis: complete tiles run in a loop without any check, then the
// tail, if any, runs once with its valid size. Constant extents fold both
// decisions at compile time.
static Value peel(OpBuilder &builder, Location loc, OpFoldResult extent,
                  int64_t step, Value acc, TileBody body) {
  OpFoldResult complete = builder.getIndexAttr(step);
  auto loop = [&](Value upper, Value initial) {
    Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
    Value stride = arith::ConstantIndexOp::create(builder, loc, step);
    return scf::ForOp::create(builder, loc, zero, upper, stride,
                              ValueRange{initial},
                              [&](OpBuilder &inner, Location innerLoc, Value iv,
                                  ValueRange args) {
                                scf::YieldOp::create(inner, innerLoc,
                                                     body(inner, innerLoc, iv,
                                                          complete, args[0]));
                              })
        .getResult(0);
  };
  if (std::optional<int64_t> known = getConstantIntValue(extent)) {
    int64_t full = *known / step * step;
    if (full == step)
      acc = body(builder, loc, arith::ConstantIndexOp::create(builder, loc, 0),
                 complete, acc);
    else if (full)
      acc = loop(arith::ConstantIndexOp::create(builder, loc, full), acc);
    if (int64_t tail = *known - full)
      acc =
          body(builder, loc, arith::ConstantIndexOp::create(builder, loc, full),
               builder.getIndexAttr(tail), acc);
    return acc;
  }
  Value total = cast<Value>(extent);
  Value stride = arith::ConstantIndexOp::create(builder, loc, step);
  Value tail = arith::RemUIOp::create(builder, loc, total, stride);
  Value full = arith::SubIOp::create(builder, loc, total, tail);
  acc = loop(full, acc);
  Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
  Value hasTail =
      arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ne, tail, zero);
  auto peeled = scf::IfOp::create(builder, loc, TypeRange{acc.getType()},
                                  hasTail, /*withElseRegion=*/true);
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(&peeled.getThenRegion().front());
  scf::YieldOp::create(builder, loc, body(builder, loc, full, tail, acc));
  builder.setInsertionPointToStart(&peeled.getElseRegion().front());
  scf::YieldOp::create(builder, loc, acc);
  return peeled.getResult(0);
}

class PadTileTensorMatmul final : public OpRewritePattern<linalg::MatmulOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::MatmulOp matmul,
                                PatternRewriter &rewriter) const override {
    if (!::buddy::xsaiame::isXSAIAMEMatmul(matmul) ||
        !matmul.hasPureTensorSemantics())
      return failure();
    Value a = matmul.getInputs()[0], b = matmul.getInputs()[1];
    Value c = matmul.getOutputs()[0];
    auto aType = cast<RankedTensorType>(a.getType());
    auto bType = cast<RankedTensorType>(b.getType());
    auto cType = cast<RankedTensorType>(c.getType());
    if (!hasCompatibleStaticExtent(aType.getDimSize(0), cType.getDimSize(0)) ||
        !hasCompatibleStaticExtent(bType.getDimSize(1), cType.getDimSize(1)) ||
        !hasCompatibleStaticExtent(aType.getDimSize(1), bType.getDimSize(0)))
      return failure();
    std::array<int64_t, 3> tileSizes = {
        ::buddy::xsaiame::kTileM, ::buddy::xsaiame::kTileN,
        ::buddy::xsaiame::getTileK(
            ::buddy::xsaiame::getInputElementToken(aType.getElementType()))};
    std::array<int64_t, 3> extents = {
        commonExtent(aType.getDimSize(0), cType.getDimSize(0)),
        commonExtent(bType.getDimSize(1), cType.getDimSize(1)),
        commonExtent(aType.getDimSize(1), bType.getDimSize(0))};
    bool isStatic = aType.hasStaticShape() && bType.hasStaticShape() &&
                    cType.hasStaticShape();
    // A complete tile is already legal; generated tiles stop here too.
    if (isStatic && extents == tileSizes)
      return failure();

    Location loc = matmul.getLoc();
    if (isStatic && llvm::is_contained(extents, 0)) {
      rewriter.replaceOp(matmul, c);
      return success();
    }
    Value views[] = {a, b, a};
    unsigned axes[] = {0, 1, 1};
    std::array<OpFoldResult, 3> sizes;
    for (unsigned axis = 0; axis < 3; ++axis)
      sizes[axis] =
          ShapedType::isDynamic(extents[axis])
              ? OpFoldResult(tensor::DimOp::create(rewriter, loc, views[axis],
                                                   axes[axis])
                                 .getResult())
              : OpFoldResult(rewriter.getIndexAttr(extents[axis]));
    SmallVector<NamedAttribute, 1> attributes;
    if (Attribute castKind = matmul.getCastAttr())
      attributes.push_back(rewriter.getNamedAttr("cast", castKind));
    auto aTileType = RankedTensorType::get({tileSizes[0], tileSizes[2]},
                                           aType.getElementType());
    auto bTileType = RankedTensorType::get({tileSizes[2], tileSizes[1]},
                                           bType.getElementType());
    auto cTileType = RankedTensorType::get({tileSizes[0], tileSizes[1]},
                                           cType.getElementType());
    OpFoldResult origin = rewriter.getIndexAttr(0);
    SmallVector<OpFoldResult, 2> strides(2, rewriter.getIndexAttr(1));

    auto cTile = [&](OpBuilder &builder, Location tileLoc, Value m0,
                     OpFoldResult mSize, Value n0, OpFoldResult nSize,
                     Value destination) -> Value {
      Value valid =
          tensorSlice(builder, tileLoc, destination, {m0, n0}, {mSize, nSize});
      Value initial =
          completeTile(builder, tileLoc, valid, cTileType, {mSize, nSize});
      Value product = peel(
          builder, tileLoc, sizes[2], tileSizes[2], initial,
          [&](OpBuilder &kb, Location kl, Value k0, OpFoldResult kSize,
              Value acc) -> Value {
            Value aTile =
                operandTile(kb, kl, a, aTileType, {m0, k0}, {mSize, kSize});
            Value bTile =
                operandTile(kb, kl, b, bTileType, {k0, n0}, {kSize, nSize});
            return linalg::MatmulOp::create(kb, kl, TypeRange{cTileType},
                                            ValueRange{aTile, bTile},
                                            ValueRange{acc}, attributes)
                .getResult(0);
          });
      // Only the valid part of a padded C tail returns to the destination.
      if (product.getType() != valid.getType())
        product = tensorSlice(builder, tileLoc, product, {origin, origin},
                              {mSize, nSize});
      return tensor::InsertSliceOp::create(
                 builder, tileLoc, product, destination,
                 SmallVector<OpFoldResult, 2>{m0, n0},
                 SmallVector<OpFoldResult, 2>{mSize, nSize}, strides)
          .getResult();
    };
    Value result =
        peel(rewriter, loc, sizes[0], tileSizes[0], c,
             [&](OpBuilder &mb, Location ml, Value m0, OpFoldResult mSize,
                 Value rows) -> Value {
               return peel(mb, ml, sizes[1], tileSizes[1], rows,
                           [&](OpBuilder &nb, Location nl, Value n0,
                               OpFoldResult nSize, Value tile) -> Value {
                             return cTile(nb, nl, m0, mSize, n0, nSize, tile);
                           });
             });
    rewriter.replaceOp(matmul, result);
    return success();
  }
};

class LinalgTensorMatmulPadTilePass
    : public PassWrapper<LinalgTensorMatmulPadTilePass,
                         OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LinalgTensorMatmulPadTilePass)

  StringRef getArgument() const final {
    return "linalg-tensor-matmul-pad-tile";
  }
  StringRef getDescription() const final {
    return "Tile tensor matmul into complete M/N=128, 512-bit-row matrix "
           "tiles before bufferization, zero-padding only tail tiles";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect, scf::SCFDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<PadTileTensorMatmul>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

namespace mlir::buddy {
void registerLinalgTensorMatmulPadTilePass() {
  PassRegistration<LinalgTensorMatmulPadTilePass>();
}
} // namespace mlir::buddy

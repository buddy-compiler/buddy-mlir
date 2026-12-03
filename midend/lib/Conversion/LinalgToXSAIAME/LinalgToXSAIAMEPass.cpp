//===- LinalgToXSAIAMEPass.cpp - Linalg to XSAIAME Conversion ---*- C++ -*-===//
//
// Part of the Buddy Compiler project, under the Apache License v2.0.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Lower static-shape buffer matmul that are exactly one complete matrix tile
// (M = N = 128, 512-bit A/B rows) to native XSAIAME; every other matmul is
// left unchanged. Tiling into complete tiles happens on tensors, before
// bufferization. A separate ordered rewrite then promotes safe K-loop
// accumulators, independently of how the loops were produced.
//
//===----------------------------------------------------------------------===//

#include "Dialect/XSAIAME/XSAIAMETileRules.h"
#include "XSAIAME/XSAIAMEDialect.h"
#include "XSAIAME/XSAIAMEOps.h"
#include "XSAIAME/XSAIAMETypes.h"
#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>

using namespace mlir;
using namespace buddy::xsaiame;

namespace {

static void emitXSAIAMEMatmul(OpBuilder &builder, Location loc, Value a,
                              Value b, Value c, ArrayRef<int64_t> extents,
                              StringRef element, StringRef accumulator) {
  MLIRContext *context = builder.getContext();
  TileType aType =
      TileType::get(context, "a", {extents[0], extents[2]}, element);
  TileType bType =
      TileType::get(context, "b", {extents[1], extents[2]}, element);
  TileType cType =
      TileType::get(context, "c", {extents[0], extents[1]}, accumulator);
  Value aTile =
      LoadOp::create(builder, loc, aType, a, ValueRange{}).getResult();
  Value bTile = LoadOp::create(builder, loc, bType, b, ValueRange{},
                               /*transpose=*/true)
                    .getResult();
  Value cTile =
      LoadOp::create(builder, loc, cType, c, ValueRange{}).getResult();
  Value result = MmaOp::create(builder, loc, aTile, bTile, cTile, ValueRange{})
                     .getResult();
  StoreOp::create(builder, loc, result, c, ValueRange{});
}

class MatmulToXSAIAME final : public OpRewritePattern<linalg::MatmulOp> {
public:
  MatmulToXSAIAME(MLIRContext *context, AliasAnalysis &aliasAnalysis)
      : OpRewritePattern(context), aliasAnalysis(aliasAnalysis) {}

  LogicalResult matchAndRewrite(linalg::MatmulOp matmul,
                                PatternRewriter &rewriter) const override {
    if (!isXSAIAMEMatmul(matmul) || !matmul.hasPureBufferSemantics())
      return failure();

    // The Linalg verifier checks that static extents agree across operands.
    auto aType = cast<MemRefType>(matmul.getInputs()[0].getType());
    auto bType = cast<MemRefType>(matmul.getInputs()[1].getType());
    auto cType = cast<MemRefType>(matmul.getOutputs()[0].getType());
    if (!aType.hasStaticShape() || !bType.hasStaticShape() ||
        !cType.hasStaticShape())
      return failure();
    StringRef input = getInputElementToken(aType.getElementType());
    int64_t extents[] = {aType.getDimSize(0), bType.getDimSize(1),
                         aType.getDimSize(1)};
    // The hardware does not support matmul on incomplete tiles.
    if (!isFullTile(extents[0], extents[1], extents[2], input))
      return failure();

    Value a = matmul.getInputs()[0];
    Value b = matmul.getInputs()[1];
    Value c = matmul.getOutputs()[0];
    // Linalg updates C during the reduction. Replacing it with whole-tile
    // loads followed by a store is equivalent only when C cannot alias A/B.
    if (!aliasAnalysis.alias(c, a).isNo() || !aliasAnalysis.alias(c, b).isNo())
      return failure();

    emitXSAIAMEMatmul(rewriter, matmul.getLoc(), a, b, c, extents, input,
                      getAccumulatorToken(cType.getElementType()));
    rewriter.eraseOp(matmul);
    return success();
  }

private:
  AliasAnalysis &aliasAnalysis;
};

// Only simple scalar address arithmetic and view construction may share a
// live matrix accumulator. In particular, "pure" math can lower to calls;
// memory-effect freedom alone does not prove it safe for the native tile ABI.
static bool isAccumulatorLoopScalarOp(Operation &op) {
  if (op.getNumRegions() || !isMemoryEffectFree(&op))
    return false;
  if (isa<memref::SubViewOp, memref::CastOp, memref::DimOp,
          memref::ExtractStridedMetadataOp,
          memref::ExtractAlignedPointerAsIndexOp>(op))
    return true;
  if (op.getName().getDialectNamespace() != "arith")
    return false;
  auto supportedType = [](Type type) {
    if (type.isIndex())
      return true;
    auto integer = dyn_cast<IntegerType>(type);
    return integer && integer.isSignless() && integer.getWidth() <= 64;
  };
  return llvm::all_of(op.getOperandTypes(), supportedType) &&
         llvm::all_of(op.getResultTypes(), supportedType);
}

class PromoteMatmulAccumulator final : public OpRewritePattern<scf::ForOp> {
public:
  PromoteMatmulAccumulator(MLIRContext *context, AliasAnalysis &aliasAnalysis)
      : OpRewritePattern(context), aliasAnalysis(aliasAnalysis) {}

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rewriter) const override {
    if (loop.getNumResults() || !loop.getInitArgs().empty())
      return failure();
    MmaOp mma;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (auto candidate = dyn_cast<MmaOp>(op)) {
        if (mma)
          return failure();
        mma = candidate;
      }
    }
    if (!mma || !mma.getDynamicSizes().empty() || !mma.getResult().hasOneUse())
      return failure();

    auto load = mma.getC().getDefiningOp<LoadOp>();
    auto store = dyn_cast<StoreOp>(*mma.getResult().getUsers().begin());
    if (!load || !store || load->getBlock() != loop.getBody() ||
        store->getBlock() != loop.getBody() || !load.getResult().hasOneUse() ||
        load.getView() != store.getView() || load.getTranspose() ||
        store.getTranspose() || !load.getDynamicSizes().empty() ||
        !store.getDynamicSizes().empty() ||
        !loop.isDefinedOutsideOfLoop(load.getView()))
      return failure();
    for (int64_t extent : load.getResult().getType().getShape())
      if (extent <= 0)
        return failure();

    for (Operation &op : loop.getBody()->without_terminator()) {
      if (&op == load.getOperation() || &op == store.getOperation() ||
          &op == mma.getOperation())
        continue;
      if (auto otherLoad = dyn_cast<LoadOp>(op)) {
        if (!aliasAnalysis.alias(load.getView(), otherLoad.getView()).isNo())
          return failure();
        continue;
      }
      if (!isAccumulatorLoopScalarOp(op))
        return failure();
    }

    Location loc = loop.getLoc();
    // A zero-trip loop must not introduce even a read of C. The guard is
    // required independently of any surrounding tiling/padding control flow.
    auto predicate = loop.getUnsignedCmp() ? arith::CmpIPredicate::ult
                                           : arith::CmpIPredicate::slt;
    Value nonempty = arith::CmpIOp::create(
        rewriter, loc, predicate, loop.getLowerBound(), loop.getUpperBound());
    scf::IfOp::create(
        rewriter, loc, nonempty, [&](OpBuilder &builder, Location bodyLoc) {
          Value initial = builder.clone(*load.getOperation())->getResult(0);
          auto promoted = scf::ForOp::create(
              builder, bodyLoc, loop.getLowerBound(), loop.getUpperBound(),
              loop.getStep(), ValueRange{initial},
              [&](OpBuilder &inner, Location innerLoc, Value iv,
                  ValueRange iterArgs) {
                IRMapping mapping;
                mapping.map(loop.getInductionVar(), iv);
                mapping.map(load.getResult(), iterArgs[0]);
                for (Operation &op : loop.getBody()->without_terminator())
                  if (&op != load.getOperation() && &op != store.getOperation())
                    inner.clone(op, mapping);
                scf::YieldOp::create(inner, innerLoc,
                                     mapping.lookup(mma.getResult()));
              },
              loop.getUnsignedCmp());
          promoted->setDiscardableAttrs(loop->getDiscardableAttrDictionary());
          IRMapping storeMapping;
          storeMapping.map(mma.getResult(), promoted.getResult(0));
          builder.clone(*store.getOperation(), storeMapping);
          scf::YieldOp::create(builder, bodyLoc);
        });
    rewriter.eraseOp(loop);
    return success();
  }

private:
  AliasAnalysis &aliasAnalysis;
};

class LinalgToXSAIAMEPass
    : public PassWrapper<LinalgToXSAIAMEPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LinalgToXSAIAMEPass)

  StringRef getArgument() const final { return "linalg-to-xsai-ame"; }
  StringRef getDescription() const final {
    return "Lower buffer matmul that are one complete matrix tile to XSAIAME "
           "and promote safe loop accumulators";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<XSAIAMEDialect, arith::ArithDialect, linalg::LinalgDialect,
                    memref::MemRefDialect, scf::SCFDialect>();
  }

  void runOnOperation() override {
    AliasAnalysis aliasAnalysis(getOperation());
    RewritePatternSet patterns(&getContext());
    patterns.add<MatmulToXSAIAME>(&getContext(), aliasAnalysis);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
      return;
    }
    RewritePatternSet promotions(&getContext());
    promotions.add<PromoteMatmulAccumulator>(&getContext(), aliasAnalysis);
    if (failed(applyPatternsGreedily(getOperation(), std::move(promotions))))
      signalPassFailure();
  }
};

} // namespace

namespace mlir::buddy {
void registerLinalgToXSAIAMEPass() { PassRegistration<LinalgToXSAIAMEPass>(); }
} // namespace mlir::buddy

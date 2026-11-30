//===- LinalgPromoteXSAIAMEAccumulatorPass.cpp - f32 matmul accumulation --===//
//
// Part of the Buddy Compiler project, under the Apache License v2.0.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// mma multiplies half (f16, bf16) A and B into f32 C tiles only. Rewrite a
// tensor matmul whose C is half, like A and B, into the same matmul
// accumulating in f32: C is extended before the matmul, and the result is
// truncated once, after the complete reduction. Only matmul that the XSAIAME
// Linalg passes take once C is f32 (isXSAIAMEMatmul) are rewritten. This
// changes the numerics: the reduction no longer rounds to half after each
// addition.
//
//===----------------------------------------------------------------------===//

#include "Dialect/XSAIAME/XSAIAMETileRules.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {

// Convert the actual C, not an assumed zero: it may carry a bias, which a
// zero-length reduction returns unchanged. A splat constant (the zero C of an
// imported matmul) and a fill convert their scalar only.
static Value convertTensor(OpBuilder &builder, Location loc, Value input,
                           Type elementType) {
  auto sourceType = cast<RankedTensorType>(input.getType());
  bool extend = elementType.getIntOrFloatBitWidth() >
                sourceType.getElementType().getIntOrFloatBitWidth();
  auto convert = [&](OpBuilder &b, Location l, Value scalar) -> Value {
    if (extend)
      return arith::ExtFOp::create(b, l, elementType, scalar,
                                   /*fastmath=*/nullptr);
    return arith::TruncFOp::create(b, l, elementType, scalar);
  };
  SplatElementsAttr splat;
  if (matchPattern(input, m_Constant(&splat))) {
    APFloat value = splat.getSplatValue<APFloat>();
    bool losesInfo;
    value.convert(cast<FloatType>(elementType).getFloatSemantics(),
                  APFloat::rmNearestTiesToEven, &losesInfo);
    return arith::ConstantOp::create(
        builder, loc,
        DenseElementsAttr::get(sourceType.clone(elementType), value));
  }
  SmallVector<Value> dynamicSizes;
  for (int64_t axis = 0; axis < sourceType.getRank(); ++axis)
    if (sourceType.isDynamicDim(axis))
      dynamicSizes.push_back(tensor::DimOp::create(builder, loc, input, axis));
  Value empty = tensor::EmptyOp::create(builder, loc, sourceType.getShape(),
                                        elementType, dynamicSizes);
  if (auto fill = input.getDefiningOp<linalg::FillOp>())
    return linalg::FillOp::create(
               builder, loc,
               ValueRange{convert(builder, loc, fill.getInputs()[0])},
               ValueRange{empty})
        .getResult(0);
  AffineMap identity = builder.getMultiDimIdentityMap(sourceType.getRank());
  SmallVector<utils::IteratorType> iterators(sourceType.getRank(),
                                             utils::IteratorType::parallel);
  return linalg::GenericOp::create(
             builder, loc, TypeRange{empty.getType()}, ValueRange{input},
             ValueRange{empty}, ArrayRef<AffineMap>{identity, identity},
             iterators,
             [&](OpBuilder &body, Location bodyLoc, ValueRange args) {
               linalg::YieldOp::create(body, bodyLoc,
                                       convert(body, bodyLoc, args[0]));
             })
      .getResult(0);
}

static bool isPromotable(linalg::MatmulOp matmul, Type f32) {
  if (!matmul.hasPureTensorSemantics())
    return false;
  Type c = cast<ShapedType>(matmul.getOutputs()[0].getType()).getElementType();
  Type a = cast<ShapedType>(matmul.getInputs()[0].getType()).getElementType();
  return (c.isF16() || c.isBF16()) && a == c &&
         ::buddy::xsaiame::isXSAIAMEMatmul(matmul, f32);
}

class LinalgPromoteXSAIAMEAccumulatorPass
    : public PassWrapper<LinalgPromoteXSAIAMEAccumulatorPass,
                         OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      LinalgPromoteXSAIAMEAccumulatorPass)

  StringRef getArgument() const final {
    return "linalg-promote-xsai-ame-accumulator";
  }
  StringRef getDescription() const final {
    return "Accumulate half tensor matmul in f32, as XSAIAME mma does, and "
           "truncate the result once";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() override {
    Type f32 = Float32Type::get(&getContext());
    SmallVector<linalg::MatmulOp> matmuls;
    getOperation().walk([&](linalg::MatmulOp matmul) {
      if (isPromotable(matmul, f32))
        matmuls.push_back(matmul);
    });
    IRRewriter rewriter(&getContext());
    for (linalg::MatmulOp matmul : matmuls) {
      Location loc = matmul.getLoc();
      Type half = cast<ShapedType>(matmul.getResultTypes()[0]).getElementType();
      rewriter.setInsertionPoint(matmul);
      Value initial = convertTensor(rewriter, loc, matmul.getOutputs()[0], f32);
      NamedAttrList attributes(matmul->getAttrs());
      attributes.erase("operandSegmentSizes");
      Value result = linalg::MatmulOp::create(
                         rewriter, loc, TypeRange{initial.getType()},
                         matmul.getInputs(), ValueRange{initial}, attributes)
                         .getResult(0);
      rewriter.replaceOp(matmul, convertTensor(rewriter, loc, result, half));
    }
  }
};

} // namespace

namespace mlir::buddy {
void registerLinalgPromoteXSAIAMEAccumulatorPass() {
  PassRegistration<LinalgPromoteXSAIAMEAccumulatorPass>();
}
} // namespace mlir::buddy

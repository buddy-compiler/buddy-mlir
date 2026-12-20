//===- VectorExpApproximation.cpp - Prefill elementwise optimization
//-------===//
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

#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/MapVector.h"
#include <numeric>

using namespace mlir;

namespace {
class PrefillElementwiseFusionPass
    : public PassWrapper<PrefillElementwiseFusionPass,
                         OperationPass<func::FuncOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrefillElementwiseFusionPass)
  PrefillElementwiseFusionPass() = default;
  PrefillElementwiseFusionPass(const PrefillElementwiseFusionPass &other)
      : PassWrapper(other) {}
  Option<bool> sameShapeOnly{
      *this, "same-shape-only",
      llvm::cl::desc("Restrict fusion to same-shape, non-broadcast edges"),
      llvm::cl::init(false)};
  StringRef getArgument() const final { return "fuse-prefill-elementwise"; }
  StringRef getDescription() const final {
    return "Fuse parallel generic kernels while preserving named contractions";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect,
                    tensor::TensorDialect>();
  }
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    linalg::populateElementwiseOpsFusionPatterns(
        patterns, [strict = bool(sameShapeOnly)](OpOperand *operand) {
          auto producer = operand->get().getDefiningOp<linalg::GenericOp>();
          auto consumer = dyn_cast<linalg::GenericOp>(operand->getOwner());
          if (!producer || !consumer || !producer->hasOneUse())
            return false;
          if (strict &&
              (producer->getNumResults() != 1 ||
               consumer->getNumResults() != 1 ||
               cast<ShapedType>(producer->getResult(0).getType()).getShape() !=
                   cast<ShapedType>(consumer->getResult(0).getType())
                       .getShape() ||
               !consumer.getMatchingIndexingMap(operand).isPermutation()))
            return false;
          auto parallel = [](linalg::GenericOp op) {
            return llvm::none_of(op.getIteratorTypesArray(),
                                 linalg::isReductionIterator);
          };
          return parallel(producer) && parallel(consumer);
        });
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

class VectorExpApproximationPass
    : public PassWrapper<VectorExpApproximationPass,
                         OperationPass<func::FuncOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VectorExpApproximationPass)
  VectorExpApproximationPass() = default;
  VectorExpApproximationPass(const VectorExpApproximationPass &other)
      : PassWrapper(other) {}

  Option<bool> erf{*this, "erf", llvm::cl::init(false),
                   llvm::cl::desc("Also approximate FP32 vector erf")};
  Option<bool> vectorizeDivRsqrt{
      *this, "vectorize-div-rsqrt", llvm::cl::init(false),
      llvm::cl::desc("Also vectorize FP32 division and reciprocal square root "
                     "without polynomial approximation")};
  Option<int64_t> vectorWidth{
      *this, "vector-width", llvm::cl::init(0),
      llvm::cl::desc(
          "Maximum width for eligible affine math loops (0 disables)")};

  StringRef getArgument() const final { return "approximate-vector-exp"; }
  StringRef getDescription() const final {
    return "Approximate FP32 vector exp and optionally erf with MLIR "
           "polynomials";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, math::MathDialect,
                    vector::VectorDialect>();
  }
  bool matches(StringRef name) const {
    return name == math::ExpOp::getOperationName() ||
           (erf && name == math::ErfOp::getOperationName());
  }

  void vectorizeMathLoops() {
    // Keep the outer parallel schedule. Select only independent, contiguous
    // inner loops and choose a width that needs no masked tail.
    llvm::MapVector<int64_t, DenseSet<Operation *>> groups;
    getOperation().walk([&](affine::AffineForOp loop) {
      auto count = loop.getStaticTripCount();
      if (!count || count->isZero() || loop.getStepAsInt() != 1)
        return;
      int64_t width = std::gcd<int64_t>(vectorWidth, count->urem(vectorWidth));
      if (width < 2)
        return;
      bool found = false;
      for (Operation &op : *loop.getBody()) {
        if (op.getNumRegions())
          return;
        for (Type type : op.getOperandTypes())
          if (auto ty = dyn_cast<MemRefType>(type);
              ty && !ty.getLayout().isIdentity())
            return;
        // Only widen these operations. They stay out of matches(), which
        // also controls the polynomial rewrites below.
        if ((matches(op.getName().getStringRef()) ||
             (vectorizeDivRsqrt && isa<arith::DivFOp, math::RsqrtOp>(op))) &&
            op.getResult(0).getType().isF32())
          found = true;
      }
      if (found && affine::isLoopParallel(loop))
        groups[width].insert(loop);
    });
    for (auto &[width, loops] : groups)
      affine::vectorizeAffineLoops(getOperation(), loops, {width}, {});
  }

  void runOnOperation() override {
    if (vectorWidth < 0) {
      getOperation().emitError("vector-width must be non-negative");
      return signalPassFailure();
    }
    if (vectorWidth > 1)
      vectorizeMathLoops();
    SmallVector<Operation *> selected;
    getOperation().walk([&](Operation *op) {
      if (!matches(op->getName().getStringRef()))
        return;
      auto type = dyn_cast<VectorType>(op->getResult(0).getType());
      if (type && type.getElementType().isF32())
        selected.push_back(op);
    });
    if (selected.empty())
      return;
    RewritePatternSet patterns(&getContext());
    populateMathPolynomialApproximationPatterns(
        patterns, [&](StringRef name) { return matches(name); });
    GreedyRewriteConfig config;
    config.setStrictness(GreedyRewriteStrictness::ExistingAndNewOps);
    if (failed(applyOpPatternsGreedily(selected, std::move(patterns), config)))
      signalPassFailure();
  }
};
} // namespace

namespace mlir::buddy {
void registerPrefillElementwiseFusionPass() {
  PassRegistration<PrefillElementwiseFusionPass>();
}
void registerVectorExpApproximationPass() {
  PassRegistration<VectorExpApproximationPass>();
}
} // namespace mlir::buddy

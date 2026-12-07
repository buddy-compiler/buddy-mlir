//===- FlattenElementwise.cpp - Flatten pointwise Linalg loops ------------===//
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

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;

namespace {
class FlattenElementwisePass
    : public PassWrapper<FlattenElementwisePass, OperationPass<func::FuncOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FlattenElementwisePass)

  StringRef getArgument() const final { return "linalg-flatten-elementwise"; }
  StringRef getDescription() const final {
    return "Flatten rank-three pointwise kernels on unencoded tensors with "
           "identity maps, including binary kernels and inlined scalar "
           "multiplies";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect,
                    tensor::TensorDialect>();
  }
  void runOnOperation() override {
    SmallVector<linalg::GenericOp> selected;
    getOperation().walk([&](linalg::GenericOp op) {
      if (!op.hasPureTensorSemantics() || op.getNumLoops() != 3 ||
          op.getNumParallelLoops() != 3 || op.getNumDpsInits() != 1 ||
          !llvm::all_of(op.getIndexingMapsArray(),
                        [](AffineMap map) { return map.isIdentity(); }))
        return;
      if (llvm::any_of(op->getOperandTypes(), [](Type type) {
            auto tensor = dyn_cast<RankedTensorType>(type);
            return tensor && tensor.getEncoding();
          }))
        return;
      if (op.getNumDpsInputs() == 2 ||
          (op.getNumDpsInputs() == 1 && op.walk([](arith::MulFOp) {
                                            return WalkResult::interrupt();
                                          }).wasInterrupted()))
        selected.push_back(op);
    });

    IRRewriter rewriter(&getContext());
    ReassociationIndices dims{0, 1, 2};
    for (linalg::GenericOp op : selected) {
      rewriter.setInsertionPoint(op);
      auto flattened = linalg::collapseOpIterationDims(op, dims, rewriter);
      if (failed(flattened)) {
        op.emitError("could not flatten pointwise iteration dimensions");
        return signalPassFailure();
      }
      rewriter.replaceOp(op, flattened->results);
    }
  }
};
} // namespace

namespace mlir::buddy {
void registerFlattenElementwisePass() {
  PassRegistration<FlattenElementwisePass>();
}
} // namespace mlir::buddy

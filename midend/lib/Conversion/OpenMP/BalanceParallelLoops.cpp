//===- BalanceParallelLoops.cpp - Distribute independent rows ------------===//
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
#include "mlir/Pass/Pass.h"
#include <numeric>

using namespace mlir;

namespace {
struct BalanceParallelLoopsPass
    : PassWrapper<BalanceParallelLoopsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BalanceParallelLoopsPass)
  BalanceParallelLoopsPass() = default;
  BalanceParallelLoopsPass(const BalanceParallelLoopsPass &other)
      : PassWrapper(other) {}

  StringRef getArgument() const final { return "balance-parallel-loops"; }
  StringRef getDescription() const final {
    return "Distribute independent rows of uneven affine parallel loops";
  }
  Option<int64_t> threads{*this, "num-threads",
                          llvm::cl::desc("Target OpenMP team size"),
                          llvm::cl::init(1)};

  Option<int64_t> serialLimit{
      *this, "max-serial-trip-count",
      llvm::cl::desc("Run small scalar fills and conversions on the caller"),
      llvm::cl::init(0)};

  // Avoid a team launch for a small fill or a scalar map. Restrict this
  // to straight-line arithmetic and affine accesses, excluding calls,
  // synchronization, nested loops, and work with observable thread IDs.
  bool isSmallMap(affine::AffineParallelOp loop, int64_t count) {
    if (count > serialLimit || !loop.getLowerBoundsMap().isSingleConstant() ||
        !loop.getUpperBoundsMap().isSingleConstant())
      return false;
    auto ops = loop.getBody()->without_terminator();
    return llvm::range_size(ops) <= 3 && llvm::all_of(ops, [](Operation &op) {
             return isa<affine::AffineLoadOp, affine::AffineStoreOp,
                        arith::ExtFOp, arith::MulFOp, arith::SubFOp>(op);
           });
  }

  void runOnOperation() override {
    if (threads < 1 || serialLimit < 0) {
      getOperation().emitError("expected positive num-threads and nonnegative "
                               "max-serial-trip-count");
      return signalPassFailure();
    }
    if (threads == 1)
      return;
    getOperation().walk([&](affine::AffineParallelOp outer) {
      if (outer.getNumDims() != 1 || outer.getNumResults() ||
          outer->getParentOfType<affine::AffineParallelOp>() ||
          outer.getSteps()[0] != 1)
        return;
      auto ranges = outer.getConstantRanges();
      if (!ranges || ranges->front() <= 0)
        return;
      if (isSmallMap(outer, ranges->front())) {
        OpBuilder builder(outer);
        auto serial = affine::AffineForOp::create(
            builder, outer.getLoc(),
            outer.getLowerBoundsMap().getSingleConstantResult(),
            outer.getUpperBoundsMap().getSingleConstantResult());
        serial.getRegion().takeBody(outer.getRegion());
        outer.erase();
        return;
      }
      if (ranges->front() % threads == 0 ||
          !llvm::hasSingleElement(outer.getBody()->without_terminator()))
        return;
      // Keep the innermost loop available for vectorization. With invariant
      // bounds SCF canonicalization can place both IVs in one workshare.
      auto row = dyn_cast<affine::AffineForOp>(outer.getBody()->front());
      if (!row || !row.hasConstantBounds() || row.getStepAsInt() != 1 ||
          row.getNumResults() ||
          !llvm::any_of(*row.getBody(), [](Operation &op) {
            return isa<affine::AffineForOp>(op);
          }))
        return;
      // Only expand a nest when every worker can take an equal share.
      // Check divisibility without multiplying the trip counts.
      int64_t multiple =
          threads / std::gcd(ranges->front(), threads.getValue());
      auto count = row.getStaticTripCount();
      if (!count || count->isZero() || count->urem(multiple) ||
          !affine::isLoopParallel(row))
        return;
      (void)affine::affineParallelize(row);
    });
  }
};
} // namespace

namespace mlir::buddy {
void registerBalanceParallelLoopsPass() {
  PassRegistration<BalanceParallelLoopsPass>();
}
} // namespace mlir::buddy

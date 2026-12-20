//===- ElideWorkshareBarrier.cpp - Terminal OpenMP worksharing loops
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

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {
class ElideWorkshareBarrierPass
    : public PassWrapper<ElideWorkshareBarrierPass,
                         OperationPass<func::FuncOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ElideWorkshareBarrierPass)
  StringRef getArgument() const final { return "elide-omp-workshare-barrier"; }
  StringRef getDescription() const final {
    return "Use the parallel region join for a final worksharing loop";
  }

  void runOnOperation() override {
    getOperation().walk([](omp::ParallelOp parallel) {
      // Only handle the simple wrapper emitted by SCFToOpenMP. With no
      // private cleanup, reductions, or intervening work, the implicit
      // barrier at the end of the parallel region already joins the team.
      if (!parallel.getRegion().hasOneBlock() ||
          !parallel.getPrivateVars().empty() ||
          !parallel.getReductionVars().empty())
        return;
      Block &body = parallel.getRegion().front();
      if (!llvm::hasSingleElement(body.without_terminator()))
        return;
      auto loop = dyn_cast<omp::WsloopOp>(body.front());
      if (!loop || loop.getNowait() || loop->getNumOperands() ||
          !isa<omp::LoopNestOp>(loop.getRegion().front().front()))
        return;
      loop.setNowait(true);
    });
  }
};
} // namespace

namespace mlir::buddy {
void registerElideWorkshareBarrierPass() {
  PassRegistration<ElideWorkshareBarrierPass>();
}
} // namespace mlir::buddy

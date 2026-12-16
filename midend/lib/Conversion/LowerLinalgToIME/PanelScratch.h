//===- PanelScratch.h - Worker-local IME storage -----------------*- C++
//-*-===//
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

#ifndef BUDDY_CONVERSION_LOWERLINALGTOIME_PANELSCRATCH_H
#define BUDDY_CONVERSION_LOWERLINALGTOIME_PANELSCRATCH_H

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::ime_detail {
// Each of the eight logical workers gets a disjoint, borrowed TCM slot.
// The runtime returns a zero-length view if the pair cannot fit both slots.
// Neither the TCM nor the original weights are owned by the generated loop.
inline Value getPanelScratch(OpBuilder &rewriter, Location loc, ModuleOp module,
                             Value worker, Value elements) {
  StringRef name = "buddy_spacemit_tcm_worker_panel";
  auto type = MemRefType::get({ShapedType::kDynamic}, rewriter.getF16Type());
  if (!module.lookupSymbol<func::FuncOp>(name)) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(module.getBody());
    Type idx = rewriter.getIndexType();
    auto fn = func::FuncOp::create(
        rewriter, loc, name, rewriter.getFunctionType({idx, idx}, {type}));
    fn.setPrivate();
    // The runtime returns a memref through the C interface descriptor.
    fn->setAttr("llvm.emit_c_interface", rewriter.getUnitAttr());
  }
  return func::CallOp::create(rewriter, loc, name, TypeRange{type},
                              ValueRange{worker, elements})
      .getResult(0);
}

} // namespace mlir::ime_detail
#endif

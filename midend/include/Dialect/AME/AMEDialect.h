//====- AMEDialect.h - MLIR Dialect for RISC-V AME extension --------------===//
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

#ifndef AME_AMEDIALECT_H
#define AME_AMEDIALECT_H

#include "mlir/IR/Dialect.h"
#include "mlir/IR/Operation.h"

#include "AME/AMEDialect.h.inc"

namespace buddy::ame {

/// Returns true if `type` is the ZTT target-extension type called `name` and
/// its parameters are accepted by LLVM for at least one XAME profile.
bool isValidZTTType(mlir::Type type, llvm::StringRef name);

/// Checks the operand and result types of mcolgather.ew and mrowgather.ew. Also
/// used for the `ame.intr` forms, whose types are not constrained by ODS.
llvm::LogicalResult verifyGatherTypes(mlir::Operation *op);

} // namespace buddy::ame

#endif // AME_AMEDIALECT_H

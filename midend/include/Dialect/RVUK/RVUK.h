//===- RVUK.h - RVUK dialect declarations ---------------------------------===//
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
// Declares the RVUK dialect, its GEMM operation, and its lowering passes.
//
//===----------------------------------------------------------------------===//

#pragma once
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "RVUK/RVUKDialect.h.inc"
#include "RVUK/RVUKEnums.h.inc"
#define GET_ATTRDEF_CLASSES
#include "RVUK/RVUKAttrs.h.inc"
#define GET_OP_CLASSES
#include "RVUK/RVUK.h.inc"

namespace buddy::rvuk {
using GemmOp = RVUKGemmOp;
void registerGemmPasses();
} // namespace buddy::rvuk

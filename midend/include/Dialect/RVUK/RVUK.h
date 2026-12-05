// SPDX-License-Identifier: Apache-2.0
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

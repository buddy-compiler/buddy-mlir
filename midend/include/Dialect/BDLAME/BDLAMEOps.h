//===- BDLAMEOps.h - BDLAME operation declarations ------------*- C++ -*-===//
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BDLAME_BDLAMEOPS_H
#define BDLAME_BDLAMEOPS_H

#include "Dialect/BDLAME/BDLAMEDialect.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"

#define GET_OP_CLASSES
#include "BDLAME/BDLAME.h.inc"

#endif // BDLAME_BDLAMEOPS_H

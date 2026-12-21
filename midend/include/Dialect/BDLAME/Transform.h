//===- Transform.h - BDLAME dialect transformations -----------*- C++ -*-===//
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BDLAME_TRANSFORM_H
#define BDLAME_TRANSFORM_H

#include "mlir/Pass/Pass.h"

namespace buddy::bdlame {
std::unique_ptr<mlir::Pass> createLegalizeForLLVMExportPass();
} // namespace buddy::bdlame

namespace mlir::buddy {
void registerLowerBDLAMEPass();
} // namespace mlir::buddy

#endif // BDLAME_TRANSFORM_H

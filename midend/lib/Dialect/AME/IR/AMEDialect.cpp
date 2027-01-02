//====- AMEDialect.cpp - MLIR AME dialect implementation ------------------===//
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

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"

#include "Dialect/AME/AMEDialect.h"
#include "Dialect/AME/AMEOps.h"

#include "llvm/Support/MathExtras.h"
#include "llvm/Support/RISCVXAME.h"

using namespace mlir;
using namespace buddy::ame;

#include "AME/AMEDialect.cpp.inc"

#define GET_OP_CLASSES
#include "AME/AME.cpp.inc"

// Keep these rules in sync with the ZTT checks in llvm/lib/IR/Type.cpp. LLVM
// only reports them while the module is being translated.
bool ::buddy::ame::isValidZTTType(Type type, StringRef name) {
  auto ztt = llvm::dyn_cast<LLVM::LLVMTargetExtType>(type);
  if (!ztt || ztt.getExtTypeName() != name)
    return false;

  ArrayRef<Type> typeParams = ztt.getTypeParams();
  ArrayRef<unsigned> intParams = ztt.getIntParams();
  if (typeParams.size() != 1 || intParams.size() < 2 || intParams.size() > 3)
    return false;

  unsigned side = intParams[0];
  if ((side != 4 && side != 8) || intParams[1] != side)
    return false;

  Type element = typeParams[0];
  if (!llvm::isa<IntegerType, Float16Type, BFloat16Type, Float32Type,
                 Float64Type>(element))
    return false;
  const auto profile = llvm::RISCV::getXAMEProfile(/*Gem5=*/side == 4);
  unsigned width = element.getIntOrFloatBitWidth();
  if (!llvm::isPowerOf2_32(width) || width > profile.MaxElementBits)
    return false;

  bool isAcc = name == "riscv.ztt.acc";
  unsigned pack = std::max(1U, profile.UnitBits / width);
  unsigned minSquares = isAcc ? 1U : pack;
  unsigned squares = intParams.size() == 3 ? intParams[2] : minSquares;
  if (!llvm::isPowerOf2_32(squares) || squares < minSquares ||
      (isAcc && squares != 1 && squares != pack))
    return false;
  uint64_t registers =
      isAcc ? std::max(squares, pack)
            : llvm::divideCeil(uint64_t(squares) * width, profile.UnitBits);
  return registers <= (isAcc ? profile.AccRegisters : profile.MRegisters);
}

void AMEDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "AME/AME.cpp.inc"
      >();
}

/// LLVM returns zip/unzip pairs as a literal struct. The intrinsic overload
/// requires both fields and both sources to have exactly the same matrix type.
static LogicalResult verifyMatrixPair(Operation *op) {
  auto result = llvm::cast<LLVM::LLVMStructType>(op->getResult(0).getType());
  if (result.isIdentified() || result.isOpaque() || result.isPacked() ||
      result.getBody().size() != 2 ||
      result.getBody()[0] != op->getOperand(0).getType() ||
      result.getBody()[1] != op->getOperand(0).getType() ||
      op->getOperand(1).getType() != op->getOperand(0).getType())
    return op->emitOpError("requires a literal, unpacked two-matrix result "
                           "matching both operands");
  return success();
}

// Gathers read one square of data and one square of integer indices.
LogicalResult buddy::ame::verifyGatherTypes(Operation *op) {
  for (Type type : op->getOperandTypes())
    if (!isValidZTTType(type, "riscv.ztt.matrix"))
      return op->emitOpError("requires valid AME matrix operands");
  if (op->getOperand(0).getType() != op->getOperand(1).getType())
    return op->emitOpError("requires the data source and destination to have "
                           "the same type");
  if (op->getNumResults() != 1 ||
      op->getResult(0).getType() != op->getOperand(0).getType())
    return op->emitOpError("requires the result and destination to have the "
                           "same type");

  auto data = llvm::cast<LLVM::LLVMTargetExtType>(op->getOperand(1).getType());
  auto index = llvm::cast<LLVM::LLVMTargetExtType>(op->getOperand(2).getType());
  if (!llvm::isa<IntegerType>(index.getTypeParams()[0]))
    return op->emitOpError("requires an integer index matrix");
  if (data.getIntParams()[0] != index.getIntParams()[0])
    return op->emitOpError("requires data and index matrices of the same "
                           "shape");

  auto isSingleSquare = [](LLVM::LLVMTargetExtType type) {
    ArrayRef<unsigned> params = type.getIntParams();
    return type.getTypeParams()[0].getIntOrFloatBitWidth() >=
               llvm::RISCV::XAMEProfile::UnitBits &&
           (params.size() == 2 || params[2] == 1);
  };
  if (!isSingleSquare(data) || !isSingleSquare(index))
    return op->emitOpError("requires data and index matrices that each hold "
                           "one unpacked square");
  return success();
}

LogicalResult McolgatherEwOp::verify() { return verifyGatherTypes(*this); }
LogicalResult MrowgatherEwOp::verify() { return verifyGatherTypes(*this); }

LogicalResult McolunzipEwOp::verify() { return verifyMatrixPair(*this); }
LogicalResult McolzipEwOp::verify() { return verifyMatrixPair(*this); }
LogicalResult MrowunzipEwOp::verify() { return verifyMatrixPair(*this); }
LogicalResult MrowzipEwOp::verify() { return verifyMatrixPair(*this); }

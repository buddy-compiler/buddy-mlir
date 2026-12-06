//===- RVUK.cpp - RVUK dialect implementation -----------------------------===//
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
// Registers the RVUK operations and attributes and implements the GEMM
// bufferization and memory effects interfaces.
//
//===----------------------------------------------------------------------===//

#include "RVUK/RVUK.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::bufferization;
using namespace buddy::rvuk;
#include "RVUK/RVUKDialect.cpp.inc"
#include "RVUK/RVUKEnums.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "RVUK/RVUKAttrs.cpp.inc"
#define GET_OP_CLASSES
#include "RVUK/RVUK.cpp.inc"

void RVUKDialect::initialize() {
  addAttributes<GemmNumericsAttr, GemmBiasAxisAttr, GemmModeAttr>();
  addOperations<GemmOp>();
}

static ShapedType logicalFloatingGemmInput(RVUKGemmOp, Type type, bool, bool,
                                           bool) {
  return cast<ShapedType>(type);
}
#include "RVUK/FloatingGemmVerifier.cpp.inc"

MutableOperandRange GemmOp::getDpsInitsMutable() {
  return MutableOperandRange(getOperation(), 2, 1);
}
bool GemmOp::bufferizesToMemoryRead(OpOperand &operand, const AnalysisState &) {
  return operand.getOperandNumber() != 2;
}
bool GemmOp::bufferizesToMemoryWrite(OpOperand &operand,
                                     const AnalysisState &) {
  return operand.getOperandNumber() == 2;
}
bool GemmOp::bufferizesToElementwiseAccess(const AnalysisState &,
                                           ArrayRef<OpOperand *> operands) {
  return getC() && llvm::all_of(operands, [](OpOperand *operand) {
           return operand->getOperandNumber() == 2 ||
                  operand->getOperandNumber() == 3;
         });
}
AliasingValueList GemmOp::getAliasingValues(OpOperand &operand,
                                            const AnalysisState &) {
  if (getResult() && operand.getOperandNumber() == 2)
    return {{getResult(), BufferRelation::Equivalent}};
  return {};
}
LogicalResult GemmOp::resolveConflicts(RewriterBase &rewriter,
                                       const AnalysisState &analysis,
                                       const BufferizationState &state) {
  return cast<BufferizableOpInterface>(getOperation())
      .resolveTensorOpOperandConflicts(rewriter, analysis, state);
}
LogicalResult GemmOp::bufferize(RewriterBase &rewriter,
                                const BufferizationOptions &options,
                                BufferizationState &state) {
  if (!getResult())
    return success();
  SmallVector<Value> buffers;
  for (Value value : getOperands()) {
    if (!isa<TensorType>(value.getType())) {
      buffers.push_back(value);
      continue;
    }
    auto buffer = getBuffer(rewriter, value, options, state);
    if (failed(buffer))
      return failure();
    buffers.push_back(*buffer);
  }
  rewriter.setInsertionPoint(*this);
  OperationState target(getLoc(), getOperationName(), buffers, TypeRange{},
                        (*this)->getAttrs());
  rewriter.create(target);
  replaceOpWithBufferizedValues(rewriter, *this, ValueRange{buffers[2]});
  return success();
}
void GemmOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  if (getResult())
    return;
  for (OpOperand &operand : getOperation()->getOpOperands()) {
    if (operand.getOperandNumber() == 2)
      effects.emplace_back(MemoryEffects::Write::get(), &operand);
    else if (isa<MemRefType>(operand.get().getType()))
      effects.emplace_back(MemoryEffects::Read::get(), &operand);
  }
}

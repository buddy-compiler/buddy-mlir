//====- VerifyDescriptors.cpp - Check AME types and descriptors ----------===//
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
// An AME register is only usable once its datatype descriptor describes the
// elements it holds. This file follows matrices, accumulators and descriptor
// integers through a module and reports values that break this rule.
//
//===----------------------------------------------------------------------===//

#include "Dialect/AME/AMEDialect.h"
#include "Dialect/AME/Transform.h"
#include "mlir/Analysis/DataFlow/ConstantPropagationAnalysis.h"
#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Analysis/DataFlow/SparseAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"

using namespace mlir;
using namespace buddy::ame;

namespace {

//===----------------------------------------------------------------------===//
// Operation properties
//===----------------------------------------------------------------------===//

bool isAMEOp(Operation *op) {
  return isa_and_nonnull<AMEDialect>(op->getDialect());
}

/// `ame.<mnemonic>` and `ame.intr.<mnemonic>` select the same instruction.
StringRef getMnemonic(Operation *op) {
  StringRef mnemonic = op->getName().stripDialect();
  mnemonic.consume_front("intr.");
  return mnemonic;
}

bool setsDescriptor(Operation *op) {
  StringRef mnemonic = getMnemonic(op);
  return mnemonic == "msettyp" || mnemonic == "asettyp";
}

/// Descriptor accesses and raw register transfers work on a register whose
/// descriptor was never set.
bool allowsUnsetDescriptor(Operation *op) {
  StringRef mnemonic = getMnemonic(op);
  return setsDescriptor(op) || mnemonic == "mgettyp" || mnemonic == "agettyp" ||
         mnemonic == "mls.1r" || mnemonic == "mss.1r" ||
         mnemonic.starts_with("mmove");
}

bool isZTTType(Type type) {
  return isValidZTTType(type, "riscv.ztt.matrix") ||
         isValidZTTType(type, "riscv.ztt.acc");
}

//===----------------------------------------------------------------------===//
// Descriptor state
//===----------------------------------------------------------------------===//

/// What is known about one value, joined over the paths that reach it.
struct ValueInfo {
  /// Give up on listing constants beyond this number.
  static constexpr unsigned maxConstants = 8;

  /// Undefined on some path. A matrix or accumulator has no descriptor then.
  bool undefined = false;
  /// Defined on some path, but nothing more is known.
  bool defined = false;
  /// Too many constants to list. Implies `defined`.
  bool overflow = false;
  /// Possible integer values, sorted and zero-extended.
  SmallVector<uint64_t, 2> constants;
  /// Function arguments, with the struct field, whose value from a caller
  /// outside the module may reach this value. Sorted.
  SmallVector<std::pair<Value, unsigned>, 1> externalArgs;

  static ValueInfo getUndefined() {
    ValueInfo info;
    info.undefined = true;
    return info;
  }
  static ValueInfo getDefined() {
    ValueInfo info;
    info.defined = true;
    return info;
  }
  static ValueInfo getExternal(Value argument, unsigned field) {
    ValueInfo info;
    info.externalArgs.emplace_back(argument, field);
    return info;
  }

  void addConstant(uint64_t value) {
    if (overflow)
      return;
    auto *it = llvm::lower_bound(constants, value);
    if (it != constants.end() && *it == value)
      return;
    constants.insert(it, value);
    if (constants.size() > maxConstants) {
      constants.clear();
      overflow = defined = true;
    }
  }

  void addExternalArgs(const ValueInfo &other) {
    for (const auto &source : other.externalArgs) {
      auto *it = llvm::lower_bound(externalArgs, source, isBefore);
      if (it == externalArgs.end() || *it != source)
        externalArgs.insert(it, source);
    }
  }

  void join(const ValueInfo &other) {
    undefined |= other.undefined;
    defined |= other.defined;
    addExternalArgs(other);
    if (other.overflow) {
      constants.clear();
      overflow = true;
    }
    for (uint64_t value : other.constants)
      addConstant(value);
  }

  /// Something other than an unknown external caller provides this value.
  bool isVisible() const { return undefined || defined || !constants.empty(); }

  /// No path has reached this value yet.
  bool isUnreached() const { return !isVisible() && externalArgs.empty(); }

  bool operator==(const ValueInfo &other) const {
    return undefined == other.undefined && defined == other.defined &&
           overflow == other.overflow && constants == other.constants &&
           externalArgs == other.externalArgs;
  }

private:
  static bool isBefore(const std::pair<Value, unsigned> &lhs,
                       const std::pair<Value, unsigned> &rhs) {
    return std::make_pair(lhs.first.getAsOpaquePointer(), lhs.second) <
           std::make_pair(rhs.first.getAsOpaquePointer(), rhs.second);
  }
};

/// One entry for each field of an LLVM struct, and one entry for other types.
/// Structs carry the results of functions that return several matrices.
struct DescriptorState {
  SmallVector<ValueInfo, 1> fields;

  static DescriptorState get(Type type, const ValueInfo &info) {
    size_t size = 1;
    if (auto structType = dyn_cast<LLVM::LLVMStructType>(type))
      if (!structType.isOpaque())
        size = structType.getBody().size();
    DescriptorState state;
    state.fields.assign(size, info);
    return state;
  }

  ValueInfo getField(size_t index) const {
    return index < fields.size() ? fields[index] : ValueInfo();
  }

  static DescriptorState join(const DescriptorState &lhs,
                              const DescriptorState &rhs) {
    DescriptorState state = lhs;
    if (state.fields.size() < rhs.fields.size())
      state.fields.resize(rhs.fields.size());
    for (auto [field, other] : llvm::zip(state.fields, rhs.fields))
      field.join(other);
    return state;
  }

  bool operator==(const DescriptorState &other) const {
    return fields == other.fields;
  }

  void print(raw_ostream &os) const {
    llvm::interleaveComma(fields, os, [&](const ValueInfo &info) {
      os << "{undefined=" << info.undefined << " defined=" << info.defined
         << " external=" << info.externalArgs.size() << " constants=[";
      llvm::interleaveComma(info.constants, os);
      os << "]}";
    });
  }
};

struct DescriptorLattice : public dataflow::Lattice<DescriptorState> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DescriptorLattice)
  using Lattice::Lattice;
};

//===----------------------------------------------------------------------===//
// Data-flow analysis
//===----------------------------------------------------------------------===//

/// Evaluate the integer operations commonly used to assemble a descriptor.
std::optional<APInt> evaluate(Operation *op, ArrayRef<APInt> operands) {
  unsigned width = op->getResult(0).getType().getIntOrFloatBitWidth();
  if (operands.size() == 1) {
    const APInt &value = operands[0];
    if (isa<arith::ExtUIOp, LLVM::ZExtOp>(op))
      return value.zext(width);
    if (isa<arith::ExtSIOp, LLVM::SExtOp>(op))
      return value.sext(width);
    if (isa<arith::TruncIOp, LLVM::TruncOp>(op))
      return value.trunc(width);
    return std::nullopt;
  }
  if (operands.size() != 2)
    return std::nullopt;

  const APInt &lhs = operands[0], &rhs = operands[1];
  if (isa<arith::AddIOp, LLVM::AddOp>(op))
    return lhs + rhs;
  if (isa<arith::SubIOp, LLVM::SubOp>(op))
    return lhs - rhs;
  if (isa<arith::MulIOp, LLVM::MulOp>(op))
    return lhs * rhs;
  if (isa<arith::OrIOp, LLVM::OrOp>(op))
    return lhs | rhs;
  if (isa<arith::AndIOp, LLVM::AndOp>(op))
    return lhs & rhs;
  if (isa<arith::XOrIOp, LLVM::XOrOp>(op))
    return lhs ^ rhs;
  if (rhs.uge(width))
    return std::nullopt;
  if (isa<arith::ShLIOp, LLVM::ShlOp>(op))
    return lhs.shl(rhs);
  if (isa<arith::ShRUIOp, LLVM::LShrOp>(op))
    return lhs.lshr(rhs);
  return std::nullopt;
}

class DescriptorAnalysis
    : public dataflow::SparseForwardDataFlowAnalysis<DescriptorLattice> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DescriptorAnalysis)
  using SparseForwardDataFlowAnalysis::SparseForwardDataFlowAnalysis;

  LogicalResult visitOperation(Operation *op,
                               ArrayRef<const DescriptorLattice *> operands,
                               ArrayRef<DescriptorLattice *> results) override {
    if (isa<LLVM::UndefOp, LLVM::PoisonOp, ub::PoisonOp>(op)) {
      update(results[0], ValueInfo::getUndefined());
      return success();
    }
    if (isAMEOp(op)) {
      // An instruction updates its destination register, which keeps its
      // descriptor. Only msettyp and asettyp change it.
      if (!setsDescriptor(op) && op->getNumOperands() != 0 &&
          op->getResult(0).getType() == op->getOperand(0).getType() &&
          isa<LLVM::LLVMTargetExtType>(op->getResult(0).getType()))
        update(results[0], operands[0]->getValue());
      else
        setAllDefined(results);
      return success();
    }
    if (auto select = dyn_cast<SelectLikeOpInterface>(op)) {
      visitSelect(select, results[0]);
      return success();
    }
    if (auto insert = dyn_cast<LLVM::InsertValueOp>(op)) {
      visitInsert(insert, results[0]);
      return success();
    }
    if (auto extract = dyn_cast<LLVM::ExtractValueOp>(op)) {
      ArrayRef<int64_t> position = extract.getPosition();
      if (position.size() == 1 &&
          isa<LLVM::LLVMStructType>(extract.getContainer().getType()) &&
          !isa<LLVM::LLVMStructType>(extract.getType()))
        update(results[0], operands[0]->getValue().getField(position[0]));
      else
        setAllDefined(results);
      return success();
    }
    if (isa<LLVM::FreezeOp>(op) ||
        (isa<UnrealizedConversionCastOp>(op) && op->getNumOperands() == 1 &&
         op->getNumResults() == 1 &&
         op->getOperand(0).getType() == op->getResult(0).getType())) {
      update(results[0], operands[0]->getValue());
      return success();
    }
    if (op->getNumResults() == 1 && isa<IntegerType>(op->getResultTypes()[0])) {
      visitInteger(op, operands, results[0]);
      return success();
    }
    setAllDefined(results);
    return success();
  }

  void setToEntryState(DescriptorLattice *lattice) override {
    update(lattice, ValueInfo::getDefined());
  }

protected:
  /// Also follow the visible calls of a function that can be called from
  /// elsewhere. Every llvm.func is public unless marked otherwise.
  void visitCallableOperation(
      CallableOpInterface callable,
      ArrayRef<dataflow::AbstractSparseLattice *> arguments) override {
    ProgramPoint *entry =
        getProgramPointBefore(&callable.getCallableRegion()->front());
    const auto *callers = getOrCreateFor<dataflow::PredecessorState>(
        entry, getProgramPointAfter(callable));
    for (Operation *caller : callers->getKnownPredecessors())
      for (auto [operand, argument] :
           llvm::zip(cast<CallOpInterface>(caller).getArgOperands(), arguments))
        join(argument, *getLatticeElementFor(entry, operand));
    if (!callers->allPredecessorsKnown())
      for (dataflow::AbstractSparseLattice *argument : arguments) {
        auto *lattice = static_cast<DescriptorLattice *>(argument);
        Value value = lattice->getAnchor();
        DescriptorState state =
            DescriptorState::get(value.getType(), ValueInfo());
        for (auto [index, field] : llvm::enumerate(state.fields))
          field = ValueInfo::getExternal(value, index);
        update(lattice, state);
      }
  }

private:
  void update(DescriptorLattice *lattice, const DescriptorState &state) {
    propagateIfChanged(lattice, lattice->join(state));
  }
  void update(DescriptorLattice *lattice, const ValueInfo &info) {
    update(lattice, DescriptorState::get(lattice->getAnchor().getType(), info));
  }
  void setAllDefined(ArrayRef<DescriptorLattice *> lattices) {
    for (DescriptorLattice *lattice : lattices)
      update(lattice, ValueInfo::getDefined());
  }
  const DescriptorState &getState(Operation *user, Value value) {
    return static_cast<const DescriptorLattice *>(
               getLatticeElementFor(getProgramPointAfter(user), value))
        ->getValue();
  }

  void visitSelect(SelectLikeOpInterface select, DescriptorLattice *result) {
    ValueInfo condition = getState(select, select.getCondition()).getField(0);
    if (condition.isUnreached())
      return;
    bool isKnown = !condition.undefined && !condition.defined &&
                   condition.externalArgs.empty() &&
                   condition.constants.size() == 1;
    if (!isKnown || condition.constants[0] != 0)
      update(result, getState(select, select.getTrueValue()));
    if (!isKnown || condition.constants[0] == 0)
      update(result, getState(select, select.getFalseValue()));
  }

  void visitInsert(LLVM::InsertValueOp insert, DescriptorLattice *result) {
    DescriptorState state = getState(insert, insert.getContainer());
    const DescriptorState &value = getState(insert, insert.getValue());
    if (state.fields.empty() || value.fields.empty())
      return;
    ArrayRef<int64_t> position = insert.getPosition();
    if (isa<LLVM::LLVMStructType>(insert.getContainer().getType()))
      state.fields[position[0]] =
          position.size() == 1 && value.fields.size() == 1
              ? value.fields[0]
              : ValueInfo::getDefined();
    else
      state = DescriptorState::get(insert.getType(), ValueInfo::getDefined());
    update(result, state);
  }

  void visitInteger(Operation *op, ArrayRef<const DescriptorLattice *> operands,
                    DescriptorLattice *result) {
    // Reuse constant propagation where it finds a single value.
    const auto *constant =
        getOrCreateFor<dataflow::Lattice<dataflow::ConstantValue>>(
            getProgramPointAfter(op), op->getResult(0));
    if (constant->getValue().isUninitialized())
      return;
    if (Attribute value = constant->getValue().getConstantValue()) {
      ValueInfo info;
      if (auto integer = dyn_cast<IntegerAttr>(value);
          integer && integer.getValue().getActiveBits() <= 64)
        info.addConstant(integer.getValue().getZExtValue());
      else
        info.defined = true;
      return update(result, info);
    }

    // Otherwise evaluate every combination of the possible operand values.
    // This also covers LLVM dialect arithmetic, which has no folders.
    ValueInfo info;
    SmallVector<SmallVector<APInt>> combinations(1);
    for (auto [operand, lattice] : llvm::zip(op->getOperands(), operands)) {
      ValueInfo value = lattice->getValue().getField(0);
      if (value.isUnreached())
        return;
      auto type = dyn_cast<IntegerType>(operand.getType());
      if (!type || type.getWidth() > 64)
        return update(result, ValueInfo::getDefined());
      info.defined |= value.defined || value.undefined;
      info.addExternalArgs(value);
      SmallVector<SmallVector<APInt>> extended;
      for (const SmallVector<APInt> &combination : combinations)
        for (uint64_t constant : value.constants) {
          extended.push_back(combination);
          extended.back().push_back(APInt(type.getWidth(), constant));
        }
      combinations = std::move(extended);
    }
    for (const SmallVector<APInt> &combination : combinations) {
      std::optional<APInt> value = evaluate(op, combination);
      if (!value || value->getActiveBits() > 64)
        return update(result, ValueInfo::getDefined());
      info.addConstant(value->getZExtValue());
    }
    update(result, info);
  }
};

//===----------------------------------------------------------------------===//
// Checks
//===----------------------------------------------------------------------===//

/// Describe why `value` cannot be the descriptor of `element` values. Returns
/// an empty string if it can. The encoding is defined by ZTT v0.6.
std::string getDescriptorProblem(uint64_t value, Type element) {
  std::string message;
  llvm::raw_string_ostream os(message);
  // The instruction reads the low 32 bits.
  uint32_t descriptor = static_cast<uint32_t>(value);
  if (descriptor == 0) {
    os << "sets a zero datatype descriptor, which leaves the register "
          "uninitialized";
    return message;
  }
  unsigned width = element.getIntOrFloatBitWidth();
  unsigned descriptorWidth = descriptor & 0xff;
  if (descriptorWidth != width) {
    os << "sets a " << descriptorWidth
       << "-bit datatype descriptor for a type with " << width
       << "-bit elements";
    return message;
  }
  // Only the size of a custom datatype has a known encoding.
  if (descriptor >> 31)
    return message;

  auto floatType = dyn_cast<FloatType>(element);
  bool isFloat = (descriptor >> 8) & 1;
  // ZTT types have no 8-bit float element, so i8 also stands for OCP FP8.
  if (isFloat != bool(floatType) && !(isFloat && width == 8)) {
    os << "sets " << (isFloat ? "a floating-point" : "an integer")
       << " datatype descriptor for a type with '" << element << "' elements";
    return message;
  }
  if (descriptor & (isFloat ? 0x000ffe00u : 0x07fffe00u)) {
    os << "sets a datatype descriptor with reserved bits";
    return message;
  }
  if (floatType) {
    unsigned exponent = (descriptor >> 26) & 0x1f;
    // The significand width includes the implicit bit, which stands for the
    // sign bit here.
    unsigned expected = width - floatType.getFPMantissaWidth();
    if (exponent != expected)
      os << "sets a datatype descriptor with a " << exponent
         << "-bit exponent for a type with '" << element << "' elements";
  }
  return message;
}

/// Report an error if the problem occurs on every visible path.
LogicalResult report(Operation *op, bool everyPath, const Twine &message) {
  if (everyPath)
    return op->emitOpError(message);
  op->emitWarning() << "'" << op->getName()
                    << "' op may be wrong on some paths: " << message;
  return success();
}

LogicalResult checkSetDescriptor(Operation *op, const ValueInfo &descriptor) {
  Type element = cast<LLVM::LLVMTargetExtType>(op->getResult(0).getType())
                     .getTypeParams()[0];
  std::string problem;
  bool everyPath = !descriptor.defined;
  if (descriptor.undefined)
    problem = "sets an undefined datatype descriptor";
  for (uint64_t value : descriptor.constants) {
    std::string current = getDescriptorProblem(value, element);
    everyPath &= !current.empty();
    if (problem.empty())
      problem = current;
  }
  if (problem.empty())
    return success();
  return report(op, everyPath, problem);
}

LogicalResult checkOperand(Operation *op, OpOperand &operand,
                           const ValueInfo &info) {
  if (!info.undefined)
    return success();
  // The operation that produced this value was already reported.
  Operation *producer = operand.get().getDefiningOp();
  if (producer && isAMEOp(producer) && !allowsUnsetDescriptor(producer))
    return success();
  return report(op, !info.defined,
                "operand #" + Twine(operand.getOperandNumber()) +
                    " has no datatype descriptor; set one with ame.msettyp or "
                    "ame.asettyp first");
}

} // namespace

LogicalResult buddy::ame::verifyZTTTypes(Operation *root) {
  Type invalid;
  AttrTypeWalker walker;
  walker.addWalk([&](LLVM::LLVMTargetExtType type) {
    StringRef name = type.getExtTypeName();
    if ((name == "riscv.ztt.matrix" || name == "riscv.ztt.acc") &&
        !isValidZTTType(type, name)) {
      invalid = type;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });

  WalkResult result = root->walk([&](Operation *op) {
    auto check = [&](auto value) {
      return walker.walk(value).wasInterrupted();
    };
    bool isInvalid = check(op->getAttrDictionary()) ||
                     llvm::any_of(op->getResultTypes(), check);
    for (Region &region : op->getRegions())
      for (Block &block : region)
        isInvalid = isInvalid || llvm::any_of(block.getArgumentTypes(), check);
    if (!isInvalid)
      return WalkResult::advance();
    op->emitOpError("uses ")
        << invalid
        << ", which is not a valid AME type; a 4x4 or 8x8 shape and a "
           "supported element type are required";
    return WalkResult::interrupt();
  });
  return failure(result.wasInterrupted());
}

LogicalResult buddy::ame::verifyDescriptors(Operation *root) {
  // Leave modules without AME operations alone, they can be very large.
  if (!root->walk([](Operation *op) {
             return isAMEOp(op) ? WalkResult::interrupt()
                                : WalkResult::advance();
           })
           .wasInterrupted())
    return success();

  DataFlowSolver solver;
  solver.load<dataflow::DeadCodeAnalysis>();
  solver.load<dataflow::SparseConstantPropagation>();
  solver.load<DescriptorAnalysis>();
  if (failed(solver.initializeAndRun(root)))
    return root->emitError("failed to analyze AME datatype descriptors");

  auto getInfo = [&](Value value) {
    const auto *lattice = solver.lookupState<DescriptorLattice>(value);
    ValueInfo info = lattice ? lattice->getValue().getField(0) : ValueInfo();
    // An argument that no visible call provides may hold anything, so a path
    // that carries it may be valid. Otherwise only the visible calls count.
    for (auto [argument, field] : info.externalArgs) {
      const auto *source = solver.lookupState<DescriptorLattice>(argument);
      if (!source || !source->getValue().getField(field).isVisible())
        info.defined = true;
    }
    return info;
  };

  bool valid = true;
  root->walk([&](Operation *op) {
    if (!isAMEOp(op))
      return;
    StringRef mnemonic = getMnemonic(op);
    if ((mnemonic == "mcolgather.ew" || mnemonic == "mrowgather.ew") &&
        failed(verifyGatherTypes(op))) {
      valid = false;
      return;
    }

    // Code that never runs cannot use a bad register.
    if (Block *block = op->getBlock()) {
      const auto *executable = solver.lookupState<dataflow::Executable>(
          solver.getProgramPointBefore(block));
      if (!executable || !executable->isLive())
        return;
    }
    if (setsDescriptor(op)) {
      if (isZTTType(op->getResult(0).getType()) &&
          failed(checkSetDescriptor(op, getInfo(op->getOperand(1)))))
        valid = false;
      return;
    }
    if (allowsUnsetDescriptor(op))
      return;
    for (OpOperand &operand : op->getOpOperands())
      if (isZTTType(operand.get().getType()) &&
          failed(checkOperand(op, operand, getInfo(operand.get())))) {
        valid = false;
        return;
      }
  });
  return success(valid);
}

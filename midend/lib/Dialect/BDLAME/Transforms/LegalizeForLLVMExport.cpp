//===- LegalizeForLLVMExport.cpp - Lower BDLAME to LLVM intrinsics --------===//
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

#include "Dialect/BDLAME/BDLAMEOps.h"
#include "Dialect/BDLAME/Transform.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/IR/Intrinsics.h"

using namespace mlir;
using namespace ::buddy::bdlame;

namespace {

class BDLAMEIntrinsicLowering : public ConversionPattern {
public:
  BDLAMEIntrinsicLowering(StringRef name, MLIRContext *context)
      : ConversionPattern(name, 1, context) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    // The operation mnemonic matches the base name of its LLVM intrinsic.
    StringRef mnemonic = op->getName().getStringRef();
    if (!mnemonic.consume_front("bdlame."))
      return failure();

    std::string name = ("llvm.riscv.bdlame." + mnemonic).str();
    llvm::Intrinsic::ID id = llvm::Intrinsic::lookupIntrinsicID(name);
    if (id == llvm::Intrinsic::not_intrinsic ||
        llvm::Intrinsic::getBaseName(id) != name)
      return op->emitOpError("has no matching LLVM intrinsic ") << name;

    // Both immediate forms take an i32 immarg before any SSA operands.
    IntegerAttr immediate =
        llvm::TypeSwitch<Operation *, IntegerAttr>(op)
            .Case<MsetgroupmodeiOp>([](auto op) { return op.getModeAttr(); })
            .Case<MinquireEventIDOp, MarriveEventIDOp, MclearEventIDOp,
                  MwfeEventIDOp>([](auto op) { return op.getEventIdAttr(); })
            .Default([](Operation *) { return IntegerAttr{}; });
    SmallVector<Value, 4> args;
    if (immediate)
      args.push_back(LLVM::ConstantOp::create(rewriter, op->getLoc(),
                                              immediate.getType(), immediate));
    args.append(operands.begin(), operands.end());

    // The dialect already uses LLVM-compatible types. LLVM IR export resolves
    // overloaded declarations from the operand and result types of the call.
    rewriter.replaceOpWithNewOp<LLVM::CallIntrinsicOp>(
        op, op->getResultTypes(), rewriter.getStringAttr(name), args,
        LLVM::FastmathFlagsAttr{});
    return success();
  }
};

struct LegalizeBDLAMEForLLVMExport
    : public PassWrapper<LegalizeBDLAMEForLLVMExport, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LegalizeBDLAMEForLLVMExport)

  StringRef getArgument() const final { return "lower-bdlame"; }
  StringRef getDescription() const final {
    return "Lower BDLAME Ztt v0.7 operations to LLVM intrinsic calls.";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<BDLAMEDialect, LLVM::LLVMDialect>();
  }

  void runOnOperation() override {
    MLIRContext &context = getContext();
    LLVMConversionTarget target(context);
    target.addIllegalDialect<BDLAMEDialect>();
    target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });

    RewritePatternSet patterns(&context);
    for (RegisteredOperationName name :
         context.getRegisteredOperationsByDialect(
             BDLAMEDialect::getDialectNamespace()))
      patterns.add<BDLAMEIntrinsicLowering>(name.getStringRef(), &context);

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

namespace buddy::bdlame {
std::unique_ptr<Pass> createLegalizeForLLVMExportPass() {
  return std::make_unique<LegalizeBDLAMEForLLVMExport>();
}
} // namespace buddy::bdlame

void mlir::buddy::registerLowerBDLAMEPass() {
  PassRegistration<LegalizeBDLAMEForLLVMExport>();
}

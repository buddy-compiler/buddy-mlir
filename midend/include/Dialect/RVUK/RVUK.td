// SPDX-License-Identifier: Apache-2.0
include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.td"

def RVUK_Dialect : Dialect {
  let name = "rvuk";
  let cppNamespace = "::buddy::rvuk";
  let summary = "Target-independent operations on matrix tiles";
  // Keep the shared GEMM attribute dictionary syntax.
  let useStrictPropertiesInAssemblyFormat = 0;
  let useDefaultAttributePrinterParser = 1;
}

include "FloatingGemmAttrs.td"
class RVUK_FloatingGemmBase<list<Trait> traits> : Op<RVUK_Dialect, "gemm", traits>;
defvar RVUK_AdditionalGemmInputs = !listsplat(AnyType, 0);
include "FloatingGemm.td"

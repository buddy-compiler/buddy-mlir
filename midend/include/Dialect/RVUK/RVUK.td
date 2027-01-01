//===- RVUK.td - RVUK dialect definition ----------------------------------===//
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
// Defines the RVUK dialect and its floating-point GEMM operation.
//
//===----------------------------------------------------------------------===//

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

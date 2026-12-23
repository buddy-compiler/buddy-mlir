//====---BDLAME.td - BDLAME dialect operation definitions --- tablegen ----===//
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
// This file defines the Attached Matrix Extension dialect for ZTT (BDL) v0.7.
//
//===----------------------------------------------------------------------===//

#ifndef BDLAME_DIALECT
#define BDLAME_DIALECT

include "mlir/Dialect/LLVMIR/LLVMOpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"

def BDLAME_Dialect : Dialect {
  let name = "bdlame";
  let cppNamespace = "::buddy::bdlame";
  let dependentDialects = ["::mlir::LLVM::LLVMDialect"];
  let summary = "BDL Attached Matrix Extension operations for Ztt v0.7";
  let description = [{
    BDLAME provides instruction-level SSA operations corresponding to the
    RISC-V XBDLAME intrinsics. Matrix (M), accumulator (Acc), matrix
    descriptor (Md), and accumulator descriptor (Ad) values use the
    parameterless LLVM target extension types `riscv.bdlame.matrix`,
    `riscv.bdlame.acc`, `riscv.bdlame.md`, and `riscv.bdlame.ad`.
    Element formats and tile dimensions are architectural state. Descriptor
    contents are represented as `i32` bit patterns.

    Memory operations take an address-space-zero LLVM pointer and an integer
    stride. Scalar register interfaces use `i8`, `i16`, `i32`, or `i64`;
    the target backend adapts these widths to XLEN. Event IDs and the immediate
    group mode are integer attributes.

    The `--lower-bdlame` pass converts these operations to
    `llvm.call_intrinsic` operations for LLVM IR export.
  }];
}

class BDLAME_RegisterType<string bank, string desc> : Type<
    And<[LLVM_AnyTargetExt.predicate,
         CPred<"::llvm::cast<::mlir::LLVM::LLVMTargetExtType>($_self)"
               ".getExtTypeName() == \"riscv.bdlame." # bank # "\"">,
         CPred<"::llvm::cast<::mlir::LLVM::LLVMTargetExtType>($_self)"
               ".getTypeParams().empty()">,
         CPred<"::llvm::cast<::mlir::LLVM::LLVMTargetExtType>($_self)"
               ".getIntParams().empty()">]>,
    desc>;

def BDLAME_Matrix : BDLAME_RegisterType<"matrix", "BDLAME matrix type">;
def BDLAME_Acc : BDLAME_RegisterType<"acc", "BDLAME accumulator type">;
def BDLAME_Md : BDLAME_RegisterType<"md", "BDLAME matrix descriptor type">;
def BDLAME_Ad : BDLAME_RegisterType<"ad", "BDLAME accumulator descriptor type">;
def BDLAME_Scalar : AnyTypeOf<[I8, I16, I32, I64]>;
def BDLAME_GroupMode : ConfinedAttr<I32Attr, [IntIsOneOf<[0, 2]>]>;
def BDLAME_EventID : ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<63>]>;

// All operations can observe or modify architectural state. Leave their memory
// effects conservative, including operations whose SSA results are unused.
class BDLAME_Op<string mnemonic, string desc, list<Trait> traits = []>
    : Op<BDLAME_Dialect, mnemonic, traits> {
  let summary = desc;
}

class BDLAME_DescriptorGet<string mnemonic, string description, Type descriptor>
    : BDLAME_Op<mnemonic, description> {
  let arguments = (ins descriptor:$descriptor);
  let results = (outs I32:$bits);
  let assemblyFormat =
      "$descriptor attr-dict `:` functional-type(operands, results)";
}

class BDLAME_DescriptorSet<string mnemonic, string description, Type descriptor>
    : BDLAME_Op<mnemonic, description> {
  let arguments = (ins I32:$bits);
  let results = (outs descriptor:$descriptor);
  let assemblyFormat =
      "$bits attr-dict `:` functional-type(operands, results)";
}

def BDLAME_MgettypOp :
    BDLAME_DescriptorGet<"mgettyp", "Read an Md descriptor", BDLAME_Md>;
def BDLAME_AgettypOp :
    BDLAME_DescriptorGet<"agettyp", "Read an Ad descriptor", BDLAME_Ad>;
def BDLAME_MsettypOp :
    BDLAME_DescriptorSet<"msettyp", "Program an Md descriptor", BDLAME_Md>;
def BDLAME_AsettypOp :
    BDLAME_DescriptorSet<"asettyp", "Program an Ad descriptor", BDLAME_Ad>;

class BDLAME_SetScalar<string mnemonic, string description>
    : BDLAME_Op<mnemonic, description, [AllTypesMatch<["value", "result"]>]> {
  let arguments = (ins BDLAME_Scalar:$value);
  let results = (outs BDLAME_Scalar:$result);
  let assemblyFormat =
      "$value attr-dict `:` functional-type(operands, results)";
}

def BDLAME_MsettilemOp : BDLAME_SetScalar<"msettilem", "Set tile dimension M">;
def BDLAME_MsettilekOp : BDLAME_SetScalar<"msettilek", "Set tile dimension K">;
def BDLAME_MsettilenOp : BDLAME_SetScalar<"msettilen", "Set tile dimension N">;
def BDLAME_MsetgroupmodeOp :
    BDLAME_SetScalar<"msetgroupmode", "Set cooperative group mode">;
def BDLAME_MsetgroupmodeiOp : BDLAME_Op<
    "msetgroupmodei", "Set cooperative group mode from an immediate"> {
  let arguments = (ins BDLAME_GroupMode:$mode);
  let results = (outs BDLAME_Scalar:$result);
  let assemblyFormat = "$mode attr-dict `:` type($result)";
}

def BDLAME_MconvEwOp :
    BDLAME_Op<"mconv.ew", "Widen the elements of an M value"> {
  let description = [{
    The result identifies the destination base register. Runtime descriptors
    determine the number of consecutive destination registers written.
  }];
  let arguments = (ins BDLAME_Matrix:$source);
  let results = (outs BDLAME_Matrix:$result);
  let assemblyFormat =
      "$source attr-dict `:` functional-type(operands, results)";
}

class BDLAME_Multiply<string mnemonic, string description>
    : BDLAME_Op<mnemonic, description, [AllTypesMatch<["lhs", "rhs"]>]> {
  let arguments = (ins BDLAME_Matrix:$lhs, BDLAME_Matrix:$rhs);
  let results = (outs BDLAME_Acc:$result);
  let assemblyFormat =
      "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
}

class BDLAME_MultiplyAccumulate<string mnemonic, string description>
    : BDLAME_Op<mnemonic, description,
                [AllTypesMatch<["lhs", "rhs"]>,
                 AllTypesMatch<["acc", "result"]>]> {
  let arguments = (ins BDLAME_Acc:$acc, BDLAME_Matrix:$lhs, BDLAME_Matrix:$rhs);
  let results = (outs BDLAME_Acc:$result);
  let assemblyFormat =
      "$acc `,` $lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
}

def BDLAME_Mmul2dOp : BDLAME_Multiply<"mmul.2d", "Multiply two matrices">;
def BDLAME_Mmulsp2dOp : BDLAME_Multiply<
    "mmulsp.2d", "Multiply two matrices with sparsity metadata">;
def BDLAME_Mmulacc2dOp :
    BDLAME_MultiplyAccumulate<"mmulacc.2d", "Multiply and accumulate">;
def BDLAME_Mmulspacc2dOp : BDLAME_MultiplyAccumulate<
    "mmulspacc.2d", "Multiply and accumulate with sparsity metadata">;

class BDLAME_Load<string mnemonic, string description, Type data>
    : BDLAME_Op<mnemonic, description> {
  let arguments = (ins LLVM_DefaultPointer:$base, BDLAME_Scalar:$stride);
  let results = (outs data:$result);
  let assemblyFormat =
      "$base `,` $stride attr-dict `:` functional-type(operands, results)";
}

class BDLAME_MemoryUpdate<string mnemonic, string description, Type data>
    : BDLAME_Op<mnemonic, description> {
  let arguments = (ins data:$tile, LLVM_DefaultPointer:$base,
                       BDLAME_Scalar:$stride);
  let assemblyFormat =
      "$tile `,` $base `,` $stride attr-dict `:` "
      "functional-type(operands, results)";
}

def BDLAME_MlsStAOp : BDLAME_Load<"mls.st.a", "Load an A tile", BDLAME_Matrix>;
def BDLAME_MlsStBOp : BDLAME_Load<"mls.st.b", "Load a B tile", BDLAME_Matrix>;
def BDLAME_MlsStCOp : BDLAME_Load<"mls.st.c", "Load a C tile", BDLAME_Acc>;
def BDLAME_MssStAOp :
    BDLAME_MemoryUpdate<"mss.st.a", "Store an A tile", BDLAME_Matrix>;
def BDLAME_MssStBOp :
    BDLAME_MemoryUpdate<"mss.st.b", "Store a B tile", BDLAME_Matrix>;
def BDLAME_MssStCOp :
    BDLAME_MemoryUpdate<"mss.st.c", "Store a C tile", BDLAME_Acc>;
def BDLAME_MssTstOp :
    BDLAME_MemoryUpdate<"mss.tst", "Store a transposed C tile", BDLAME_Acc>;

def BDLAME_MlfactorMxAOp : BDLAME_MemoryUpdate<
    "mlfactor.mx.a", "Load MX factors for A", BDLAME_Matrix>;
def BDLAME_MlfactorMxBOp : BDLAME_MemoryUpdate<
    "mlfactor.mx.b", "Load MX factors for B", BDLAME_Matrix>;
def BDLAME_MlfactorNvAOp : BDLAME_MemoryUpdate<
    "mlfactor.nv.a", "Load NV factors for A", BDLAME_Matrix>;
def BDLAME_MlfactorNvBOp : BDLAME_MemoryUpdate<
    "mlfactor.nv.b", "Load NV factors for B", BDLAME_Matrix>;
def BDLAME_MlsparseOp : BDLAME_MemoryUpdate<
    "mlsparse", "Load sparsity metadata for B", BDLAME_Matrix>;

class BDLAME_Event<string mnemonic, string description>
    : BDLAME_Op<mnemonic, description> {
  let arguments = (ins BDLAME_EventID:$eventId);
  let assemblyFormat = "$eventId attr-dict";
}

def BDLAME_MinquireEventIDOp :
    BDLAME_Event<"m.inquire.eventid", "Inquire about an event">;
def BDLAME_MarriveEventIDOp :
    BDLAME_Event<"m.arrive.eventid", "Signal arrival at an event">;
def BDLAME_MclearEventIDOp :
    BDLAME_Event<"m.clear.eventid", "Clear an event">;
def BDLAME_MwfeEventIDOp :
    BDLAME_Op<"m.wfe.eventid", "Wait for an event to reach an expected count"> {
  let arguments = (ins BDLAME_EventID:$eventId, I16:$count);
  let assemblyFormat = "$eventId `,` $count attr-dict `:` type($count)";
}

#endif // BDLAME_DIALECT

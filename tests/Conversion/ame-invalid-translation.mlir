// RUN: buddy-translate -buddy-to-llvmir %s --split-input-file --verify-diagnostics

// The intrinsic forms and bare types can reach translation without the checks
// of the ordinary AME operations. LLVM would abort on these types.

// expected-error @+1 {{which is not a valid AME type}}
llvm.func @external_2x2(!llvm.target<"riscv.ztt.matrix", i32, 2, 2>)

// -----

llvm.func @undef_i7() {
  // expected-error @+1 {{which is not a valid AME type}}
  %0 = llvm.mlir.undef : !llvm.target<"riscv.ztt.acc", i7, 4, 4>
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>

llvm.func @load_without_descriptor(%ptr: !llvm.ptr) {
  %undef = llvm.mlir.undef : !m
  // expected-error @+1 {{operand #0 has no datatype descriptor}}
  %loaded = "ame.intr.mls.rm"(%undef, %ptr) : (!m, !llvm.ptr) -> !m
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>
!m64 = !llvm.target<"riscv.ztt.matrix", i64, 4, 4>

llvm.func @gather_result_type(%m: !m) {
  // expected-error @+1 {{requires the result and destination to have the same type}}
  %0 = "ame.intr.mcolgather.ew"(%m, %m, %m) : (!m, !m, !m) -> !m64
  llvm.return
}

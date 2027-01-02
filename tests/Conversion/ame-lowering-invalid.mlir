// RUN: buddy-opt %s --lower-ame --split-input-file --verify-diagnostics

// A matrix needs a datatype descriptor before a load that reads it.
!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>

llvm.func @load_without_descriptor(%ptr: !llvm.ptr) {
  %undef = llvm.mlir.undef : !m
  // expected-error @+1 {{operand #0 has no datatype descriptor}}
  %loaded = ame.mls.rm %undef, %ptr : (!m, !llvm.ptr) -> !m
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>

llvm.func @source_without_descriptor(%dst: !m, %src: !m) {
  %poison = llvm.mlir.poison : !m
  // expected-error @+1 {{operand #2 has no datatype descriptor}}
  %result = ame.mcolgather.ew %dst, %src, %poison : (!m, !m, !m) -> !m
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>

func.func @zero_matrix_descriptor(%matrix: !m) {
  %zero = arith.constant 0 : i64
  // expected-error @+1 {{sets a zero datatype descriptor}}
  %typed = ame.msettyp %matrix, %zero : (!m, i64) -> !m
  return
}

// -----

// Only the low 32 bits of the descriptor are used.
!a = !llvm.target<"riscv.ztt.acc", i32, 4, 4>

llvm.func @zero_accumulator_descriptor(%acc: !a) {
  %high = llvm.mlir.constant(4294967296 : i64) : i64
  // expected-error @+1 {{sets a zero datatype descriptor}}
  %typed = ame.asettyp %acc, %high : (!a, i64) -> !a
  llvm.return
}

// -----

// 0x40000020 describes signed 32-bit integers.
!m = !llvm.target<"riscv.ztt.matrix", i64, 4, 4>

func.func @descriptor_width_mismatch(%matrix: !m) {
  %signed_i32 = arith.constant 1073741856 : i64
  // expected-error @+1 {{sets a 32-bit datatype descriptor for a type with 64-bit elements}}
  %typed = ame.msettyp %matrix, %signed_i32 : (!m, i64) -> !m
  return
}

// -----

// These inputs are valid. Whole-register transfers do not read a descriptor,
// and a descriptor that is not a constant can only be checked at run time.
!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>
!m64 = !llvm.target<"riscv.ztt.matrix", i64, 4, 4>

func.func @valid(%ptr: !llvm.ptr, %type: i64) {
  %undef = llvm.mlir.undef : !m
  %whole = ame.mls.1r %undef, %ptr : (!m, !llvm.ptr) -> !m
  %dynamic = ame.msettyp %undef, %type : (!m, i64) -> !m
  %loaded = ame.mls.rm %dynamic, %ptr : (!m, !llvm.ptr) -> !m

  %undef64 = llvm.mlir.undef : !m64
  %signed_i64 = arith.constant 1073741888 : i64
  %typed64 = ame.msettyp %undef64, %signed_i64 : (!m64, i64) -> !m64
  return
}

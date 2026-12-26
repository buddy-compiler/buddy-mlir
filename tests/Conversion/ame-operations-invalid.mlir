// RUN: buddy-opt %s --split-input-file --verify-diagnostics

// Ordinary operations reject mismatched register banks before LLVM lowering.
!m = !llvm.target<"riscv.ztt.matrix", i32, 8, 8>
!a = !llvm.target<"riscv.ztt.acc", i32, 8, 8>

llvm.func @matrix_destination_in_acc_bank(%dst: !a, %src: !m) {
  // expected-error @+1 {{operand #0 must be}}
  %result = "ame.mabs.ew"(%dst, %src) : (!a, !m) -> !m
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 8, 8>

llvm.func @acc_destination_in_matrix_bank(%dst: !m, %lhs: !m, %rhs: !m) {
  // expected-error @+1 {{operand #0 must be}}
  %result = "ame.mmulacc.2d"(%dst, %lhs, %rhs) : (!m, !m, !m) -> !m
  llvm.return
}

// -----

llvm.func @floating_scalar(%request: f32) {
  // expected-error @+1 {{operand #0 must be}}
  %result = "ame.acquire"(%request) : (f32) -> f32
  llvm.return
}

// -----

llvm.func @oversized_scalar(%request: i128) {
  // expected-error @+1 {{operand #0 must be}}
  %result = "ame.acquire"(%request) : (i128) -> i128
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 8, 8>

llvm.func @nondefault_pointer(%dst: !m, %base: !llvm.ptr<1>) {
  // expected-error @+1 {{operand #1 must be}}
  %result = "ame.mls.rm"(%dst, %base) : (!m, !llvm.ptr<1>) -> !m
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 8, 8>
!m8 = !llvm.target<"riscv.ztt.matrix", i8, 8, 8>

llvm.func @mismatched_passthrough(%dst: !m, %src: !m8) {
  // expected-error @+1 {{failed to verify that all of {md_in, res} have same type}}
  %result = "ame.mconv.ew"(%dst, %src) : (!m, !m8) -> !m8
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 8, 8>
!m64 = !llvm.target<"riscv.ztt.matrix", i64, 8, 8>

llvm.func @colgather_mismatched_source(%dst: !m, %src: !m64, %index: !m) {
  // expected-error @+1 {{failed to verify that all of {md_in, ms1, res} have same type}}
  %result = "ame.mcolgather.ew"(%dst, %src, %index) : (!m, !m64, !m) -> !m
  llvm.return
}

// -----

llvm.func @mismatched_acquire_result(%request: i32) {
  // expected-error @+1 {{failed to verify that all of {rs1, res} have same type}}
  %result = "ame.acquire"(%request) : (i32) -> i64
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 8, 8>

llvm.func @mismatched_extract_index_result(%matrix: !m, %index: i64) {
  // expected-error @+1 {{failed to verify that all of {rs1, res} have same type}}
  %result = "ame.mmove32.x.m"(%matrix, %index) : (!m, i64) -> i32
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 8, 8>
!m8 = !llvm.target<"riscv.ztt.matrix", i8, 8, 8>
!pair = !llvm.struct<(!m, !m8)>

llvm.func @colzip_mismatched_fields(%lhs: !m, %rhs: !m) {
  // expected-error @+1 {{requires a literal, unpacked two-matrix result matching both operands}}
  %result = "ame.mcolzip.ew"(%lhs, %rhs) : (!m, !m) -> !pair
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 8, 8>
!m8 = !llvm.target<"riscv.ztt.matrix", i8, 8, 8>
!pair = !llvm.struct<(!m, !m)>

llvm.func @colunzip_mismatched_sources(%lhs: !m, %rhs: !m8) {
  // expected-error @+1 {{requires a literal, unpacked two-matrix result matching both operands}}
  %result = "ame.mcolunzip.ew"(%lhs, %rhs) : (!m, !m8) -> !pair
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 8, 8>
!pair = !llvm.struct<packed (!m, !m)>

llvm.func @rowzip_packed_result(%lhs: !m, %rhs: !m) {
  // expected-error @+1 {{requires a literal, unpacked two-matrix result matching both operands}}
  %result = "ame.mrowzip.ew"(%lhs, %rhs) : (!m, !m) -> !pair
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 8, 8>
!pair = !llvm.struct<(!m)>

llvm.func @rowunzip_single_field(%lhs: !m, %rhs: !m) {
  // expected-error @+1 {{requires a literal, unpacked two-matrix result matching both operands}}
  %result = "ame.mrowunzip.ew"(%lhs, %rhs) : (!m, !m) -> !pair
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 8, 8>
!m64 = !llvm.target<"riscv.ztt.matrix", i64, 8, 8>

llvm.func @rowgather_mismatched_source(%dst: !m, %src: !m64, %index: !m) {
  // expected-error @+1 {{failed to verify that all of {md_in, ms1, res} have same type}}
  %result = "ame.mrowgather.ew"(%dst, %src, %index) : (!m, !m64, !m) -> !m
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 8, 8>
!mf32 = !llvm.target<"riscv.ztt.matrix", f32, 8, 8>

llvm.func @colgather_float_index(%dst: !m, %src: !m, %index: !mf32) {
  // expected-error @+1 {{requires an integer index matrix}}
  %result = "ame.mcolgather.ew"(%dst, %src, %index) : (!m, !m, !mf32) -> !m
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 8, 8>
!m4 = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>

llvm.func @rowgather_index_shape(%dst: !m, %src: !m, %index: !m4) {
  // expected-error @+1 {{requires data and index matrices of the same shape}}
  %result = "ame.mrowgather.ew"(%dst, %src, %index) : (!m, !m, !m4) -> !m
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 8, 8>
!m8 = !llvm.target<"riscv.ztt.matrix", i8, 8, 8>

llvm.func @colgather_packed_index(%dst: !m, %src: !m, %index: !m8) {
  // expected-error @+1 {{requires data and index matrices that each hold one unpacked square}}
  %result = "ame.mcolgather.ew"(%dst, %src, %index) : (!m, !m, !m8) -> !m
  llvm.return
}

// -----

// LLVM only accepts 4x4 and 8x8 squares.
!m = !llvm.target<"riscv.ztt.matrix", i32, 2, 2>

llvm.func @unsupported_matrix_shape(%matrix: !m, %type: i64) {
  // expected-error @+1 {{operand #0 must be AME matrix target-extension type with a valid 4x4 or 8x8 shape}}
  %result = "ame.msettyp"(%matrix, %type) : (!m, i64) -> !m
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i24, 8, 8>

llvm.func @unsupported_matrix_width(%matrix: !m) {
  // expected-error @+1 {{operand #0 must be AME matrix target-extension type}}
  %result = "ame.mzero.2d.m"(%matrix) : (!m) -> !m
  llvm.return
}

// -----

// Only the 4x4 profile has 128-bit elements.
!a = !llvm.target<"riscv.ztt.acc", i128, 8, 8>

llvm.func @unsupported_accumulator_width(%acc: !a) {
  // expected-error @+1 {{operand #0 must be AME accumulator target-extension type}}
  %result = "ame.mzero.2d.acc"(%acc) : (!a) -> !a
  llvm.return
}

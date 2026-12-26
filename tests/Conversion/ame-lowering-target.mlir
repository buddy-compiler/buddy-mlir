// RUN: buddy-opt %s --lower-ame='target=gem5' --split-input-file --verify-diagnostics
// RUN: buddy-opt %s --lower-ame --split-input-file | FileCheck %s
// RUN: not buddy-opt %s --lower-ame='target=generic' --split-input-file 2>&1 | FileCheck %s --check-prefix=GENERIC
// RUN: not buddy-opt %s --lower-ame='target=unknown' --split-input-file 2>&1 | FileCheck %s --check-prefix=UNKNOWN

// The gem5 profile uses 4x4 tiles and the generic profile uses 8x8 tiles. The
// profile is only checked when a target is given.
!m = !llvm.target<"riscv.ztt.matrix", i32, 8, 8>

// CHECK-LABEL: llvm.func @matrix_8x8(
// CHECK: llvm.call_intrinsic "llvm.riscv.ztt.mzero.2d.m"
llvm.func @matrix_8x8(%matrix: !m) {
  // expected-error @+1 {{uses an AME type of shape 8x8, but the gem5 profile requires 4x4}}
  %result = ame.mzero.2d.m %matrix : (!m) -> !m
  llvm.return
}

// -----

!a = !llvm.target<"riscv.ztt.acc", i32, 4, 4>

// CHECK-LABEL: llvm.func @accumulator_4x4(
// CHECK: llvm.call_intrinsic "llvm.riscv.ztt.mzero.2d.acc"
llvm.func @accumulator_4x4(%acc: !a) {
  %result = ame.mzero.2d.acc %acc : (!a) -> !a
  llvm.return
}

// GENERIC: uses an AME type of shape 4x4, but the generic profile requires 8x8
// UNKNOWN: unsupported AME target: unknown; expected generic or gem5

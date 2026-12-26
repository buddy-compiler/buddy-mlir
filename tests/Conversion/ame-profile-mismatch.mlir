// RUN: buddy-opt %s --lower-ame | buddy-translate -buddy-to-llvmir -o %t.ll
// RUN: buddy-llc %t.ll -mtriple=riscv64 -mattr=+xame -o - | FileCheck %s --check-prefix=ASM
// RUN: not buddy-llc %t.ll -mtriple=riscv64 -mattr=+xame,+xame-gem5 -o %t.s 2>&1 | FileCheck %s --check-prefix=GEM5 --implicit-check-not='Stack dump'
// RUN: not buddy-llc %t.ll -mtriple=riscv64 -o %t.s 2>&1 | FileCheck %s --check-prefix=NOXAME --implicit-check-not='Stack dump'

// Only buddy-llc knows the selected profile. It reports a shape that does not
// fit it as a normal error. "not" fails if buddy-llc crashes.
!m = !llvm.target<"riscv.ztt.matrix", i32, 8, 8>

llvm.func @matrix_8x8(%matrix: !m) -> !m {
  %result = ame.mzero.2d.m %matrix : (!m) -> !m
  llvm.return %result : !m
}

// ASM: mzero.2d.m
// GEM5: buddy-llc: error: ZTT matrix shape does not match the selected xame profile
// NOXAME: buddy-llc: error: ZTT matrix values require xame

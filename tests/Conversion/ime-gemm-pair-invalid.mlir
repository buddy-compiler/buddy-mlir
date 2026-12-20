// RUN: not buddy-opt %s -lower-ime=target=k3 2>&1 | FileCheck %s

// A final group of eight rows cannot be paired with a nonexistent block.
// CHECK: paired A100 GEMM requires zero_init and 16 valid rows
func.func @past_end(%c: memref<24x32xf16>, %a: memref<384xf16>, %b: memref<512xf16>) {
  %r = arith.constant 16 : index
  %col = arith.constant 0 : index
  ime.gemm_f16 %c, %a, %b, %r, %col {k = 16 : i64, n = 32 : i64, pair_rows, zero_init} : memref<24x32xf16>, memref<384xf16>, memref<512xf16>
  return
}

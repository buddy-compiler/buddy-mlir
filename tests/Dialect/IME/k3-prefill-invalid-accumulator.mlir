// RUN: not buddy-opt %s -lower-ime="target=k3" 2>&1 | FileCheck %s

// Only a packed tile carries FP32 partial sums. A row-major 8x32 buffer
// has the same byte count but a different element order.
// CHECK: error: A100 GEMM requires row-major C or a packed 4x64 FP32 tile
func.func @wrong_layout(%c: memref<8x32xf32>, %a: memref<64xf16>,
                        %b: memref<256xf16>) {
  %zero = arith.constant 0 : index
  ime.gemm_f16 %c, %a, %b, %zero, %zero {k = 8 : i64, n = 32 : i64} : memref<8x32xf32>, memref<64xf16>, memref<256xf16>
  return
}

// RUN: buddy-opt %s -split-input-file -lower-ime="target=k3" -verify-diagnostics
// RUN: not buddy-opt /dev/null -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true a100-gemm-tile-m=12" 2>&1 | FileCheck %s --check-prefix=BADOPT
// RUN: not buddy-opt /dev/null -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm-tile-m=16" 2>&1 | FileCheck %s --check-prefix=BADOPT
// BADOPT: a100-gemm-tile-m must be 8, or 16 with a100-gemm

func.func @bad_tile_m(%c: memref<16x32xf16>, %a: memref<256xf16>,
                      %b: memref<512xf16>) {
  %zero = arith.constant 0 : index
  // expected-error @+2 {{A100 GEMM requires tile_m = 8 or 16}}
  // expected-error @+1 {{failed to legalize operation 'ime.gemm_f16'}}
  ime.gemm_f16 %c, %a, %b, %zero, %zero {k = 16 : i64, n = 32 : i64, tile_m = 12 : i64} : memref<16x32xf16>, memref<256xf16>, memref<512xf16>
  return
}

// -----

func.func @bad_a_k_stride_align(%c: memref<16x32xf16>, %a: memref<6144xf16>,
                                %b: memref<512xf16>) {
  %zero = arith.constant 0 : index
  // expected-error @+2 {{A100 GEMM requires a_k_stride = 0 or a multiple of 8 >= K}}
  // expected-error @+1 {{failed to legalize operation 'ime.gemm_f16'}}
  ime.gemm_f16 %c, %a, %b, %zero, %zero {a_k_stride = 20 : i64, k = 16 : i64, n = 32 : i64, tile_m = 16 : i64} : memref<16x32xf16>, memref<6144xf16>, memref<512xf16>
  return
}

// -----

func.func @bad_a_k_stride_small(%c: memref<16x32xf16>, %a: memref<256xf16>,
                                %b: memref<512xf16>) {
  %zero = arith.constant 0 : index
  // expected-error @+2 {{A100 GEMM requires a_k_stride = 0 or a multiple of 8 >= K}}
  // expected-error @+1 {{failed to legalize operation 'ime.gemm_f16'}}
  ime.gemm_f16 %c, %a, %b, %zero, %zero {a_k_stride = 8 : i64, k = 16 : i64, n = 32 : i64, tile_m = 16 : i64} : memref<16x32xf16>, memref<256xf16>, memref<512xf16>
  return
}

// -----

func.func @undersized_k_blocked_a(%c: memref<16x32xf16>, %a: memref<6143xf16>,
                                  %b: memref<8192xf16>) {
  %zero = arith.constant 0 : index
  // expected-error @+2 {{A100 GEMM requires row-major C and matching packed A/B buffers}}
  // expected-error @+1 {{failed to legalize operation 'ime.gemm_f16'}}
  ime.gemm_f16 %c, %a, %b, %zero, %zero {a_k_stride = 512 : i64, k = 256 : i64, n = 32 : i64, tile_m = 16 : i64} : memref<16x32xf16>, memref<6143xf16>, memref<8192xf16>
  return
}

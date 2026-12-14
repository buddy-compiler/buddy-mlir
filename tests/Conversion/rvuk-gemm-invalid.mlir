// RUN: buddy-opt %s --split-input-file --rvuk-variant-select --verify-diagnostics

func.func @stride(%a: memref<4x8xf32, strided<[16, 2]>>, %b: memref<8x4xf32>, %d: memref<4x4xf32>) {
  // expected-error @+1 {{no compatible RVV GEMM variant}}
  rvuk.gemm %a, %b, %d : memref<4x8xf32, strided<[16, 2]>>, memref<8x4xf32>, memref<4x4xf32>
  return
}

// -----

func.func @bad_k(%a: memref<4x8xf32>, %b: memref<7x4xf32>, %d: memref<4x4xf32>) {
  // expected-error @+1 {{incompatible M, N or K dimensions}}
  rvuk.gemm %a, %b, %d : memref<4x8xf32>, memref<7x4xf32>, memref<4x4xf32>
  return
}

// -----

func.func @unspecified_precision(%a: memref<4x4xf16>, %d: memref<4x4xf16>) {
  // expected-error @+1 {{F16 GEMM requires an explicit numerics}}
  rvuk.gemm %a, %a, %d : memref<4x4xf16>, memref<4x4xf16>, memref<4x4xf16>
  return
}

// -----

func.func @incompatible_variant(%a: memref<4x4xf32>, %d: memref<4x4xf32>) {
  // expected-error @+1 {{no compatible RVV GEMM variant}}
  rvuk.gemm %a, %a, %d {variant = "gemm_1xnbias_clamp_f16_f16p_f16p_8x1vl_f32acc_rvv"} : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>
  return
}

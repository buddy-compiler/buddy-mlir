// RUN: buddy-opt %s --split-input-file --rvuk-variant-select --verify-diagnostics
// RUN: buddy-opt %s --split-input-file --convert-rvuk-to-call --verify-diagnostics

func.func @bias(%a: memref<4x4xf32>, %d: memref<4x4xf32>, %b: memref<4xf32>, %v: f32) {
  // expected-error @+1 {{RVV GEMM supports initial_c without bias, clamp, alpha or beta}}
  rvuk.gemm %a, %a, %d bias(%b : memref<4xf32>) {variant = "gemm_1xnbias_clamp_f32_f32_f32_8x3vl_rvv"} : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>
  return
}

// -----

func.func @clamp(%a: memref<4x4xf32>, %d: memref<4x4xf32>, %b: memref<4xf32>, %v: f32) {
  // expected-error @+1 {{RVV GEMM supports initial_c without bias, clamp, alpha or beta}}
  rvuk.gemm %a, %a, %d clamp_max(%v) {variant = "gemm_1xnbias_clamp_f32_f32_f32_8x3vl_rvv"} : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>
  return
}

// -----

func.func @post_add(%a: memref<4x4xf32>, %d: memref<4x4xf32>, %b: memref<4xf32>, %v: f32) {
  // expected-error @+1 {{RVV GEMM supports initial_c without bias, clamp, alpha or beta}}
  rvuk.gemm %a, %a, %d residual(%d : memref<4x4xf32>) {variant = "gemm_1xnbias_clamp_f32_f32_f32_8x3vl_rvv", mode = #rvuk.gemm_mode<post_add_c>} : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>
  return
}

// -----

func.func @scaled(%a: memref<4x4xf32>, %d: memref<4x4xf32>, %b: memref<4xf32>, %v: f32) {
  // expected-error @+1 {{RVV GEMM supports initial_c without bias, clamp, alpha or beta}}
  rvuk.gemm %a, %a, %d alpha(%v : f32) beta(%v : f32) {variant = "gemm_1xnbias_clamp_f32_f32_f32_8x3vl_rvv", mode = #rvuk.gemm_mode<scaled_product>} : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>
  return
}

// RUN: buddy-opt %s | buddy-opt | FileCheck %s
#wide = #rvuk.gemm_numerics<arithmetic = ordered_widening_fma, accumulator_type = f32, epilogue_type = f32>
#reassoc = #rvuk.gemm_numerics<arithmetic = reassociated_fma, accumulator_type = f32, epilogue_type = f32>
// CHECK-LABEL: func.func @dynamic
func.func @dynamic(%a: memref<?x?xf16>, %b: memref<?x?xf16>, %d: memref<?x?xf32>) {
  // CHECK: rvuk.gemm
  rvuk.gemm %a, %b, %d residual(%d : memref<?x?xf32>) {numerics = #wide} : memref<?x?xf16>, memref<?x?xf16>, memref<?x?xf32>
  return
}
// CHECK-LABEL: func.func @epilogue
func.func @epilogue(%a: tensor<2x3xf32>, %b: tensor<3x4xf32>, %d: tensor<2x4xf32>, %bias: tensor<4xf32>, %v: f32) -> tensor<2x4xf32> {
  // CHECK: rvuk.gemm
  // CHECK-SAME: clamp_min
  // CHECK-SAME: scaled_product
  %0 = rvuk.gemm %a, %b, %d residual(%d : tensor<2x4xf32>) bias(%bias : tensor<4xf32>) clamp_min(%v) clamp_max(%v) alpha(%v : f32) beta(%v : f32) {mode = #rvuk.gemm_mode<scaled_product>, bias_axis = #rvuk.bias_axis<n>, numerics = #reassoc} : tensor<2x3xf32>, tensor<3x4xf32>, tensor<2x4xf32> -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}
// CHECK-LABEL: func.func @post_add
func.func @post_add(%a: memref<4x3xf32>, %b: memref<4x2xf32>, %d: memref<3x2xf32>) {
  // CHECK: rvuk.gemm
  // CHECK-SAME: post_add_c
  rvuk.gemm %a, %b, %d residual(%d : memref<3x2xf32>) {transpose_a = true, mode = #rvuk.gemm_mode<post_add_c>} : memref<4x3xf32>, memref<4x2xf32>, memref<3x2xf32>
  return
}

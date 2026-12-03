// RUN: buddy-opt %s --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" --rvuk-variant-select --convert-rvuk-to-call --canonicalize | FileCheck %s
// RUN: buddy-opt %s | buddy-opt --verify-each -o /dev/null

// CHECK-LABEL: func.func @overwrite
// CHECK: %[[NULL:.*]] = llvm.mlir.zero
// CHECK: call @tqt_run_gemm_1xnbias_clamp_f32_f32_f32_8x3vl_rvv({{[^)]*}}, %[[NULL]], {{[^,]+}}, %{{[^,]+}}, {{[^,]+}}, %[[NULL]],
func.func @overwrite(%a: memref<1x1xf32>, %b: memref<1x1xf32>, %d: memref<1x1xf32>) {
  rvuk.gemm %a, %b, %d {variant = "gemm_1xnbias_clamp_f32_f32_f32_8x3vl_rvv"}
      : memref<1x1xf32>, memref<1x1xf32>, memref<1x1xf32>
  return
}

// CHECK-LABEL: func.func @accumulate
// CHECK: call @tqt_run_gemm_1xnbias_clamp_f32_f32_f32_8x3vl_rvv({{[^)]*}}, %[[D:[^, ]+]], %[[LD:[^, ]+]], %[[D]], %[[LD]],
func.func @accumulate(%a: memref<1x1xf32>, %b: memref<1x1xf32>, %d: memref<1x1xf32>) {
  rvuk.gemm %a, %b, %d residual(%d : memref<1x1xf32>)
      : memref<1x1xf32>, memref<1x1xf32>, memref<1x1xf32>
  return
}

// CHECK-LABEL: func.func @tensor
// CHECK: call @tqt_run_gemm_1xnbias_clamp_f16_f16_f16_8x1vl_f32acc_rvv
func.func @tensor(%a: tensor<3x2xf16>, %b: tensor<2x4xf16>, %c: tensor<3x4xf16>) -> tensor<3x4xf16> {
  %d = tensor.empty() : tensor<3x4xf16>
  %r = rvuk.gemm %a, %b, %d residual(%c : tensor<3x4xf16>)
      {numerics = #rvuk.gemm_numerics<arithmetic = ordered_widening_fma, accumulator_type = f32, epilogue_type = f32>}
      : tensor<3x2xf16>, tensor<2x4xf16>, tensor<3x4xf16> -> tensor<3x4xf16>
  return %r : tensor<3x4xf16>
}

// CHECK-LABEL: func.func @logical_transpose_b
// CHECK: call @tqt_run_gemm_1xnbias_clamp_f32_f32p_f32p_8x3vl_rvv
func.func @logical_transpose_b(%a: memref<3x5xf32>, %bt: memref<7x5xf32>, %d: memref<3x7xf32>) {
  rvuk.gemm %a, %bt, %d {transpose_b = true} : memref<3x5xf32>, memref<7x5xf32>, memref<3x7xf32>
  return
}

// The RHS is a panel of an NT matrix. Its physical leading dimension is
// 96, independently of both the logical K and N of this tile.
// CHECK-LABEL: func.func @nt_panel
// CHECK-DAG: %[[LDB:.*]] = arith.constant 96 : i64
// CHECK: call @tqt_run_gemm_1xnbias_clamp_f32_f32_f32t_8x3vl_rvv({{[^)]*}}, %[[LDB]],
func.func @nt_panel(%a: memref<4x8xf32>, %b: memref<8x16xf32, strided<[1, 96], offset: ?>>, %d: memref<4x16xf32>) {
  rvuk.gemm %a, %b, %d residual(%d : memref<4x16xf32>)
      : memref<4x8xf32>, memref<8x16xf32, strided<[1, 96], offset: ?>>, memref<4x16xf32>
  return
}

// CHECK-LABEL: func.func @widen_nt_panel
// CHECK: arith.extf
// CHECK-NOT: memref.alloc
// CHECK: call @tqt_run_gemm_1xnbias_clamp_f32_f32_f16t_8x1vl_rvv
func.func @widen_nt_panel(%a: memref<4x8xf16>, %b: memref<8x16xf16, strided<[1, 96], offset: ?>>, %d: memref<4x16xf32>) {
  rvuk.gemm %a, %b, %d residual(%d : memref<4x16xf32>)
      {numerics = #rvuk.gemm_numerics<arithmetic = ordered_widening_fma, accumulator_type = f32, epilogue_type = f32>}
      : memref<4x8xf16>, memref<8x16xf16, strided<[1, 96], offset: ?>>, memref<4x16xf32>
  return
}

// CHECK-LABEL: func.func @packed_nt_panel
// CHECK: call @tqt_run_a_pack_gemm_1xnbias_clamp_f32_f32p_f16p_8x1vl_rvv
// CHECK: call @tqt_run_bt_pack_gemm_1xnbias_clamp_f32_f32p_f16p_8x1vl_rvv
// CHECK: call @tqt_run_gemm_1xnbias_clamp_f32_f32p_f16p_8x1vl_rvv({{[^)]*}}, %[[ACC:[^, ]+]], %[[RS:[^, ]+]], %[[ACC]], %[[RS]],
func.func @packed_nt_panel(%a: memref<8x64xf16, strided<[128, 1], offset: ?>>, %b: memref<64x16xf16, strided<[1, 192], offset: ?>>, %d: memref<8x16xf32>) {
  rvuk.gemm %a, %b, %d residual(%d : memref<8x16xf32>)
      {numerics = #rvuk.gemm_numerics<arithmetic = ordered_widening_fma, accumulator_type = f32, epilogue_type = f32>}
      : memref<8x64xf16, strided<[128, 1], offset: ?>>, memref<64x16xf16, strided<[1, 192], offset: ?>>, memref<8x16xf32>
  return
}

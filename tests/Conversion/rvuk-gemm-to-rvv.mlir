// RUN: buddy-opt %s --convert-matmul-to-rvuk=allow-fp-contract=true | FileCheck %s --check-prefix=RVUK
// RUN: buddy-opt %s --convert-matmul-to-rvuk=allow-fp-contract=true --rvuk-variant-select --convert-rvuk-to-call | FileCheck %s --check-prefix=RVV

// RVUK-LABEL: func.func @wide
// RVUK: rvuk.gemm
// RVV-LABEL: func.func @wide
// RVV: memref.extract_strided_metadata
// RVV: llvm.getelementptr
// RVV: scf.if
// RVV: arith.extf
// RVV: memref.store
// RVV: call @tqt_run_gemm_1xnbias_clamp_f32_f32_f16t_8x1vl_rvv(
func.func @wide(%a: memref<?x?xf16, strided<[?, 1], offset: ?>>,
                %b: memref<?x?xf16>, %d: memref<?x?xf32>) {
  linalg.matmul ins(%a, %b : memref<?x?xf16, strided<[?, 1], offset: ?>>, memref<?x?xf16>)
                outs(%d : memref<?x?xf32>)
  return
}

// RVV-LABEL: func.func @single
// RVV: call @tqt_run_gemm_1xnbias_clamp_f32_f32_f32_8x3vl_rvv(
func.func @single(%a: memref<2x7xf32>, %b: memref<7x3xf32>, %d: memref<2x3xf32>) {
  linalg.matmul ins(%a, %b : memref<2x7xf32>, memref<7x3xf32>) outs(%d : memref<2x3xf32>)
  return
}

// RVV-LABEL: func.func @half
// RVV: call @tqt_run_gemm_1xnbias_clamp_f16_f16_f16_8x3vl_rvv(
func.func @half(%a: memref<2x7xf16>, %b: memref<7x3xf16>, %d: memref<2x3xf16>) {
  linalg.matmul ins(%a, %b : memref<2x7xf16>, memref<7x3xf16>) outs(%d : memref<2x3xf16>)
  return
}

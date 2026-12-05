// RUN: buddy-opt %s --fuse-rvuk-gemm-destination=allow-fp-contract=true --canonicalize --rvuk-variant-select=execution-target=rvv | FileCheck %s --check-prefix=SELECT
// SELECT: variant = "gemm_1xnbias_clamp_f32_f32p_f32p_8x3vl_rvv"
// RUN: buddy-opt %s --fuse-rvuk-gemm-destination=allow-fp-contract=true --canonicalize | FileCheck %s --check-prefix=FUSE
// RUN: buddy-opt %s --fuse-rvuk-gemm-destination=allow-fp-contract=true --canonicalize --rvuk-variant-select --convert-rvuk-to-call | FileCheck %s --check-prefix=LOWER

// RUN: buddy-opt %s --fuse-rvuk-gemm-destination=allow-fp-contract=true --canonicalize --rvuk-variant-select --convert-rvuk-to-call=parallel=true | FileCheck %s --check-prefix=PAR
// PAR-LABEL: func.func @transpose
// PAR: call @GOMP_parallel
// PAR-LABEL: func.func private @torq_gemm_worker
// PAR: call @tqt_run_a_pack_
// PAR: call @tqt_run_bt_pack_
// PAR: call @GOMP_barrier
// PAR: call @tqt_run_gemm_

// FUSE-LABEL: func.func @transpose
// FUSE: rvuk.gemm
// FUSE-NOT: linalg.matmul
// LOWER-LABEL: func.func @transpose
// LOWER: call @tqt_run_a_pack_
// LOWER: call @tqt_run_bt_pack_
// LOWER: call @tqt_run_gemm_1xnbias_clamp_f32_f32p_f32p_8x3vl_rvv
func.func @transpose(%a: memref<3x5xf32>, %b: memref<5x7xf32, strided<[1, 5]>>, %c: memref<3x7xf32>) {
  %aa = bufferization.to_tensor %a restrict : memref<3x5xf32> to tensor<3x5xf32>
  %bb = bufferization.to_tensor %b restrict : memref<5x7xf32, strided<[1, 5]>> to tensor<5x7xf32>
  %z = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<3x7xf32>
  %init = linalg.fill ins(%z : f32) outs(%e : tensor<3x7xf32>) -> tensor<3x7xf32>
  %r = linalg.matmul ins(%aa, %bb : tensor<3x5xf32>, tensor<5x7xf32>) outs(%init : tensor<3x7xf32>) -> tensor<3x7xf32>
  bufferization.materialize_in_destination %r in writable %c : (tensor<3x7xf32>, memref<3x7xf32>) -> ()
  return
}

// A live incoming accumulator must retain its original value.
// FUSE-LABEL: func.func @accumulate
// FUSE: linalg.matmul
// FUSE-NOT: rvuk.gemm
func.func @accumulate(%a: memref<3x5xf32>, %b: memref<5x7xf32>, %c: memref<3x7xf32>) {
  %aa = bufferization.to_tensor %a restrict : memref<3x5xf32> to tensor<3x5xf32>
  %bb = bufferization.to_tensor %b restrict : memref<5x7xf32> to tensor<5x7xf32>
  %cc = bufferization.to_tensor %c restrict : memref<3x7xf32> to tensor<3x7xf32>
  %r = linalg.matmul ins(%aa, %bb : tensor<3x5xf32>, tensor<5x7xf32>) outs(%cc : tensor<3x7xf32>) -> tensor<3x7xf32>
  bufferization.materialize_in_destination %r in writable %c : (tensor<3x7xf32>, memref<3x7xf32>) -> ()
  return
}

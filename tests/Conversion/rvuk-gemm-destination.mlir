// RUN: buddy-opt %s --fuse-rvuk-gemm-destination=allow-fp-contract=true --canonicalize --rvuk-variant-select=execution-target=rvv | FileCheck %s --check-prefix=SELECT
// SELECT: variant = "gemm_1xnbias_clamp_f32_f32p_f32p_8x3vl_rvv"
// RUN: buddy-opt %s --fuse-rvuk-gemm-destination=allow-fp-contract=true --canonicalize | FileCheck %s --check-prefix=FUSE
// RUN: buddy-opt %s --fuse-rvuk-gemm-destination=allow-fp-contract=true --canonicalize --one-shot-bufferize --buffer-deallocation-pipeline | FileCheck %s --check-prefix=DEALLOC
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
// DEALLOC-LABEL: func.func @transpose(
// DEALLOC-NOT: memref.alloc
// DEALLOC: rvuk.gemm
// DEALLOC-NOT: memref.dealloc
// DEALLOC: return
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

// The row stride leaves a gap in the output. Write a dense temporary, copy
// it to the caller's buffer, then release only the temporary.
// FUSE-LABEL: func.func @strided_destination(
// FUSE: rvuk.gemm
// DEALLOC-LABEL: func.func @strided_destination(
// DEALLOC-SAME: %[[A:[^:]+]]: memref<3x5xf32>, %[[B:[^:]+]]: memref<5x7xf32>, %[[OUT:[^:]+]]:
// DEALLOC: %[[TMP:.*]] = memref.alloc() : memref<3x7xf32>
// DEALLOC: rvuk.gemm %[[A]], %[[B]], %[[TMP]]
// DEALLOC: memref.copy %[[TMP]], %[[OUT]]
// DEALLOC: memref.dealloc %[[TMP]] :
// DEALLOC-NEXT: return
func.func @strided_destination(%a: memref<3x5xf32>, %b: memref<5x7xf32>, %out: memref<3x7xf32, strided<[8, 1]>>) {
  %aa = bufferization.to_tensor %a restrict : memref<3x5xf32> to tensor<3x5xf32>
  %bb = bufferization.to_tensor %b restrict : memref<5x7xf32> to tensor<5x7xf32>
  %z = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<3x7xf32>
  %init = linalg.fill ins(%z : f32) outs(%empty : tensor<3x7xf32>) -> tensor<3x7xf32>
  %result = linalg.matmul ins(%aa, %bb : tensor<3x5xf32>, tensor<5x7xf32>) outs(%init : tensor<3x7xf32>) -> tensor<3x7xf32>
  bufferization.materialize_in_destination %result in writable %out : (tensor<3x7xf32>, memref<3x7xf32, strided<[8, 1]>>) -> ()
  return
}

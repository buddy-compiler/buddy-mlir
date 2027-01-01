// RUN: buddy-opt %s -eliminate-empty-tensors -empty-tensor-to-alloc-tensor -one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true" | FileCheck %s
// RUN: buddy-opt %s -eliminate-empty-tensors -empty-tensor-to-alloc-tensor -one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true a100-gemm-tile-m=16" | FileCheck %s --check-prefix=TILE16
// RUN: buddy-opt %s -eliminate-empty-tensors -empty-tensor-to-alloc-tensor -one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true" -lower-ime="target=k3" | FileCheck %s --check-prefix=LOWER
// RUN: buddy-opt %s -eliminate-empty-tensors -empty-tensor-to-alloc-tensor -one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true gemm-k-block=8 gemm-double-buffer=true" | FileCheck %s --check-prefix=BLOCK
// RUN: buddy-opt %s -eliminate-empty-tensors -empty-tensor-to-alloc-tensor -one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true gemm-k-block=8 gemm-double-buffer=true" -lower-ime="target=k3" | FileCheck %s --check-prefix=STAGED
// RUN: not buddy-opt %s -lower-linalg-to-ime="target=k3" 2>&1 | FileCheck %s --check-prefix=ERROR

func.func @offline(%a: tensor<16x24xf16>,
                   %w: memref<2x3x32x8xf16, strided<[?, ?, ?, ?], offset: ?>>,
                   %c: tensor<16x64xf16>) -> tensor<16x64xf16> {
  %p = bufferization.to_tensor %w restrict :
    memref<2x3x32x8xf16, strided<[?, ?, ?, ?], offset: ?>> to tensor<2x3x32x8xf16>
  %init = tensor.empty() : tensor<24x64xf16>
  %raw = linalg.unpack %p outer_dims_perm = [1, 0] inner_dims_pos = [1, 0]
    inner_tiles = [32, 8] into %init {ime.prefill_packed_b}
    : tensor<2x3x32x8xf16> -> tensor<24x64xf16>
  %r = linalg.matmul ins(%a, %raw : tensor<16x24xf16>, tensor<24x64xf16>)
    outs(%c : tensor<16x64xf16>) -> tensor<16x64xf16>
  return %r : tensor<16x64xf16>
}
// CHECK-LABEL: func.func @offline
// CHECK-NOT: linalg.unpack
// CHECK-NOT: ime.pack_b_f16
// CHECK: %[[BASE:.*]], %[[ORIGIN:.*]], %sizes:
// CHECK-SAME: memref.extract_strided_metadata
// CHECK-COUNT-4: cf.assert {{.*}} "A100 Prefill requires contiguous packed weights"
// CHECK: %[[PANEL_OFF:.*]] = arith.muli
// CHECK: %[[OFF:.*]] = arith.addi %[[ORIGIN]], %[[PANEL_OFF]]
// CHECK: %[[PANEL:.*]] = memref.reinterpret_cast %[[BASE]] to offset: [%[[OFF]]], sizes: [768], strides: [1]
// CHECK: ime.gemm_f16 {{.*}}%[[PANEL]]
// TILE16-LABEL: func.func @offline
// TILE16-NOT: ime.pack_b_f16
// TILE16: ime.gemm_f16 {{.*}}m = 16
// LOWER-LABEL: func.func @offline
// LOWER-NOT: vsseg8e16.v
// LOWER: smt.vfwmadot
// BLOCK-LABEL: func.func @offline
// BLOCK-NOT: linalg.unpack
// BLOCK-NOT: ime.pack_b_f16
// BLOCK: %[[B:.*]] = memref.reinterpret_cast
// BLOCK: call @buddy_spacemit_acquire_panels
// BLOCK: %[[SLICE:.*]] = memref.subview %[[B]][
// BLOCK: memref.copy %[[SLICE]],
// BLOCK: ime.gemm_f16
// BLOCK: memref.copy
// BLOCK: ime.gemm_f16
// BLOCK: call @buddy_spacemit_release_panels
// STAGED-LABEL: func.func @offline
// STAGED-NOT: vsseg8e16.v
// STAGED: smt.vfwmadot
// ERROR: A100 Prefill packed weight requires a compatible IME GEMM

// CHECK-LABEL: func.func @online
// LOWER-LABEL: func.func @online
func.func @online(%a: memref<16x24xf16>, %b: memref<24x64xf16>,
                  %c: memref<16x64xf16>) {
  linalg.matmul ins(%a, %b : memref<16x24xf16>, memref<24x64xf16>)
    outs(%c : memref<16x64xf16>)
  return
}
// CHECK: ime.pack_b_f16
// CHECK: ime.gemm_f16
// LOWER: vsseg8e16.v
// LOWER: smt.vfwmadot

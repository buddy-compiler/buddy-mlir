// RUN: buddy-opt %s -eliminate-empty-tensors -empty-tensor-to-alloc-tensor -one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true" | FileCheck %s
// RUN: buddy-opt %s -eliminate-empty-tensors -empty-tensor-to-alloc-tensor -one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true" -lower-ime="target=k3" | FileCheck %s --check-prefix=LOWER
// RUN: not buddy-opt %s -lower-linalg-to-ime="target=k3" 2>&1 | FileCheck %s --check-prefix=ERROR

// The same KxN pair can occur with either an offline or an ordinary operand.
// A nonzero descriptor offset must be added to the column's panel offset.
func.func @offline(%a: tensor<16x24xf16>,
                   %weights: memref<2x3x32x8xf16, strided<[?, ?, ?, ?], offset: ?>>,
                   %c: tensor<16x64xf16>) -> tensor<16x64xf16> {
  %packed = bufferization.to_tensor %weights restrict :
    memref<2x3x32x8xf16, strided<[?, ?, ?, ?], offset: ?>> to tensor<2x3x32x8xf16>
  %init = tensor.empty() : tensor<24x64xf16>
  %raw = linalg.unpack %packed outer_dims_perm = [1, 0]
    inner_dims_pos = [1, 0] inner_tiles = [32, 8] into %init
    {ime.prefill_packed_b} : tensor<2x3x32x8xf16> -> tensor<24x64xf16>
  %result = linalg.matmul ins(%a, %raw : tensor<16x24xf16>, tensor<24x64xf16>)
    outs(%c : tensor<16x64xf16>) -> tensor<16x64xf16>
  return %result : tensor<16x64xf16>
}
// CHECK-LABEL: func.func @offline
// CHECK-NOT: linalg.unpack
// CHECK-NOT: ime.pack_b_f16
// CHECK: %[[BASE:.*]], %[[ORIGIN:.*]], %sizes:
// CHECK-SAME: memref.extract_strided_metadata
// CHECK-COUNT-4: cf.assert {{.*}} "A100 Prefill requires contiguous packed weights"
// CHECK: %[[PANEL_OFFSET:.*]] = arith.muli
// CHECK: %[[OFFSET:.*]] = arith.addi %[[ORIGIN]], %[[PANEL_OFFSET]]
// CHECK: %[[PANEL:.*]] = memref.reinterpret_cast %[[BASE]] to offset: [%[[OFFSET]]], sizes: [768], strides: [1]
// CHECK: ime.gemm_f16 {{.*}}%[[PANEL]]
// CHECK-NOT: ime.pack_b_f16
// LOWER-LABEL: func.func @offline
// LOWER-NOT: vsseg8e16.v
// LOWER: smt.vfwmadot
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

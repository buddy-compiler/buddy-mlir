// RUN: buddy-opt %s -eliminate-empty-tensors -empty-tensor-to-alloc-tensor -one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true" -split-input-file -verify-diagnostics

// M=12 has a 4-row tail that reads row-major B; the offline unpack must not be
// folded away or silently erased while the tail still needs B.
func.func @offline_m_tail(
    %a: tensor<12x24xf16>,
    %weights: memref<2x3x32x8xf16, strided<[768, 256, 8, 1], offset: ?>>,
    %c: tensor<12x64xf16>) -> tensor<12x64xf16> {
  %packed = bufferization.to_tensor %weights restrict :
    memref<2x3x32x8xf16, strided<[768, 256, 8, 1], offset: ?>> to tensor<2x3x32x8xf16>
  %init = tensor.empty() : tensor<24x64xf16>
  // expected-error @+1 {{A100 Prefill packed weight requires a compatible IME GEMM}}
  %raw = linalg.unpack %packed outer_dims_perm = [1, 0]
    inner_dims_pos = [1, 0] inner_tiles = [32, 8] into %init
    {ime.prefill_packed_b} : tensor<2x3x32x8xf16> -> tensor<24x64xf16>
  %result = linalg.matmul ins(%a, %raw : tensor<12x24xf16>, tensor<24x64xf16>)
    outs(%c : tensor<12x64xf16>) -> tensor<12x64xf16>
  return %result : tensor<12x64xf16>
}

// -----

// The shape alone cannot establish contiguity. There is padding between
// panels, so indexing the second one at K*32 would read the wrong elements.
func.func @padded_panels(
    %a: tensor<16x24xf16>,
    %weights: memref<2x3x32x8xf16, strided<[800, 256, 8, 1], offset: ?>>,
    %c: tensor<16x64xf16>) -> tensor<16x64xf16> {
  %packed = bufferization.to_tensor %weights restrict :
    memref<2x3x32x8xf16, strided<[800, 256, 8, 1], offset: ?>> to tensor<2x3x32x8xf16>
  %init = tensor.empty() : tensor<24x64xf16>
  // expected-error @+1 {{A100 Prefill packed weight requires a compatible IME GEMM}}
  %raw = linalg.unpack %packed outer_dims_perm = [1, 0]
    inner_dims_pos = [1, 0] inner_tiles = [32, 8] into %init
    {ime.prefill_packed_b} : tensor<2x3x32x8xf16> -> tensor<24x64xf16>
  %result = linalg.matmul ins(%a, %raw : tensor<16x24xf16>, tensor<24x64xf16>)
    outs(%c : tensor<16x64xf16>) -> tensor<16x64xf16>
  return %result : tensor<16x64xf16>
}

// RUN: buddy-opt %s -eliminate-empty-tensors -empty-tensor-to-alloc-tensor -one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true" -split-input-file -verify-diagnostics

func.func @offline_m_tail(
    %a: tensor<12x24xf16>,
    %w: memref<2x3x32x8xf16, strided<[768, 256, 8, 1], offset: ?>>,
    %c: tensor<12x64xf16>) -> tensor<12x64xf16> {
  %p = bufferization.to_tensor %w restrict :
    memref<2x3x32x8xf16, strided<[768, 256, 8, 1], offset: ?>> to tensor<2x3x32x8xf16>
  %init = tensor.empty() : tensor<24x64xf16>
  // expected-error @+1 {{A100 Prefill packed weight requires a compatible IME GEMM}}
  %raw = linalg.unpack %p outer_dims_perm = [1, 0] inner_dims_pos = [1, 0]
    inner_tiles = [32, 8] into %init {ime.prefill_packed_b}
    : tensor<2x3x32x8xf16> -> tensor<24x64xf16>
  %r = linalg.matmul ins(%a, %raw : tensor<12x24xf16>, tensor<24x64xf16>)
    outs(%c : tensor<12x64xf16>) -> tensor<12x64xf16>
  return %r : tensor<12x64xf16>
}

// -----

func.func @padded_panels(
    %a: tensor<16x24xf16>,
    %w: memref<2x3x32x8xf16, strided<[800, 256, 8, 1], offset: ?>>,
    %c: tensor<16x64xf16>) -> tensor<16x64xf16> {
  %p = bufferization.to_tensor %w restrict :
    memref<2x3x32x8xf16, strided<[800, 256, 8, 1], offset: ?>> to tensor<2x3x32x8xf16>
  %init = tensor.empty() : tensor<24x64xf16>
  // expected-error @+1 {{A100 Prefill packed weight requires a compatible IME GEMM}}
  %raw = linalg.unpack %p outer_dims_perm = [1, 0] inner_dims_pos = [1, 0]
    inner_tiles = [32, 8] into %init {ime.prefill_packed_b}
    : tensor<2x3x32x8xf16> -> tensor<24x64xf16>
  %r = linalg.matmul ins(%a, %raw : tensor<16x24xf16>, tensor<24x64xf16>)
    outs(%c : tensor<16x64xf16>) -> tensor<16x64xf16>
  return %r : tensor<16x64xf16>
}

// LinalgBench: batched C += A B^T.
module {
  func.func @batch_matmul_transpose_b(%a: tensor<16x64x128xf32>, %b: tensor<16x64x128xf32>, %init: tensor<16x64x64xf32>) -> tensor<16x64x64xf32> {
    %0 = linalg.batch_matmul indexing_maps = [
        affine_map<(batch, m, n, k) -> (batch, m, k)>,
        affine_map<(batch, m, n, k) -> (batch, n, k)>,
        affine_map<(batch, m, n, k) -> (batch, m, n)>]
        ins(%a, %b : tensor<16x64x128xf32>, tensor<16x64x128xf32>)
        outs(%init : tensor<16x64x64xf32>) -> tensor<16x64x64xf32>
    return %0 : tensor<16x64x64xf32>
  }
}

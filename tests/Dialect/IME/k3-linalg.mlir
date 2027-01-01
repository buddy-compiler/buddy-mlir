// RUN: buddy-opt %S/../../../examples/IMEDialect/k3_dot_test.mlir -lower-linalg-to-ime="target=k3" | FileCheck %s --check-prefix=TILES
// RUN: buddy-opt %s -lower-linalg-to-ime="target=k3" | FileCheck %s --check-prefix=KEEP
// RUN: buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16 a100-gemm' | FileCheck %s --check-prefix=UNFUSED
// RUN: buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16 a100-gemm fuse-attention patch-embedding' | FileCheck %s --check-prefix=FUSED
// RUN: buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16 a100-gemm fuse-attention patch-embedding' -lower-ime=target=k3 -o /dev/null
// RUN: buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16 a100-gemm fuse-attention patch-embedding matmul-shapes=64x32' | FileCheck %s --check-prefix=UNFUSED

// Native tile sizes must reach the boundary-aware matmul and transposed batch
// paths. FP16 generics use that same path, rather than treating B[K,N] as B[N,K].
// TILES-LABEL: func.func @matmul
// TILES: memref.alloca() : memref<8x16xi8>
// TILES: memref.alloca() : memref<8x16xi8>
// TILES: memref.alloca() : memref<8x8xi32>
// TILES: ime.vmadot
// TILES-LABEL: func.func @generic_matmul
// TILES: memref.alloca() : memref<8x8xf16>
// TILES: ime.vfmadot
// TILES-LABEL: func.func @batch_matmul
// TILES: memref.alloca() : memref<8x16xi8>
// TILES: ime.vmadot

// BatchMatmulTransposeBOp is a C++ specialization of BatchMatmulOp in the new
// LLVM, not a distinct operation name. Ordinary indexing maps must not match
// the transpose-B rewrite or trigger an invalid cast.
func.func @ordinary_batch(%a: memref<2x3x4xi8>, %b: memref<2x4x5xi8>,
                          %c: memref<2x3x5xi32>) {
  linalg.batch_matmul ins(%a, %b : memref<2x3x4xi8>, memref<2x4x5xi8>)
                      outs(%c : memref<2x3x5xi32>)
  return
}
// KEEP-LABEL: func.func @ordinary_batch
// KEEP: linalg.batch_matmul
// KEEP-NOT: ime.vmadot

// Transposed named matmul likewise needs a dedicated packing path.
func.func @transposed_matmul(%a: memref<3x4xi8>, %b: memref<5x4xi8>,
                             %c: memref<3x5xi32>) {
  linalg.matmul indexing_maps = [affine_map<(m,n,k)->(m,k)>,
      affine_map<(m,n,k)->(n,k)>, affine_map<(m,n,k)->(m,n)>]
      ins(%a, %b : memref<3x4xi8>, memref<5x4xi8>)
      outs(%c : memref<3x5xi32>)
  return
}
// KEEP-LABEL: func.func @transposed_matmul
// KEEP: linalg.matmul
// KEEP-NOT: ime.vmadot

#q = affine_map<(b,m,n,k) -> (b,m,k)>
#k = affine_map<(b,m,n,k) -> (b,n,k)>
#s = affine_map<(b,m,n,k) -> (b,m,n)>
#id = affine_map<(b,m,n) -> (b,m,n)>

// UNFUSED-LABEL: func.func @patch_embedding(
// UNFUSED: linalg.conv_2d_nhwc_fhwc
// FUSED-LABEL: func.func @patch_embedding(
// FUSED: ime.gemm_f16 {{.*}}k = 592 : i64
func.func @patch_embedding(%image: memref<8x14x14x3xf16>,
                           %filter: memref<32x14x14x3xf16>,
                           %out: memref<8x1x1x32xf16>) {
  linalg.conv_2d_nhwc_fhwc {dilations = dense<1> : tensor<2xi64>, strides = dense<14> : tensor<2xi64>}
      ins(%image, %filter : memref<8x14x14x3xf16>, memref<32x14x14x3xf16>)
      outs(%out : memref<8x1x1x32xf16>)
  return
}

!scores = memref<2x9x40xf16>
!kv = memref<2x40x40xf16>
!mask = memref<1x9x40xf16, strided<[360,40,1]>>

// Writing an output tile would also overwrite the mask for later tiles.
// FUSED-LABEL: func.func @attention_mask_aliases_output(
// FUSED-NOT: memref.alloca_scope
// FUSED: linalg.softmax dimension(2)
func.func @attention_mask_aliases_output(%q: !scores, %k: !kv,
                                         %v: !kv) -> !scores {
  %zero = arith.constant 0.0 : f16
  %scale = arith.constant 0.25 : f16
  %out = memref.alloc() : !scores
  linalg.fill ins(%scale : f16) outs(%out : !scores)
  %mask = memref.subview %out[0,0,0] [1,9,40] [1,1,1] : !scores to !mask
  %s = memref.alloc() : !scores
  linalg.fill ins(%zero : f16) outs(%s : !scores)
  linalg.batch_matmul indexing_maps = [#q, #k, #s]
      ins(%q, %k : !scores, !kv) outs(%s : !scores)
  %t = memref.alloc() : !scores
  linalg.generic {indexing_maps = [#id, affine_map<(b,m,n)->(0,m,n)>, #id],
                  iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%s, %mask : !scores, !mask) outs(%t : !scores) {
    ^bb0(%x: f16, %bias: f16, %init: f16):
      %y = arith.mulf %x, %scale : f16
      %z = arith.addf %y, %bias : f16
      linalg.yield %z : f16
  }
  %p = memref.alloc() : !scores
  linalg.softmax dimension(2) ins(%t : !scores) outs(%p : !scores)
  linalg.fill ins(%zero : f16) outs(%out : !scores)
  linalg.batch_matmul ins(%p, %v : !scores, !kv) outs(%out : !scores)
  memref.dealloc %s : !scores
  memref.dealloc %t : !scores
  memref.dealloc %p : !scores
  return %out : !scores
}

// UNFUSED-LABEL: func.func @tiled_attention(
// UNFUSED: linalg.softmax dimension(2)
// FUSED-LABEL: func.func @tiled_attention(
// FUSED: memref.alloca_scope
// FUSED: ime.gemm_f16
// FUSED: linalg.softmax dimension(1) ins({{.*}}memref<1x40xf16
// FUSED: ime.gemm_f16
// FUSED: return %
func.func @tiled_attention(%q: !scores, %k: !kv, %v: !kv, %mask: !mask) -> !scores {
  %zero = arith.constant 0.0 : f16
  %scale = arith.constant 0.25 : f16
  %out = memref.alloc() : !scores
  %s = memref.alloc() : !scores
  linalg.fill ins(%zero : f16) outs(%s : !scores)
  linalg.batch_matmul indexing_maps = [#q, #k, #s]
      ins(%q, %k : !scores, !kv) outs(%s : !scores)
  %t = memref.alloc() : !scores
  linalg.generic {indexing_maps = [#id, affine_map<(b,m,n)->(0,m,n)>, #id],
                  iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%s, %mask : !scores, !mask) outs(%t : !scores) {
    ^bb0(%x: f16, %bias: f16, %init: f16):
      %y = arith.mulf %x, %scale : f16
      %z = arith.addf %y, %bias : f16
      linalg.yield %z : f16
  }
  %p = memref.alloc() : !scores
  linalg.softmax dimension(2) ins(%t : !scores) outs(%p : !scores)
  linalg.fill ins(%zero : f16) outs(%out : !scores)
  linalg.batch_matmul ins(%p, %v : !scores, !kv) outs(%out : !scores)
  memref.dealloc %s : !scores
  memref.dealloc %t : !scores
  memref.dealloc %p : !scores
  return %out : !scores
}

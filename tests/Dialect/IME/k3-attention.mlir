// RUN: buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16=true a100-gemm=true' | FileCheck %s --check-prefix=DEFAULT
// RUN: buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16=true a100-gemm=true fuse-attention=true patch-embedding=true' | FileCheck %s --check-prefix=FUSED
// RUN: buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16=true a100-gemm=true fuse-attention=true patch-embedding=true' -lower-ime=target=k3 -o /dev/null
// RUN: buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16=true a100-gemm=true fuse-attention=true matmul-shapes=64x32' | FileCheck %s --check-prefix=DEFAULT

#q = affine_map<(b,m,n,k) -> (b,m,k)>
#k = affine_map<(b,m,n,k) -> (b,n,k)>
#s = affine_map<(b,m,n,k) -> (b,m,n)>
#id = affine_map<(b,m,n) -> (b,m,n)>

// DEFAULT-LABEL: func.func @patch(
// DEFAULT: linalg.conv_2d_nhwc_fhwc
// FUSED-LABEL: func.func @patch(
// FUSED: ime.gemm_f16 {{.*}}k = 592 : i64
func.func @patch(%image: memref<8x14x14x3xf16>, %filter: memref<32x14x14x3xf16>,
                 %out: memref<8x1x1x32xf16>) {
  linalg.conv_2d_nhwc_fhwc {dilations = dense<1> : tensor<2xi64>, strides = dense<14> : tensor<2xi64>}
      ins(%image, %filter : memref<8x14x14x3xf16>, memref<32x14x14x3xf16>)
      outs(%out : memref<8x1x1x32xf16>)
  return
}

!scores = memref<2x9x40xf16>
!kv = memref<2x40x40xf16>
!mask = memref<1x9x40xf16, strided<[360,40,1]>>

// FUSED-LABEL: func.func @mask_alias(
// FUSED-NOT: memref.alloca_scope
// FUSED: linalg.softmax
func.func @mask_alias(%q: !scores, %k: !kv, %v: !kv) -> !scores {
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

// DEFAULT-LABEL: func.func @independent_mask(
// DEFAULT: linalg.softmax
// FUSED-LABEL: func.func @independent_mask(
// FUSED-NOT: linalg.softmax
// FUSED: memref.alloca_scope
// FUSED: return
func.func @independent_mask(%q: !scores, %k: !kv, %v: !kv, %mask: !mask) -> !scores {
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

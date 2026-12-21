// RUN: buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16=true a100-gemm=true' | FileCheck %s --check-prefix=DEFAULT
// RUN: buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16=true a100-gemm=true fuse-attention=true patch-embedding=true' | FileCheck %s --check-prefix=FUSED
// RUN: buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16=true a100-gemm=true fuse-attention=true patch-embedding=true' -lower-ime=target=k3 -o /dev/null
// RUN: buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16=true a100-gemm=true fuse-attention=true matmul-shapes=64x32' | FileCheck %s --check-prefix=DEFAULT

#q = affine_map<(b,m,n,k) -> (b,m,k)>
#k = affine_map<(b,m,n,k) -> (b,n,k)>
#s = affine_map<(b,m,n,k) -> (b,m,n)>
#id = affine_map<(b,m,n) -> (b,m,n)>

// DEFAULT-LABEL: func.func @attention(
// DEFAULT: linalg.softmax
// FUSED-LABEL: func.func @attention(
// FUSED-NOT: linalg.softmax
// FUSED: memref.alloca_scope
// FUSED: math.exp
// FUSED-NOT: linalg.softmax
// FUSED: return
func.func @attention(%q: memref<1x9x40xf16>, %k: memref<1x35x40xf16>,
                     %v: memref<1x35x40xf16>) -> memref<1x9x40xf16> {
  %zero = arith.constant 0.0 : f16
  %scale = arith.constant 0.25 : f16
  %seed = memref.alloc() : memref<1x9x35xf16>
  linalg.fill ins(%zero : f16) outs(%seed : memref<1x9x35xf16>)
  %s = memref.alloc() : memref<1x9x35xf16>
  memref.copy %seed, %s : memref<1x9x35xf16> to memref<1x9x35xf16>
  linalg.batch_matmul indexing_maps = [#q, #k, #s]
      ins(%q, %k : memref<1x9x40xf16>, memref<1x35x40xf16>)
      outs(%s : memref<1x9x35xf16>)
  %t = memref.alloc() : memref<1x9x35xf16>
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%s : memref<1x9x35xf16>) outs(%t : memref<1x9x35xf16>) {
    ^bb0(%x: f16, %init: f16):
      %y = arith.mulf %x, %scale : f16
      linalg.yield %y : f16
  }
  %p = memref.alloc() : memref<1x9x35xf16>
  linalg.softmax dimension(2) ins(%t : memref<1x9x35xf16>)
      outs(%p : memref<1x9x35xf16>)
  %out = memref.alloc() : memref<1x9x40xf16>
  linalg.fill ins(%zero : f16) outs(%out : memref<1x9x40xf16>)
  linalg.batch_matmul ins(%p, %v : memref<1x9x35xf16>, memref<1x35x40xf16>)
      outs(%out : memref<1x9x40xf16>)
  memref.dealloc %seed : memref<1x9x35xf16>
  memref.dealloc %s : memref<1x9x35xf16>
  memref.dealloc %t : memref<1x9x35xf16>
  memref.dealloc %p : memref<1x9x35xf16>
  return %out : memref<1x9x40xf16>
}

// FUSED-LABEL: func.func @accumulate(
// FUSED: linalg.softmax
// FUSED: linalg.fill
// FUSED: linalg.batch_matmul
func.func @accumulate(%q: memref<1x9x40xf16>, %k: memref<1x35x40xf16>,
                     %v: memref<1x35x40xf16>) -> memref<1x9x40xf16> {
  %zero = arith.constant 0.0 : f16
  %scale = arith.constant 0.25 : f16
  %s = memref.alloc() : memref<1x9x35xf16>
  linalg.fill ins(%zero : f16) outs(%s : memref<1x9x35xf16>)
  linalg.batch_matmul indexing_maps = [#q, #k, #s]
      ins(%q, %k : memref<1x9x40xf16>, memref<1x35x40xf16>)
      outs(%s : memref<1x9x35xf16>)
  %t = memref.alloc() : memref<1x9x35xf16>
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%s : memref<1x9x35xf16>) outs(%t : memref<1x9x35xf16>) {
    ^bb0(%x: f16, %init: f16):
      %y = arith.mulf %x, %scale : f16
      linalg.yield %y : f16
  }
  %p = memref.alloc() : memref<1x9x35xf16>
  linalg.softmax dimension(2) ins(%t : memref<1x9x35xf16>)
      outs(%p : memref<1x9x35xf16>)
  %out = memref.alloc() : memref<1x9x40xf16>
  linalg.fill ins(%scale : f16) outs(%out : memref<1x9x40xf16>)
  linalg.batch_matmul ins(%p, %v : memref<1x9x35xf16>, memref<1x35x40xf16>)
      outs(%out : memref<1x9x40xf16>)
  memref.dealloc %s : memref<1x9x35xf16>
  memref.dealloc %t : memref<1x9x35xf16>
  memref.dealloc %p : memref<1x9x35xf16>
  return %out : memref<1x9x40xf16>
}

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

// FUSED-LABEL: func.func @mask_alias(
// FUSED-NOT: memref.alloca_scope
// FUSED: linalg.softmax
func.func @mask_alias(%q: memref<2x9x40xf16>, %k: memref<2x40x40xf16>,
                     %v: memref<2x40x40xf16>) -> memref<2x9x40xf16> {
  %zero = arith.constant 0.0 : f16
  %scale = arith.constant 0.25 : f16
  %out = memref.alloc() : memref<2x9x40xf16>
  linalg.fill ins(%scale : f16) outs(%out : memref<2x9x40xf16>)
  %mask = memref.subview %out[0,0,0] [1,9,40] [1,1,1] : memref<2x9x40xf16> to memref<1x9x40xf16, strided<[360,40,1]>>
  %seed = memref.alloc() : memref<2x9x40xf16>
  linalg.fill ins(%zero : f16) outs(%seed : memref<2x9x40xf16>)
  %s = memref.alloc() : memref<2x9x40xf16>
  memref.copy %seed, %s : memref<2x9x40xf16> to memref<2x9x40xf16>
  linalg.batch_matmul indexing_maps = [#q, #k, #s]
      ins(%q, %k : memref<2x9x40xf16>, memref<2x40x40xf16>)
      outs(%s : memref<2x9x40xf16>)
  %t = memref.alloc() : memref<2x9x40xf16>
  linalg.generic {indexing_maps = [#id, affine_map<(b,m,n)->(0,m,n)>, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%s, %mask : memref<2x9x40xf16>, memref<1x9x40xf16, strided<[360,40,1]>>) outs(%t : memref<2x9x40xf16>) {
    ^bb0(%x: f16, %bias: f16, %init: f16):
      %y = arith.mulf %x, %scale : f16
      %z = arith.addf %y, %bias : f16
      linalg.yield %z : f16
  }
  %p = memref.alloc() : memref<2x9x40xf16>
  linalg.softmax dimension(2) ins(%t : memref<2x9x40xf16>)
      outs(%p : memref<2x9x40xf16>)
  linalg.fill ins(%zero : f16) outs(%out : memref<2x9x40xf16>)
  linalg.batch_matmul ins(%p, %v : memref<2x9x40xf16>, memref<2x40x40xf16>)
      outs(%out : memref<2x9x40xf16>)
  memref.dealloc %seed : memref<2x9x40xf16>
  memref.dealloc %s : memref<2x9x40xf16>
  memref.dealloc %t : memref<2x9x40xf16>
  memref.dealloc %p : memref<2x9x40xf16>
  return %out : memref<2x9x40xf16>
}

// FUSED-LABEL: func.func @independent_mask(
// FUSED-NOT: linalg.softmax
// FUSED: memref.alloca_scope
// FUSED: return
func.func @independent_mask(%q: memref<2x9x40xf16>, %k: memref<2x40x40xf16>,
                     %v: memref<2x40x40xf16>) -> memref<2x9x40xf16> {
  %zero = arith.constant 0.0 : f16
  %scale = arith.constant 0.25 : f16
  %src = memref.alloc() : memref<2x9x40xf16>
  linalg.fill ins(%scale : f16) outs(%src : memref<2x9x40xf16>)
  %mask = memref.subview %src[0,0,0] [1,9,40] [1,1,1] : memref<2x9x40xf16> to memref<1x9x40xf16, strided<[360,40,1]>>
  %out = memref.alloc() : memref<2x9x40xf16>
  %seed = memref.alloc() : memref<2x9x40xf16>
  linalg.fill ins(%zero : f16) outs(%seed : memref<2x9x40xf16>)
  %s = memref.alloc() : memref<2x9x40xf16>
  memref.copy %seed, %s : memref<2x9x40xf16> to memref<2x9x40xf16>
  linalg.batch_matmul indexing_maps = [#q, #k, #s]
      ins(%q, %k : memref<2x9x40xf16>, memref<2x40x40xf16>)
      outs(%s : memref<2x9x40xf16>)
  %t = memref.alloc() : memref<2x9x40xf16>
  linalg.generic {indexing_maps = [#id, affine_map<(b,m,n)->(0,m,n)>, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%s, %mask : memref<2x9x40xf16>, memref<1x9x40xf16, strided<[360,40,1]>>) outs(%t : memref<2x9x40xf16>) {
    ^bb0(%x: f16, %bias: f16, %init: f16):
      %y = arith.mulf %x, %scale : f16
      %z = arith.addf %y, %bias : f16
      linalg.yield %z : f16
  }
  %p = memref.alloc() : memref<2x9x40xf16>
  linalg.softmax dimension(2) ins(%t : memref<2x9x40xf16>)
      outs(%p : memref<2x9x40xf16>)
  linalg.fill ins(%zero : f16) outs(%out : memref<2x9x40xf16>)
  linalg.batch_matmul ins(%p, %v : memref<2x9x40xf16>, memref<2x40x40xf16>)
      outs(%out : memref<2x9x40xf16>)
  memref.dealloc %seed : memref<2x9x40xf16>
  memref.dealloc %s : memref<2x9x40xf16>
  memref.dealloc %t : memref<2x9x40xf16>
  memref.dealloc %p : memref<2x9x40xf16>
  memref.dealloc %src : memref<2x9x40xf16>
  return %out : memref<2x9x40xf16>
}

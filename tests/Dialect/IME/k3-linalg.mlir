// RUN: buddy-opt %S/../../../examples/IMEDialect/k3_dot_test.mlir -lower-linalg-to-ime="target=k3" | FileCheck %s --check-prefix=TILES
// RUN: buddy-opt %s -lower-linalg-to-ime="target=k3" | FileCheck %s --check-prefix=KEEP
// RUN: buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16 a100-gemm' | FileCheck %s --check-prefixes=UNFUSED,OFF,PLAIN
// RUN: buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16 a100-gemm fuse-attention patch-embedding' | FileCheck %s --check-prefix=FUSED
// RUN: buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16 a100-gemm fuse-attention patch-embedding' -lower-ime=target=k3 -lower-vector-softmax-erf -o /dev/null
// RUN: buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16 a100-gemm fuse-attention patch-embedding matmul-shapes=64x32' | FileCheck %s --check-prefix=UNFUSED
// Enable one marked operation at a time. Either must prevent fusion.
// RUN: sed 's|// WRITE-K: ||' %s | buddy-opt '-lower-linalg-to-ime=target=k3 a100-fp16 a100-gemm fuse-attention' | FileCheck %s --check-prefix=OFF
// RUN: sed 's|// ADD: ||;s/truncf %x/truncf %z/' %s | buddy-opt '-lower-linalg-to-ime=target=k3 a100-fp16 a100-gemm fuse-attention' | FileCheck %s --check-prefix=OFF
// RUN: buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16 a100-gemm packed-vector-size=32 matmul-shapes=16x64' | FileCheck %s --check-prefix=PACKED --implicit-check-not=ime.pack_b
// RUN: buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16 a100-gemm packed-vector-size=32 matmul-shapes=16x64' -lower-ime=target=k3 -o /dev/null
// RUN: not buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16 a100-gemv packed-vector-size=32' 2>&1 | FileCheck %s --check-prefix=MIXED
// RUN: not buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16 a100-gemm packed-vector-size=32 matmul-shapes=16x32,16x96' 2>&1 | FileCheck %s --check-prefix=INVALID
// RUN: buddy-opt %s -fuse-attention-softmax -lower-vector-softmax-erf -convert-vector-to-scf | FileCheck %s --check-prefix=SOFTMAX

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

!q = memref<2x9x16xf16>
!k = memref<2x40x16xf16>
!kt = memref<2x16x40xf16>
!wide = memref<2x9x40xf32>

// The key transpose and all full-sized score buffers disappear. Partial
// query and key tiles must still use the original unpadded FP32 row length.
// OFF-LABEL: func.func @wide_softmax(
// OFF: linalg.transpose
// OFF: linalg.softmax dimension(2)
// FUSED-LABEL: func.func @wide_softmax(
// FUSED-NOT: linalg.transpose
// FUSED-NOT: memref<2x9x40x
// FUSED: ime.gemm_f16
// FUSED: arith.extf
// FUSED: linalg.softmax dimension(1) ins({{.*}}memref<1x40xf32>
// FUSED: arith.truncf
// FUSED: ime.gemm_f16
func.func @wide_softmax(%q: !q, %k: !k, %v: !k) -> !q {
  %zero = arith.constant 0.0 : f16
  %scale = arith.constant 0.25 : f16
  %kt = memref.alloc() : !kt
  linalg.transpose ins(%k : !k) outs(%kt : !kt) permutation = [0, 2, 1]
  // WRITE-K: linalg.fill ins(%zero : f16) outs(%k : !k)
  %s = memref.alloc() : !scores
  linalg.fill ins(%zero : f16) outs(%s : !scores)
  linalg.batch_matmul ins(%q, %kt : !q, !kt) outs(%s : !scores)
  %up = memref.alloc() : !wide
  linalg.generic {indexing_maps = [#id, #id],
                  iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%s : !scores) outs(%up : !wide) {
    ^bb0(%x: f16, %init: f32):
      %scaled = arith.mulf %x, %scale : f16
      %y = arith.extf %scaled : f16 to f32
      linalg.yield %y : f32
  }
  %p = memref.alloc() : !wide
  linalg.softmax dimension(2) ins(%up : !wide) outs(%p : !wide)
  %down = memref.alloc() : !scores
  linalg.generic {indexing_maps = [#id, #id],
                  iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%p : !wide) outs(%down : !scores) {
    ^bb0(%x: f32, %init: f16):
      // ADD: %z = arith.addf %x, %x : f32
      %y = arith.truncf %x : f32 to f16
      linalg.yield %y : f16
  }
  %out = memref.alloc() : !q
  linalg.fill ins(%zero : f16) outs(%out : !q)
  linalg.batch_matmul ins(%down, %v : !scores, !k) outs(%out : !q)
  memref.dealloc %kt : !kt
  memref.dealloc %s : !scores
  memref.dealloc %up : !wide
  memref.dealloc %p : !wide
  memref.dealloc %down : !scores
  return %out : !q
}

// GEMV alone cannot consume the multi-row use of the same packed RHS.
// MIXED: cannot lower selected prepacked A100 matmul
// MIXED: linalg.matmul ins(%a, %w : memref<8x16xf16>, memref<16x64xf16,
// Both dense projections read the original allocation, including its offset.
// PACKED-LABEL: func.func @shared
// PACKED: cf.assert
// PACKED: memref.subview
// PACKED: ime.gemm_f16
// PACKED: ime.gemv_f16
// PLAIN-LABEL: func.func @shared
// PLAIN: ime.pack_b
// PLAIN: ime.gemm_f16
func.func @shared(%a: memref<8x16xf16>, %x: memref<1x16xf16>,
                  %w: memref<16x64xf16, strided<[?, ?], offset: ?>>,
                  %c: memref<8x64xf16>, %y: memref<1x64xf16>) {
  linalg.matmul ins(%a, %w : memref<8x16xf16>, memref<16x64xf16, strided<[?, ?], offset: ?>>)
                outs(%c : memref<8x64xf16>)
  linalg.matmul ins(%x, %w : memref<1x16xf16>, memref<16x64xf16, strided<[?, ?], offset: ?>>)
                outs(%y : memref<1x64xf16>)
  return
}

// The row-major tail loop must never process a packed weight.
// PACKED-LABEL: func.func @tail
// PACKED: linalg.matmul
// INVALID: cannot lower selected prepacked A100 matmul
// INVALID-NEXT: linalg.matmul ins(%a, %b
func.func @tail(%a: memref<9x16xf16>, %b: memref<16x32xf16>, %c: memref<9x32xf16>) {
  linalg.matmul ins(%a, %b : memref<9x16xf16>, memref<16x32xf16>)
                outs(%c : memref<9x32xf16>)
  return
}

// The two views share storage. The first projection has a known logical
// K from its LHS, even though the RHS descriptor hides that dimension.
// INVALID: cannot lower selected prepacked A100 matmul
// INVALID-NEXT: linalg.matmul ins(%a, %w
func.func @mixed_views(%a: memref<8x16xf16>, %x: memref<1x16xf16>,
                       %w: memref<?x96xf16>, %c: memref<8x96xf16>,
                       %y: memref<1x96xf16>) {
  %panel = memref.reinterpret_cast %w to offset: [0], sizes: [16, 96], strides: [96, 1]
           : memref<?x96xf16> to memref<16x96xf16>
  linalg.matmul ins(%a, %w : memref<8x16xf16>, memref<?x96xf16>)
                outs(%c : memref<8x96xf16>)
  linalg.matmul ins(%x, %panel : memref<1x16xf16>, memref<16x96xf16>)
                outs(%y : memref<1x96xf16>)
  return
}

// A transposed LHS has M in its last dimension. It must not hide a
// selected static weight from the residual layout check.
// INVALID: cannot lower selected prepacked A100 matmul
// INVALID-NEXT: linalg.matmul indexing_maps
func.func @transposed_a(%a: memref<16x8xf16>, %w: memref<16x96xf16>, %c: memref<8x96xf16>) {
  linalg.matmul indexing_maps = [affine_map<(m,n,k)->(k,m)>,
      affine_map<(m,n,k)->(k,n)>, affine_map<(m,n,k)->(m,n)>]
      ins(%a, %w : memref<16x8xf16>, memref<16x96xf16>)
      outs(%c : memref<8x96xf16>)
  return
}

// SOFTMAX-LABEL: func.func @attention_softmax(
// SOFTMAX: linalg.softmax dimension(1) ins(%arg0
func.func @attention_softmax(%x: tensor<2x32xf32>) -> tensor<2x32xf32> {
  %max = tosa.reduce_max %x axis(1) : (tensor<2x32xf32>) -> tensor<2x1xf32>
  %diff = tosa.sub %x, %max : (tensor<2x32xf32>, tensor<2x1xf32>) -> tensor<2x32xf32>
  %exp = tosa.exp %diff : (tensor<2x32xf32>) -> tensor<2x32xf32>
  %sum = tosa.reduce_sum %exp axis(1) : (tensor<2x32xf32>) -> tensor<2x1xf32>
  %inv = tosa.reciprocal %sum : (tensor<2x1xf32>) -> tensor<2x1xf32>
  %zero = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %p = tosa.mul %exp, %inv, %zero : (tensor<2x32xf32>, tensor<2x1xf32>, tensor<1xi8>) -> tensor<2x32xf32>
  return %p : tensor<2x32xf32>
}

// A partial vector must respect both non-unit strides.
// SOFTMAX-LABEL: func.func @strided_tail(
// SOFTMAX: memref.load %arg0
// SOFTMAX: memref.store {{.*}}, %arg1
func.func @strided_tail(%x: memref<2x35xf32, strided<[70, 2]>>,
                        %y: memref<2x35xf32, strided<[105, 3]>>) {
  linalg.softmax dimension(1) ins(%x : memref<2x35xf32, strided<[70, 2]>>)
    outs(%y : memref<2x35xf32, strided<[105, 3]>>)
  return
}

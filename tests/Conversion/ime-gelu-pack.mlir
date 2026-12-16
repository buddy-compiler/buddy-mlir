// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=64x32 prepacked-gemm-count=2 fuse-gelu-pack=true' | FileCheck %s
// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=64x32 prepacked-gemm-count=2' | FileCheck %s --check-prefix=OFF

#bias = affine_map<(m, k) -> (0, k)>
#id = affine_map<(m, k) -> (m, k)>

// CHECK-LABEL: func.func @private_result
// CHECK-NOT: linalg.generic
// CHECK: scf.parallel
// CHECK: scf.for {{.*}} step %c32
// CHECK: vector.load {{.*}}vector<32xf16>
// CHECK: math.erf {{.*}} : vector<32xf32>
// CHECK: arith.truncf {{.*}} : vector<32xf32> to vector<32xf16>
// CHECK: vector.extract_strided_slice {{.*}} offsets = [0]
// CHECK: vector.store {{.*}}, %[[DST:[a-zA-Z0-9_]+]][
// CHECK: vector.extract_strided_slice {{.*}} offsets = [8]
// CHECK: vector.store {{.*}}, %[[DST]][
// CHECK: vector.extract_strided_slice {{.*}} offsets = [16]
// CHECK: vector.store {{.*}}, %[[DST]][
// CHECK: vector.extract_strided_slice {{.*}} offsets = [24]
// CHECK: vector.store {{.*}}, %[[DST]][
// CHECK: ime.gemm_f16 {{.*}}, %[[DST]],
// CHECK: memref.dealloc %[[DST]]
// OFF-LABEL: func.func @private_result
// OFF: linalg.generic
// OFF: math.erf {{.*}} : f32
// OFF: ime.gemm_f16
func.func @private_result(%x: memref<16x64xf16>, %bias: memref<1x64xf16>,
                          %w: memref<64x32xf16>, %out: memref<16x32xf16>) {
  %a = memref.alloc() : memref<16x64xf16>
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %scale = arith.constant 0.707106769 : f32
  linalg.generic {indexing_maps = [#bias, #id, #id],
                  iterator_types = ["parallel", "parallel"]}
      ins(%bias, %x : memref<1x64xf16>, memref<16x64xf16>)
      outs(%a : memref<16x64xf16>) {
  ^bb0(%b: f16, %v: f16, %dst: f16):
    %sum = arith.addf %b, %v : f16
    %wide = arith.extf %sum : f16 to f32
    %t = arith.mulf %wide, %scale : f32
    %e = math.erf %t : f32
    %s = arith.addf %e, %one : f32
    %h = arith.mulf %wide, %half : f32
    %g = arith.mulf %h, %s : f32
    %r = arith.truncf %g : f32 to f16
    linalg.yield %r : f16
  }
  linalg.matmul ins(%a, %w : memref<16x64xf16>, memref<64x32xf16>) outs(%out : memref<16x32xf16>)
  memref.dealloc %a : memref<16x64xf16>
  return
}

// An observable result cannot be replaced by a packed buffer.
// CHECK-LABEL: func.func @shared_result
// CHECK: linalg.generic
// CHECK: math.erf {{.*}} : f32
// CHECK: ime.gemm_f16
// CHECK: memref.copy
func.func @shared_result(%x: memref<16x64xf16>, %bias: memref<1x64xf16>,
                         %w: memref<64x32xf16>, %out: memref<16x32xf16>,
                         %other: memref<16x64xf16>) {
  %a = memref.alloc() : memref<16x64xf16>
  linalg.generic {indexing_maps = [#bias, #id, #id],
                  iterator_types = ["parallel", "parallel"]}
      ins(%bias, %x : memref<1x64xf16>, memref<16x64xf16>)
      outs(%a : memref<16x64xf16>) {
  ^bb0(%b: f16, %v: f16, %dst: f16):
    %sum = arith.addf %b, %v : f16
    %wide = arith.extf %sum : f16 to f32
    %e = math.erf %wide : f32
    %r = arith.truncf %e : f32 to f16
    linalg.yield %r : f16
  }
  linalg.matmul ins(%a, %w : memref<16x64xf16>, memref<64x32xf16>) outs(%out : memref<16x32xf16>)
  memref.copy %a, %other : memref<16x64xf16> to memref<16x64xf16>
  memref.dealloc %a : memref<16x64xf16>
  return
}

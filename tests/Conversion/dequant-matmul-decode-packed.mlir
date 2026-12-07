// RUN: buddy-opt %s -dequant-matmul-vectorization-decode=vector-size=64 | FileCheck %s
// CHECK: memref.extract_strided_metadata
// CHECK: memref.reinterpret_cast
// CHECK: scf.parallel
// CHECK: scf.for
// CHECK-COUNT-4: vector.fma
// CHECK-NOT: linalg.matmul
// CHECK: return
#id = affine_map<(k, n) -> (k, n)>
#scale = affine_map<(k, n) -> (0, n)>
func.func @decode(%a: memref<1x128xf16>, %w: memref<128x2048xi8>,
                  %s: memref<1x2048xf16>, %out: memref<1x2048xf16>) {
  %cast = memref.alloc() : memref<128x2048xf16>
  %scaled = memref.alloc() : memref<128x2048xf16>
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%w : memref<128x2048xi8>) outs(%cast : memref<128x2048xf16>) {
    ^bb0(%x: i8, %dst: f16):
      %f = arith.sitofp %x : i8 to f16
      linalg.yield %f : f16
  }
  linalg.generic {indexing_maps = [#id, #scale, #id], iterator_types = ["parallel", "parallel"]}
      ins(%cast, %s : memref<128x2048xf16>, memref<1x2048xf16>) outs(%scaled : memref<128x2048xf16>) {
    ^bb0(%x: f16, %scale: f16, %dst: f16):
      %f = arith.mulf %x, %scale : f16
      linalg.yield %f : f16
  }
  linalg.matmul {buddy.packed_panel = 64 : i64} ins(%a, %scaled : memref<1x128xf16>, memref<128x2048xf16>) outs(%out : memref<1x2048xf16>)
  memref.dealloc %scaled : memref<128x2048xf16>
  memref.dealloc %cast : memref<128x2048xf16>
  return
}

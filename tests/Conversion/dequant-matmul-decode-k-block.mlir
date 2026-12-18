// RUN: buddy-opt %s '-dequant-matmul-vectorization-decode=vector-size=8 k-block=4' | FileCheck %s --check-prefix=BLOCK
// RUN: buddy-opt %s '-dequant-matmul-vectorization-decode=vector-size=8 k-block=3' | FileCheck %s --check-prefix=PLAIN
// RUN: buddy-opt %s '-dequant-matmul-vectorization-decode=vector-size=8 k-block=4 max-block-columns=32' | FileCheck %s --check-prefix=LIMIT

#id = affine_map<(k, n) -> (k, n)>
#scale = affine_map<(k, n) -> (0, n)>
func.func @decode(%a: memref<1x16xf16>, %w: memref<16x512xi8>,
                  %s: memref<1x512xf16>, %out: memref<1x512xf16>) {
  %cast = memref.alloc() : memref<16x512xf16>
  %scaled = memref.alloc() : memref<16x512xf16>
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%w : memref<16x512xi8>) outs(%cast : memref<16x512xf16>) {
    ^bb0(%x: i8, %dst: f16):
      %f = arith.sitofp %x : i8 to f16
      linalg.yield %f : f16
  }
  linalg.generic {indexing_maps = [#id, #scale, #id], iterator_types = ["parallel", "parallel"]}
      ins(%cast, %s : memref<16x512xf16>, memref<1x512xf16>) outs(%scaled : memref<16x512xf16>) {
    ^bb0(%x: f16, %scale: f16, %dst: f16):
      %f = arith.mulf %x, %scale : f16
      linalg.yield %f : f16
  }
  linalg.matmul ins(%a, %scaled : memref<1x16xf16>, memref<16x512xf16>) outs(%out : memref<1x512xf16>)
  memref.dealloc %scaled : memref<16x512xf16>
  memref.dealloc %cast : memref<16x512xf16>
  return
}
// BLOCK: scf.parallel
// BLOCK: %[[TILE:.*]] = memref.alloc() : memref<64xf32>
// BLOCK: vector.load %[[TILE]]
// BLOCK: vector.fma
// BLOCK: vector.store {{.*}}, %[[TILE]]
// BLOCK: arith.truncf
// BLOCK: memref.dealloc %[[TILE]]
// PLAIN: scf.parallel
// PLAIN-NOT: memref.alloc
// PLAIN: vector.fma
// PLAIN-NOT: memref.alloc
// PLAIN: return
// LIMIT: scf.parallel
// LIMIT: memref.alloc() : memref<32xf32>

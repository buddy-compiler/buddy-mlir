// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=64x64 prepacked-gemm-count=1' | FileCheck %s --check-prefix=PACKED
// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=64x64 prepacked-gemm-count=1' -lower-ime=target=k3 | FileCheck %s --check-prefix=DOUBLE
// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=64x64' | FileCheck %s --check-prefix=DEFAULT
// RUN: not buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=64x64 prepacked-gemm-count=2' 2>&1 | FileCheck %s --check-prefix=BAD

// A 32-column panel is a view of the exported weights. Keep the offset
// from the original memref and leave the single-row classifier alone.
func.func @projection(%a: memref<16x64xf16>,
                      %b: memref<64x64xf16, strided<[64, 1], offset: ?>>,
                      %out: memref<16x64xf16>, %x: memref<1x64xf16>,
                      %w: memref<64x64xf16>, %y: memref<1x64xf16>) {
  linalg.matmul ins(%a, %b : memref<16x64xf16>, memref<64x64xf16, strided<[64, 1], offset: ?>>)
                outs(%out : memref<16x64xf16>)
  linalg.matmul ins(%x, %w : memref<1x64xf16>, memref<64x64xf16>)
                outs(%y : memref<1x64xf16>)
  return
}

// PACKED-NOT: ime.pack_b_f16
// PACKED: memref.reinterpret_cast
// PACKED-SAME: sizes: [2048]
// PACKED: ime.gemm_f16
// PACKED-SAME: tile_m = 16
// PACKED: linalg.matmul
// DEFAULT: ime.pack_b_f16
// DEFAULT: ime.gemm_f16
// BAD: prepacked GEMM count mismatch: expected 2, lowered 1
// DOUBLE: vl4re16.v v8
// DOUBLE-SAME: vl4re16.v v12
// DOUBLE-SAME: 0x9e834c2b
// DOUBLE-SAME: 0x9ef1cf2b

// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=64x256 prepacked-gemm-count=3 paired-gemm-shape=64x256 stage-gemm-weights=true' | FileCheck %s
// RUN: not buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true stage-gemm-weights=true' 2>&1 | FileCheck %s --check-prefix=BAD

// BAD: stage-gemm-weights requires prepacked GEMM panels
memref.global "private" constant @zero : memref<32x256xf16> = dense<0.0>

// Consecutive projections into fresh buffers can reuse the packed input.
// A store to the source must force a new pack. Without TCM both workers
// in each pair need to revert to the shared panel and alternate row tiles.
// CHECK-LABEL: func.func @projections
// CHECK: %[[PACK:.*]] = memref.alloc() : memref<2048xf16>
// CHECK: vector.store {{.*}}, %[[PACK]]
// CHECK: scf.parallel {{.*}} to (%c8) step (%c1)
// CHECK: {{(func\.)?}}call @buddy_spacemit_tcm_worker_panel
// CHECK: %[[OK:.*]] = arith.cmpi eq
// CHECK: arith.select %[[OK]]
// CHECK: scf.if %[[OK]]
// CHECK: vector.load {{.*}}vector<512xf16>
// CHECK: vector.store {{.*}}vector<512xf16>
// CHECK: } else {
// CHECK: scf.yield
// CHECK: ime.gemm_f16 {{.*}}, %[[PACK]],
// CHECK-NOT: memref.dealloc %[[PACK]]
// CHECK-NOT: vector.load {{.*}}vector<8xf16>
// CHECK: ime.gemm_f16 {{.*}}, %[[PACK]],
// CHECK: memref.dealloc %[[PACK]]
// CHECK: memref.store
// CHECK: vector.load {{.*}}vector<8xf16>
// CHECK: ime.gemm_f16
func.func @projections(%x: memref<32x64xf16>, %b: memref<64x256xf16>,
                       %c: memref<64x256xf16>, %v: f16)
    -> (memref<32x256xf16>, memref<32x256xf16>, memref<32x256xf16>) {
  %zero = memref.get_global @zero : memref<32x256xf16>
  %i = arith.constant 0 : index
  %q = memref.alloc() : memref<32x256xf16>
  memref.copy %zero, %q : memref<32x256xf16> to memref<32x256xf16>
  linalg.matmul ins(%x, %b : memref<32x64xf16>, memref<64x256xf16>) outs(%q : memref<32x256xf16>)
  %k = memref.alloc() : memref<32x256xf16>
  memref.copy %zero, %k : memref<32x256xf16> to memref<32x256xf16>
  linalg.matmul ins(%x, %c : memref<32x64xf16>, memref<64x256xf16>) outs(%k : memref<32x256xf16>)
  memref.store %v, %x[%i, %i] : memref<32x64xf16>
  %y = memref.alloc() : memref<32x256xf16>
  memref.copy %zero, %y : memref<32x256xf16> to memref<32x256xf16>
  linalg.matmul ins(%x, %c : memref<32x64xf16>, memref<64x256xf16>) outs(%y : memref<32x256xf16>)
  return %q, %k, %y : memref<32x256xf16>, memref<32x256xf16>, memref<32x256xf16>
}

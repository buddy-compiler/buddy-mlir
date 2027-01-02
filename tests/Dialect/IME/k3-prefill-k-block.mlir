// RUN: buddy-opt %s -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true gemm-k-block=256" | FileCheck %s
// RUN: buddy-opt %s -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true gemm-k-block=256" -lower-ime="target=k3" | FileCheck %s --check-prefix=LOWER

// An 8-element K tail has its own packing shape. Partial sums stay F32 across
// both IME calls, including when C starts with a nonzero value.
func.func @tail(%a: memref<16x264xf16>, %b: memref<264x32xf16>,
                %c: memref<16x32xf16>) {
  linalg.matmul ins(%a, %b : memref<16x264xf16>, memref<264x32xf16>)
                outs(%c : memref<16x32xf16>)
  return
}
// CHECK-LABEL: func.func @tail
// CHECK: call @buddy_spacemit_acquire_panels
// CHECK: arith.extf
// CHECK: ime.pack_b_f16 {{.*}}k = 256
// CHECK: ime.gemm_f16 {{.*}}k = 256
// CHECK: ime.pack_b_f16 {{.*}}k = 8
// CHECK: ime.gemm_f16 {{.*}}k = 8
// CHECK: arith.truncf
// CHECK: call @buddy_spacemit_release_panels
// LOWER-LABEL: func.func @tail
// LOWER: llvm.inline_asm {{.*}}vl2re32.v v16{{.*}}smt.vfwmadot{{.*}}vs2r.v v16

// Only the first eight rows use blocked IME. The ninth row still uses
// the full vector reduction, even when K also has a short final block.
func.func @row_and_k_tail(%a: memref<9x264xf16>, %b: memref<264x32xf16>,
                          %c: memref<9x32xf16>) {
  linalg.matmul ins(%a, %b : memref<9x264xf16>, memref<264x32xf16>)
                outs(%c : memref<9x32xf16>)
  return
}
// CHECK-LABEL: func.func @row_and_k_tail
// CHECK: memref.alloc() : memref<4x64xf32>
// CHECK: ime.gemm_f16 {{.*}}k = 256
// CHECK: ime.gemm_f16 {{.*}}k = 8
// CHECK: call @buddy_spacemit_release_panels
// CHECK: vector.fma {{.*}} : vector<32xf32>
// CHECK: vector.store {{.*}} : memref<9x32xf16>, vector<32xf16>
// LOWER-LABEL: func.func @row_and_k_tail
// LOWER: llvm.inline_asm {{.*}}smt.vfwmadot
// LOWER: vector.fma

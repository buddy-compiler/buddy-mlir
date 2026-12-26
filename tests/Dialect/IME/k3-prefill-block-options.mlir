// RUN: buddy-opt %s -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true" | FileCheck %s
// RUN: buddy-opt %s -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true gemm-k-block=256 gemm-double-buffer=true" | FileCheck %s
// RUN: not buddy-opt %s -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true gemm-k-block=12" 2>&1 | FileCheck %s --check-prefix=BAD-K
// RUN: not buddy-opt %s -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true gemm-double-buffer=true" 2>&1 | FileCheck %s --check-prefix=NO-K
// BAD-K: gemm-k-block requires a100-gemm and a nonnegative multiple of 8
// NO-K: gemm-double-buffer requires gemm-k-block

// A single full panel must not introduce a dependency on the TCM runtime.
// CHECK-NOT: buddy_spacemit_acquire_panels
// CHECK-LABEL: func.func @one_panel
// CHECK-NOT: buddy_spacemit_acquire_panels
// CHECK: ime.pack_b_f16 {{.*}}k = 256
// CHECK: ime.gemm_f16 {{.*}}k = 256
// CHECK-NOT: buddy_spacemit_release_panels
// CHECK: return
func.func @one_panel(%a: memref<8x256xf16>, %b: memref<256x32xf16>,
                     %c: memref<8x32xf16>) {
  linalg.matmul ins(%a, %b : memref<8x256xf16>, memref<256x32xf16>)
                outs(%c : memref<8x32xf16>)
  return
}

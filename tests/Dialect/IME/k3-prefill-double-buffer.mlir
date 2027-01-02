// RUN: buddy-opt %s -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true gemm-k-block=256 gemm-double-buffer=true" | FileCheck %s
// RUN: buddy-opt %s -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true gemm-k-block=256 gemm-double-buffer=true" -lower-ime="target=k3" | FileCheck %s --check-prefix=LLVM

// 80 rows divide the 32 K8 tiles of the next panel across 10 GEMMs.
// The final 8-element tail is staged during one row only.
func.func @mixed(%a: memref<80x776xf16>, %b: memref<776x64xf16>, %c: memref<80x64xf16>) {
  linalg.matmul ins(%a, %b : memref<80x776xf16>, memref<776x64xf16>) outs(%c : memref<80x64xf16>)
  return
}
// CHECK-LABEL: func.func @mixed
// CHECK: arith.constant 2 : i64
// CHECK: call @buddy_spacemit_acquire_panels
// CHECK: memref.view
// CHECK: memref.view
// CHECK: ime.pack_b_f16 {{.*}}k = 256
// CHECK: scf.for {{.*}}iter_args
// CHECK: ime.gemm_f16 {{.*}}k = 256
// CHECK: ime.pack_b_f16 {{.*}}k = 32
// CHECK: ime.gemm_f16 {{.*}}k = 256
// CHECK: ime.pack_b_f16 {{.*}}k = 24
// CHECK: scf.yield
// CHECK: ime.gemm_f16 {{.*}}k = 256
// CHECK: ime.pack_b_f16 {{.*}}k = 8
// CHECK: ime.gemm_f16 {{.*}}k = 8
// CHECK: arith.truncf
// CHECK: call @buddy_spacemit_release_panels
// LLVM-LABEL: func.func @mixed
// LLVM: llvm.inline_asm {{.*}}smt.vfwmadot

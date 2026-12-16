// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=64x64' | FileCheck %s
// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=64x64' -lower-ime=target=k3 | FileCheck %s --check-prefix=ASM

memref.global "private" constant @zeros : memref<8x64xf16> = dense<0.0>
memref.global "private" constant @ones : memref<8x64xf16> = dense<1.0>

// CHECK-LABEL: func.func @zero
// CHECK-NOT: memref.copy
// CHECK: ime.gemm_f16
// CHECK-SAME: zero_init = true
// ASM-LABEL: func.func @zero
// ASM: vmv.v.i v16, 0
// ASM-NOT: vluxei32.v
// ASM: vsetvli t0, zero, e64, m1
// ASM-SAME: vsuxei32.v v8, (t0), v4
func.func @zero(%a: memref<8x64xf16>, %b: memref<64x64xf16>) -> memref<8x64xf16> {
  %c = memref.get_global @zeros : memref<8x64xf16>
  %out = memref.alloc() : memref<8x64xf16>
  memref.copy %c, %out : memref<8x64xf16> to memref<8x64xf16>
  linalg.matmul ins(%a, %b : memref<8x64xf16>, memref<64x64xf16>) outs(%out : memref<8x64xf16>)
  return %out : memref<8x64xf16>
}

// CHECK-LABEL: func.func @accumulate
// CHECK: memref.copy
// CHECK: ime.gemm_f16
// CHECK-NOT: zero_init = true
// ASM-LABEL: func.func @accumulate
// ASM: vluxei32.v
func.func @accumulate(%a: memref<8x64xf16>, %b: memref<64x64xf16>) -> memref<8x64xf16> {
  %c = memref.get_global @ones : memref<8x64xf16>
  %out = memref.alloc() : memref<8x64xf16>
  memref.copy %c, %out : memref<8x64xf16> to memref<8x64xf16>
  linalg.matmul ins(%a, %b : memref<8x64xf16>, memref<64x64xf16>) outs(%out : memref<8x64xf16>)
  return %out : memref<8x64xf16>
}

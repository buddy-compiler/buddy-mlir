// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true fold-gemm-zero-init=true pair-gemm-rows=true' | FileCheck %s
// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true fold-gemm-zero-init=true pair-gemm-rows=true' -lower-ime=target=k3 | FileCheck %s --check-prefix=ASM
// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true fold-gemm-zero-init=true' | FileCheck %s --check-prefix=OFF --implicit-check-not=pair_rows
// RUN: not buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true pair-gemm-rows=true' 2>&1 | FileCheck %s --check-prefix=BAD
// BAD: A100 FP16 kernels require target=k3 and compatible kernel options
// OFF: ime.gemm_f16 {{.*}}zero_init

memref.global "private" constant @z24 : memref<24x32xf16> = dense<0.0>
memref.global "private" constant @z16 : memref<16x32xf16> = dense<0.0>
memref.global "private" constant @z8 : memref<8x32xf16> = dense<0.0>

// CHECK-LABEL: func.func @tail(
// CHECK: %[[END:.*]] = arith.constant 16 : index
// CHECK: ime.pack_b_f16
// CHECK: scf.for %[[ROW:.*]] = {{.*}} to %[[END]] step %[[END]]
// CHECK: ime.gemm_f16 {{.*}}, %[[B:[a-zA-Z0-9_]+]], %[[ROW]], {{.*}}pair_rows, zero_init
// CHECK: }
// CHECK: ime.gemm_f16 {{.*}}, %[[B]], %[[END]], {{.*}}n = 32 : i64, zero_init
// CHECK: memref.dealloc %[[B]]
// CHECK-NOT: ime.gemm_f16
// CHECK: return
// ASM-LABEL: func.func @tail(
// ASM: vmv.v.i v30, 0
// ASM-SAME: li t5, 256
// ASM-SAME: vle16.v v6, (t5)
// ASM-SAME: vle16.v v8, (t6)
// ASM-SAME: .word 0x9e81482b
// ASM-SAME: .word 0x9ee14b2b
// ASM-NOT: vle16.v
// ASM-SAME: .word 0x9e834c2b
// ASM-SAME: .word 0x9ee34f2b
// ASM-SAME: slli t5, $4, 3
// ASM-SAME: vfncvt.f.f.w v6, v30
// ASM-SAME: ~{v31}
// ASM: .word 0x9e81482b
// ASM-NOT: .word 0x9e834c2b
// ASM: return
func.func @tail(%a: memref<24x16xf16>, %b: memref<16x32xf16>) -> memref<24x32xf16> {
  %z = memref.get_global @z24 : memref<24x32xf16>
  %c = memref.alloc() : memref<24x32xf16>
  memref.copy %z, %c : memref<24x32xf16> to memref<24x32xf16>
  linalg.matmul ins(%a, %b : memref<24x16xf16>, memref<16x32xf16>) outs(%c : memref<24x32xf16>)
  return %c : memref<24x32xf16>
}

// CHECK-LABEL: func.func @full(
// CHECK: ime.gemm_f16 {{.*}}pair_rows, zero_init
// CHECK-NOT: ime.gemm_f16
// CHECK: return
func.func @full(%a: memref<16x16xf16>, %b: memref<16x32xf16>) -> memref<16x32xf16> {
  %z = memref.get_global @z16 : memref<16x32xf16>
  %c = memref.alloc() : memref<16x32xf16>
  memref.copy %z, %c : memref<16x32xf16> to memref<16x32xf16>
  linalg.matmul ins(%a, %b : memref<16x16xf16>, memref<16x32xf16>) outs(%c : memref<16x32xf16>)
  return %c : memref<16x32xf16>
}

// CHECK-LABEL: func.func @small(
// CHECK: ime.gemm_f16 {{.*}}n = 32 : i64, zero_init
// CHECK-NOT: ime.gemm_f16
// CHECK: return
func.func @small(%a: memref<8x16xf16>, %b: memref<16x32xf16>) -> memref<8x32xf16> {
  %z = memref.get_global @z8 : memref<8x32xf16>
  %c = memref.alloc() : memref<8x32xf16>
  memref.copy %z, %c : memref<8x32xf16> to memref<8x32xf16>
  linalg.matmul ins(%a, %b : memref<8x16xf16>, memref<16x32xf16>) outs(%c : memref<8x32xf16>)
  return %c : memref<8x32xf16>
}

// CHECK-LABEL: func.func @accumulate(
// CHECK: ime.gemm_f16 {{.*}}n = 32 : i64}
// CHECK-NOT: ime.gemm_f16
// CHECK: return
func.func @accumulate(%a: memref<16x16xf16>, %b: memref<16x32xf16>, %c: memref<16x32xf16>) {
  linalg.matmul ins(%a, %b : memref<16x16xf16>, memref<16x32xf16>) outs(%c : memref<16x32xf16>)
  return
}

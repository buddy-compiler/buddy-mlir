// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true fold-gemm-zero-init=true' | FileCheck %s
// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true' | FileCheck %s --check-prefix=OFF
// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true fold-gemm-zero-init=true' -lower-ime=target=k3 | FileCheck %s --check-prefix=ASM
// RUN: not buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true fold-gemm-zero-init=true' 2>&1 | FileCheck %s --check-prefix=BAD
// BAD: A100 FP16 kernels require target=k3 and compatible kernel options

memref.global "private" constant @zeros : memref<8x32xf16> = dense<0.0>
memref.global "private" constant @negative : memref<8x32xf16> = dense<-0.0>
memref.global "private" constant @ones : memref<8x32xf16> = dense<1.0>
memref.global "private" @mutable : memref<8x32xf16> = dense<0.0>

// CHECK-LABEL: func.func @fresh(
// CHECK-NOT: memref.copy
// CHECK: ime.gemm_f16 {{.*}}zero_init
// OFF-LABEL: func.func @fresh(
// OFF: memref.copy
// OFF: ime.gemm_f16
// OFF-NOT: zero_init
// OFF: return
// ASM-LABEL: func.func @fresh(
// ASM: vmv.v.i v16, 0
// ASM-SAME: vmv.v.i v22, 0
// ASM-NOT: vluxei32.v
// ASM: vsuxei32.v
func.func @fresh(%a: memref<8x16xf16>, %b: memref<16x32xf16>) -> memref<8x32xf16> {
  %z = memref.get_global @zeros : memref<8x32xf16>
  %c = memref.alloc() : memref<8x32xf16>
  memref.copy %z, %c : memref<8x32xf16> to memref<8x32xf16>
  linalg.matmul ins(%a, %b : memref<8x16xf16>, memref<16x32xf16>) outs(%c : memref<8x32xf16>)
  return %c : memref<8x32xf16>
}

// CHECK-LABEL: func.func @keep_negative(
// CHECK: memref.copy
// CHECK: ime.gemm_f16
// CHECK-NOT: zero_init
// CHECK: return
// ASM-LABEL: func.func @keep_negative(
// ASM: vluxei32.v
// ASM-SAME: vfwcvt.f.f.v
func.func @keep_negative(%a: memref<8x16xf16>, %b: memref<16x32xf16>) -> memref<8x32xf16> {
  %z = memref.get_global @negative : memref<8x32xf16>
  %c = memref.alloc() : memref<8x32xf16>
  memref.copy %z, %c : memref<8x32xf16> to memref<8x32xf16>
  linalg.matmul ins(%a, %b : memref<8x16xf16>, memref<16x32xf16>) outs(%c : memref<8x32xf16>)
  return %c : memref<8x32xf16>
}

// CHECK-LABEL: func.func @keep_ones(
// CHECK: memref.copy
// CHECK: ime.gemm_f16
// CHECK-NOT: zero_init
// CHECK: return
func.func @keep_ones(%a: memref<8x16xf16>, %b: memref<16x32xf16>) -> memref<8x32xf16> {
  %z = memref.get_global @ones : memref<8x32xf16>
  %c = memref.alloc() : memref<8x32xf16>
  memref.copy %z, %c : memref<8x32xf16> to memref<8x32xf16>
  linalg.matmul ins(%a, %b : memref<8x16xf16>, memref<16x32xf16>) outs(%c : memref<8x32xf16>)
  return %c : memref<8x32xf16>
}

// CHECK-LABEL: func.func @keep_mutable(
// CHECK: memref.copy
// CHECK: ime.gemm_f16
// CHECK-NOT: zero_init
// CHECK: return
func.func @keep_mutable(%a: memref<8x16xf16>, %b: memref<16x32xf16>) -> memref<8x32xf16> {
  %z = memref.get_global @mutable : memref<8x32xf16>
  %c = memref.alloc() : memref<8x32xf16>
  memref.copy %z, %c : memref<8x32xf16> to memref<8x32xf16>
  linalg.matmul ins(%a, %b : memref<8x16xf16>, memref<16x32xf16>) outs(%c : memref<8x32xf16>)
  return %c : memref<8x32xf16>
}

// CHECK-LABEL: func.func @modified(
// CHECK: memref.copy
// CHECK: ime.gemm_f16
// CHECK-NOT: zero_init
// CHECK: return
func.func @modified(%a: memref<8x16xf16>, %b: memref<16x32xf16>) -> memref<8x32xf16> {
  %z = memref.get_global @zeros : memref<8x32xf16>
  %c = memref.alloc() : memref<8x32xf16>
  memref.copy %z, %c : memref<8x32xf16> to memref<8x32xf16>
  %i = arith.constant 0 : index
  %v = arith.constant 2.0 : f16
  memref.store %v, %c[%i, %i] : memref<8x32xf16>
  linalg.matmul ins(%a, %b : memref<8x16xf16>, memref<16x32xf16>) outs(%c : memref<8x32xf16>)
  return %c : memref<8x32xf16>
}

// CHECK-LABEL: func.func @argument(
// CHECK: memref.copy
// CHECK: ime.gemm_f16
// CHECK-NOT: zero_init
// CHECK: return
func.func @argument(%a: memref<8x16xf16>, %b: memref<16x32xf16>, %c: memref<8x32xf16>) -> memref<8x32xf16> {
  %z = memref.get_global @zeros : memref<8x32xf16>
  memref.copy %z, %c : memref<8x32xf16> to memref<8x32xf16>
  linalg.matmul ins(%a, %b : memref<8x16xf16>, memref<16x32xf16>) outs(%c : memref<8x32xf16>)
  return %c : memref<8x32xf16>
}

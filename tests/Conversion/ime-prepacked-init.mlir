// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=16x32 prepacked-gemm-count=1 fold-gemm-zero-init=true pair-gemm-rows=true' | FileCheck %s

// Dynamic strides need checks, but inserting them must not hide the zero copy.
// CHECK-LABEL: func.func @packed_init(
// CHECK-NOT: memref.copy
// CHECK-COUNT-2: cf.assert
// CHECK: memref.collapse_shape
// CHECK: memref.subview
// CHECK: ime.gemm_f16 {{.*}}pair_rows, zero_init
memref.global "private" constant @zeros : memref<16x32xf16> = dense<0.0>
func.func @packed_init(%a: memref<16x16xf16>, %b: memref<16x32xf16, strided<[?, ?], offset: ?>> {buddy.ime_n32k8}) -> memref<16x32xf16> {
  %z = memref.get_global @zeros : memref<16x32xf16>
  %c = memref.alloc() : memref<16x32xf16>
  memref.copy %z, %c : memref<16x32xf16> to memref<16x32xf16>
  linalg.matmul ins(%a, %b : memref<16x16xf16>, memref<16x32xf16, strided<[?, ?], offset: ?>>)
    outs(%c : memref<16x32xf16>)
  return %c : memref<16x32xf16>
}

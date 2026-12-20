// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=16x32 prepacked-gemm-count=1' | FileCheck %s
// RUN: not buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=16x32' 2>&1 | FileCheck %s --check-prefix=COUNT
// RUN: not buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=16x64 prepacked-gemm-count=1' 2>&1 | FileCheck %s --check-prefix=MISS
// COUNT: packed IME weight count mismatch
// MISS: packed IME weight was not lowered

// CHECK-LABEL: func.func @packed
// CHECK-NOT: ime.pack_b_f16
// CHECK: memref.collapse_shape
// CHECK: memref.subview
// CHECK-NOT: ime.pack_b_f16
// CHECK: ime.gemm_f16
func.func @packed(%a: memref<8x16xf16>,
                  %b: memref<16x32xf16, strided<[32, 1], offset: ?>> {buddy.ime_n32k8},
                  %c: memref<8x32xf16>) {
  linalg.matmul ins(%a, %b : memref<8x16xf16>, memref<16x32xf16, strided<[32, 1], offset: ?>>)
    outs(%c : memref<8x32xf16>)
  return
}

// Same dimensions, regular RHS.
// CHECK-LABEL: func.func @plain
// CHECK: ime.pack_b_f16
// CHECK: ime.gemm_f16
func.func @plain(%a: memref<8x16xf16>, %b: memref<16x32xf16>, %c: memref<8x32xf16>) {
  linalg.matmul ins(%a, %b : memref<8x16xf16>, memref<16x32xf16>)
    outs(%c : memref<8x32xf16>)
  return
}

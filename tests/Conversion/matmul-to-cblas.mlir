// RUN: buddy-opt %s -matmul-to-cblas | FileCheck %s

// CHECK: func.func private @buddy_cblas_sgemm
// CHECK-LABEL: func.func @row_major
// CHECK: call @buddy_cblas_sgemm
func.func @row_major(%a: memref<8x16xf32>, %b: memref<16x32xf32>,
                     %c: memref<8x32xf32, strided<[40, 1], offset: ?>>) {
  linalg.matmul ins(%a, %b : memref<8x16xf32>, memref<16x32xf32>)
                outs(%c : memref<8x32xf32, strided<[40, 1], offset: ?>>)
  return
}

// CHECK-LABEL: func.func @strided_columns
// CHECK: linalg.matmul
func.func @strided_columns(%a: memref<8x16xf32, strided<[32, 2]>>,
                           %b: memref<16x32xf32>, %c: memref<8x32xf32>) {
  linalg.matmul ins(%a, %b : memref<8x16xf32, strided<[32, 2]>>, memref<16x32xf32>)
                outs(%c : memref<8x32xf32>)
  return
}

// CHECK-LABEL: func.func @attention
// CHECK: call @buddy_cblas_batch_sgemm
func.func @attention(%a: memref<4x8x16xf32>, %b: memref<4x16x32xf32>,
                     %c: memref<4x8x32xf32>) {
  linalg.batch_matmul ins(%a, %b : memref<4x8x16xf32>, memref<4x16x32xf32>)
                      outs(%c : memref<4x8x32xf32>)
  return
}

// RUN: buddy-opt %s -lower-linalg-to-vir \
// RUN:     -lower-vir-to-vector='use-scalable=true rvv-vlen=128' | FileCheck %s
// RUN: buddy-opt %s -lower-linalg-to-vir -lower-vir-to-vector='rvv-vlen=128' \
// RUN: | FileCheck %s

// A matmul of dynamic shape: M and K (the loop bounds) are taken before the
// vir.set_vl region, as lower-vir-to-vector lowers the ops of the region.
// CHECK-LABEL: func.func @dynamic
// CHECK: %[[M:.*]] = memref.dim %{{.*}}, %c0
// CHECK: %[[K:.*]] = memref.dim %{{.*}}, %c1
// CHECK: affine.for %{{.*}} = 0 to %[[M]]
// CHECK: affine.for %{{.*}} = 0 to %[[K]]
func.func @dynamic(%a: memref<?x?xf32>, %b: memref<?x?xf32>, %c: memref<?x?xf32>) {
  linalg.matmul ins(%a, %b : memref<?x?xf32>, memref<?x?xf32>)
                outs(%c : memref<?x?xf32>)
  return
}

// Transposing A moves the reduction dimension from position 2 to 1.
// Keep the batch, row and reduction bounds alive through vector lowering.
// CHECK-LABEL: func.func @batch_transpose_a(
// CHECK-SAME: %[[A:[^:]+]]: memref<?x?x?xf32>, %{{[^:]+}}: memref<?x?x?xf32>, %[[C:[^:]+]]:
// CHECK-DAG: %[[BATCH:[^ ]+]] = memref.dim %[[C]], %c0
// CHECK-DAG: %[[ROWS:[^ ]+]] = memref.dim %[[C]], %c1
// CHECK-DAG: %[[REDUCTION:[^ ]+]] = memref.dim %[[A]], %c1
// CHECK: affine.for %{{.*}} = 0 to %[[BATCH]]
// CHECK: affine.for %{{.*}} = 0 to %[[ROWS]]
// CHECK: affine.for %{{.*}} = 0 to %[[REDUCTION]]
func.func @batch_transpose_a(%a: memref<?x?x?xf32>, %b: memref<?x?x?xf32>, %c: memref<?x?x?xf32>) {
  linalg.batch_matmul indexing_maps = [
      affine_map<(b, m, n, k) -> (b, k, m)>,
      affine_map<(b, m, n, k) -> (b, k, n)>,
      affine_map<(b, m, n, k) -> (b, m, n)>]
      ins(%a, %b : memref<?x?x?xf32>, memref<?x?x?xf32>)
      outs(%c : memref<?x?x?xf32>)
  return
}

// RUN: buddy-opt %s --fuse-rvuk-gemm-destination=allow-fp-contract=true --canonicalize | FileCheck %s
// RUN: buddy-opt %s --fuse-rvuk-gemm-destination=allow-fp-contract=true --canonicalize --one-shot-bufferize --buffer-deallocation-pipeline | FileCheck %s --check-prefix=DEALLOC

// CHECK-LABEL: func.func @matched
// CHECK: rvuk.gemm
// CHECK-NOT: linalg.matmul
// CHECK: arith.addf
// DEALLOC-LABEL: func.func @matched(
// DEALLOC: %[[TMP:.*]] = memref.alloc({{.*}}) : memref<?x4xf32>
// DEALLOC: rvuk.gemm {{.*}}, %[[TMP]]
// DEALLOC: %[[VALUE:.*]] = memref.load %[[TMP]][
// DEALLOC: %[[SUM:.*]] = arith.addf %[[VALUE]],
// DEALLOC: memref.store %[[SUM]],
// DEALLOC: memref.dealloc %[[TMP]] :
// DEALLOC-NEXT: return
func.func @matched(%a: memref<8x5xf32>, %b: memref<5x4xf32>, %d: memref<8x4xf32>, %rows: index, %other: index) {
  %z = arith.constant 0.0 : f32
  %a_view = memref.subview %a[0,0][%rows,5][1,1] : memref<8x5xf32> to memref<?x5xf32, strided<[5,1]>>
  %av = bufferization.to_tensor %a_view restrict : memref<?x5xf32, strided<[5,1]>> to tensor<?x5xf32>
  %bv = bufferization.to_tensor %b restrict : memref<5x4xf32> to tensor<5x4xf32>
  %ae = tensor.empty() : tensor<8x8xf32>
  %az = linalg.fill ins(%z : f32) outs(%ae : tensor<8x8xf32>) -> tensor<8x8xf32>
  %ap = tensor.insert_slice %av into %az[0,0][%rows,5][1,1] : tensor<?x5xf32> into tensor<8x8xf32>
  %be = tensor.empty() : tensor<8x4xf32>
  %bz = linalg.fill ins(%z : f32) outs(%be : tensor<8x4xf32>) -> tensor<8x4xf32>
  %bp = tensor.insert_slice %bv into %bz[0,0][5,4][1,1] : tensor<5x4xf32> into tensor<8x4xf32>
  %dot = linalg.matmul ins(%ap, %bp : tensor<8x8xf32>, tensor<8x4xf32>) outs(%bz : tensor<8x4xf32>) -> tensor<8x4xf32>
  %tile = tensor.extract_slice %dot[0,0][%rows,4][1,1] : tensor<8x4xf32> to tensor<?x4xf32>
  %out = memref.subview %d[0,0][%rows,4][1,1] : memref<8x4xf32> to memref<?x4xf32, strided<[4,1]>>
  bufferization.materialize_in_destination %tile in writable %out : (tensor<?x4xf32>, memref<?x4xf32, strided<[4,1]>>) -> ()
  return
}

// CHECK-LABEL: func.func @different_extents
// CHECK: linalg.matmul
// CHECK-NOT: rvuk.gemm
func.func @different_extents(%a: memref<8x5xf32>, %b: memref<5x4xf32>, %d: memref<8x4xf32>, %rows: index, %other: index) {
  %z = arith.constant 0.0 : f32
  %a_view = memref.subview %a[0,0][%rows,5][1,1] : memref<8x5xf32> to memref<?x5xf32, strided<[5,1]>>
  %av = bufferization.to_tensor %a_view restrict : memref<?x5xf32, strided<[5,1]>> to tensor<?x5xf32>
  %bv = bufferization.to_tensor %b restrict : memref<5x4xf32> to tensor<5x4xf32>
  %ae = tensor.empty() : tensor<8x8xf32>
  %az = linalg.fill ins(%z : f32) outs(%ae : tensor<8x8xf32>) -> tensor<8x8xf32>
  %ap = tensor.insert_slice %av into %az[0,0][%rows,5][1,1] : tensor<?x5xf32> into tensor<8x8xf32>
  %be = tensor.empty() : tensor<8x4xf32>
  %bz = linalg.fill ins(%z : f32) outs(%be : tensor<8x4xf32>) -> tensor<8x4xf32>
  %bp = tensor.insert_slice %bv into %bz[0,0][5,4][1,1] : tensor<5x4xf32> into tensor<8x4xf32>
  %dot = linalg.matmul ins(%ap, %bp : tensor<8x8xf32>, tensor<8x4xf32>) outs(%bz : tensor<8x4xf32>) -> tensor<8x4xf32>
  %tile = tensor.extract_slice %dot[0,0][%other,4][1,1] : tensor<8x4xf32> to tensor<?x4xf32>
  %out = memref.subview %d[0,0][%other,4][1,1] : memref<8x4xf32> to memref<?x4xf32, strided<[4,1]>>
  bufferization.materialize_in_destination %tile in writable %out : (tensor<?x4xf32>, memref<?x4xf32, strided<[4,1]>>) -> ()
  return
}

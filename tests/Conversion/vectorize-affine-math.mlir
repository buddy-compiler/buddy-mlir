// RUN: buddy-opt %s -polynomial-approximate-math='ops=exp,erf vector-width=32' | FileCheck %s

// CHECK-LABEL: func.func @contiguous
// CHECK: affine.for {{.*}} step 32
// CHECK: vector.transfer_read
// CHECK-NOT: math.exp
// CHECK: vector.transfer_write
func.func @contiguous(%x: memref<128xf32>, %y: memref<128xf32>) {
  affine.for %i = 0 to 128 {
    %v = affine.load %x[%i] : memref<128xf32>
    %e = math.exp %v : f32
    affine.store %e, %y[%i] : memref<128xf32>
  }
  return
}

// CHECK-LABEL: func.func @strided
// CHECK-NOT: vector.transfer
// CHECK: affine.store
func.func @strided(%x: memref<128xf32, strided<[2]>>, %y: memref<128xf32>) {
  affine.for %i = 0 to 128 {
    %v = affine.load %x[%i] : memref<128xf32, strided<[2]>>
    %e = math.erf %v : f32
    affine.store %e, %y[%i] : memref<128xf32>
  }
  return
}

// CHECK-LABEL: func.func @partial
// CHECK-NOT: vector.transfer
// CHECK: affine.store
func.func @partial(%x: memref<33xf32>, %y: memref<33xf32>) {
  affine.for %i = 0 to 33 {
    %v = affine.load %x[%i] : memref<33xf32>
    %e = math.exp %v : f32
    affine.store %e, %y[%i] : memref<33xf32>
  }
  return
}

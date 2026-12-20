// RUN: buddy-opt %s -balance-parallel-loops=num-threads=4 -lower-affine -canonicalize | FileCheck %s
// RUN: buddy-opt %s "-balance-parallel-loops=num-threads=4 max-serial-trip-count=8" | FileCheck %s --check-prefix=SMALL
// RUN: not buddy-opt %s "-balance-parallel-loops=num-threads=4 max-serial-trip-count=-1" 2>&1 | FileCheck %s --check-prefix=ERROR
// ERROR: expected positive num-threads and nonnegative max-serial-trip-count

// The outer six iterations leave two threads short of work. Both outer
// indices can share a workshare, with the innermost loop kept sequential.
// CHECK-LABEL: func.func @uneven
// CHECK: scf.parallel (%{{[^,]+}}, %{{[^)]+}})
// CHECK-NEXT: scf.for
func.func @uneven(%out: memref<6x16x8xf32>, %x: f32) {
  affine.parallel (%i) = (0) to (6) {
    affine.for %j = 0 to 16 {
      affine.for %k = 0 to 8 {
        affine.store %x, %out[%i, %j, %k] : memref<6x16x8xf32>
      }
    }
  }
  return
}

// CHECK-LABEL: func.func @balanced
// CHECK: scf.parallel (%{{[a-zA-Z0-9_]+}})
// CHECK-NEXT: scf.for
func.func @balanced(%out: memref<8x16x8xf32>, %x: f32) {
  affine.parallel (%i) = (0) to (8) {
    affine.for %j = 0 to 16 {
      affine.for %k = 0 to 8 {
        affine.store %x, %out[%i, %j, %k] : memref<8x16x8xf32>
      }
    }
  }
  return
}

// CHECK-LABEL: func.func @dependent
// CHECK: scf.parallel (%{{[a-zA-Z0-9_]+}})
// CHECK-NEXT: scf.for
func.func @dependent(%a: memref<6x16x8xf32>) {
  affine.parallel (%i) = (0) to (6) {
    affine.for %j = 1 to 16 {
      affine.for %k = 0 to 8 {
        %v = affine.load %a[%i, %j - 1, %k] : memref<6x16x8xf32>
        affine.store %v, %a[%i, %j, %k] : memref<6x16x8xf32>
      }
    }
  }
  return
}

// CHECK-LABEL: func.func @dynamic
// CHECK: scf.parallel (%{{[a-zA-Z0-9_]+}})
// CHECK-NEXT: scf.for
func.func @dynamic(%out: memref<6x?x8xf32>, %n: index, %x: f32) {
  affine.parallel (%i) = (0) to (6) {
    affine.for %j = 0 to %n {
      affine.for %k = 0 to 8 {
        affine.store %x, %out[%i, %j, %k] : memref<6x?x8xf32>
      }
    }
  }
  return
}

// CHECK-LABEL: func.func @still_uneven
// CHECK: scf.parallel (%{{[a-zA-Z0-9_]+}})
// CHECK-NEXT: scf.for
func.func @still_uneven(%out: memref<6x7x8xf32>, %x: f32) {
  affine.parallel (%i) = (0) to (6) {
    affine.for %j = 0 to 7 {
      affine.for %k = 0 to 8 {
        affine.store %x, %out[%i, %j, %k] : memref<6x7x8xf32>
      }
    }
  }
  return
}

// CHECK-LABEL: func.func @maps
// CHECK: scf.parallel
// CHECK: scf.parallel
// SMALL-LABEL: func.func @maps
// SMALL: affine.for %[[I:.*]] = 3 to 11 {
// SMALL: affine.load %{{.*}}[%[[I]]]
// SMALL: arith.extf
// SMALL: affine.store %{{.*}}, %{{.*}}[%[[I]]]
// SMALL: affine.parallel
func.func @maps(%src: memref<16xf16>, %dst: memref<16xf32>, %x: f32) {
  affine.parallel (%i) = (3) to (11) {
    %a = affine.load %src[%i] : memref<16xf16>
    %b = arith.extf %a : f16 to f32
    affine.store %b, %dst[%i] : memref<16xf32>
  }
  affine.parallel (%j) = (0) to (9) {
    affine.store %x, %dst[%j] : memref<16xf32>
  }
  return
}

// SMALL-LABEL: func.func @side_effects
// SMALL: affine.parallel
// SMALL: func.call @opaque
func.func @side_effects() {
  affine.parallel (%i) = (0) to (4) {
    func.call @opaque(%i) : (index) -> ()
  }
  return
}
func.func private @opaque(index)

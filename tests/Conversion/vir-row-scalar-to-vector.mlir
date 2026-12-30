// RUN: buddy-opt %s -lower-vir-to-vector="vector-width=4" | FileCheck %s

// A vir.load along a stride of 0 (a value per row, repeated for the columns)
// is one load and a broadcast, and an op on such values is computed once, not
// for each lane.

// CHECK-LABEL: func.func @scale_rows
// CHECK: %[[R:.*]] = memref.load %{{.*}} : memref<4x16xf32, strided<[1, 0]>>
// CHECK: %[[D:.*]] = arith.divf %{{.*}}, %[[R]] : f32
// CHECK: %[[V:.*]] = vector.broadcast %[[D]] : f32 to vector<4xf32>
// CHECK: arith.mulf %{{.*}}, %[[V]] : vector<4xf32>
func.func @scale_rows(%x: memref<4x16xf32>, %r: memref<4xf32>)
    -> memref<4x16xf32> {
  %n = arith.constant 16 : index
  %one = arith.constant 1.0 : f32
  %o = memref.alloc() : memref<4x16xf32>
  %rows = memref.reinterpret_cast %r to offset: [0], sizes: [4, 16],
      strides: [1, 0] : memref<4xf32> to memref<4x16xf32, strided<[1, 0]>>
  vir.set_vl %n : index {
    %a = vir.load %x[] : memref<4x16xf32> -> !vir.vec<4x?xf32>
    %b = vir.load %rows[]
        : memref<4x16xf32, strided<[1, 0]>> -> !vir.vec<4x?xf32>
    %c = vir.broadcast %one : f32 -> !vir.vec<4x?xf32>
    %d = arith.divf %c, %b : !vir.vec<4x?xf32>
    %e = arith.mulf %a, %d : !vir.vec<4x?xf32>
    vir.store %e, %o[] : !vir.vec<4x?xf32> -> memref<4x16xf32>
    vector.yield
  }
  return %o : memref<4x16xf32>
}

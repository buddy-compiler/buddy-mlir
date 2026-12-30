// RUN: buddy-opt %s -balance-parallel-loops=num-threads=4 \
// RUN:   -approximate-vector-exp='vector-width=32 vectorize-div-rsqrt=true' \
// RUN:   -lower-affine -canonicalize -convert-scf-to-openmp=num-threads=4 \
// RUN:   -elide-omp-workshare-barrier | FileCheck %s

// Distribute six batches of sixteen rows over four threads. Vectorize the 24 columns.
// CHECK-LABEL: func.func @parallelize_rows_and_vectorize_exp
// CHECK: omp.wsloop nowait
// CHECK: omp.loop_nest {{.*}} collapse(2)
// CHECK: scf.for
// CHECK-NOT: math.exp
// CHECK: vector.transfer_write {{.*}} : vector<8xf32>
func.func @parallelize_rows_and_vectorize_exp(
    %input: memref<6x16x24xf32>, %out: memref<6x16x24xf32>) {
  affine.parallel (%batch) = (0) to (6) {
    affine.for %row = 0 to 16 {
      affine.for %col = 0 to 24 {
        %x = affine.load %input[%batch, %row, %col] : memref<6x16x24xf32>
        %y = math.exp %x : f32
        affine.store %y, %out[%batch, %row, %col] : memref<6x16x24xf32>
      }
    }
  }
  return
}

// CHECK-LABEL: func.func @keep_dependent_rows_serial
// CHECK: omp.loop_nest (%{{[a-zA-Z0-9_]+}})
// CHECK: scf.for
func.func @keep_dependent_rows_serial(%a: memref<6x16x8xf32>) {
  affine.parallel (%batch) = (0) to (6) {
    affine.for %row = 1 to 16 {
      affine.for %col = 0 to 8 {
        %v = affine.load %a[%batch, %row - 1, %col] : memref<6x16x8xf32>
        affine.store %v, %a[%batch, %row, %col] : memref<6x16x8xf32>
      }
    }
  }
  return
}

// CHECK-LABEL: func.func @vectorize_normalization_keep_reduction_scalar
// CHECK: math.rsqrt {{.*}} : vector<8xf32>
// CHECK: arith.divf {{.*}} : vector<8xf32>
// CHECK: arith.divf {{.*}} : f32
func.func @vectorize_normalization_keep_reduction_scalar(
    %x: memref<24xf32>, %out: memref<24xf32>,
    %sum: memref<1xf32>, %scale: f32) {
  affine.for %i = 0 to 24 {
    %v = affine.load %x[%i] : memref<24xf32>
    %a = math.rsqrt %v : f32
    %b = arith.divf %a, %scale : f32
    affine.store %b, %out[%i] : memref<24xf32>
  }
  affine.for %j = 0 to 24 {
    %v = affine.load %out[%j] : memref<24xf32>
    %r = affine.load %sum[0] : memref<1xf32>
    %d = arith.divf %v, %scale : f32
    %s = arith.addf %r, %d : f32
    affine.store %s, %sum[0] : memref<1xf32>
  }
  return
}

// RUN: buddy-opt %s -lower-linalg-to-vir | FileCheck %s
// RUN: buddy-opt %s \
// RUN:     -lower-linalg-to-vir="target-vector-bits=256 target-vector-regs=32" \
// RUN: | FileCheck %s --check-prefix=TILED

// VIR ops have no rounding mode: ops that ask for one stay scalar and keep it.

#id = affine_map<(i, j) -> (i, j)>
#row = affine_map<(i, j) -> (i)>

// CHECK-LABEL: func.func @reduced_cast
// CHECK-NOT: {{vir.(reduce|truncf)}}
// CHECK: arith.truncf %{{.*}} toward_zero : f64 to f32
// CHECK-NOT: {{vir.(reduce|truncf)}}
func.func @reduced_cast(%x: memref<8x64xf64>, %o: memref<8xf32>) {
  linalg.generic {indexing_maps = [#id, #row],
                  iterator_types = ["parallel", "reduction"]}
      ins(%x : memref<8x64xf64>) outs(%o : memref<8xf32>) {
  ^bb0(%a: f64, %acc: f32):
    %0 = arith.truncf %a toward_zero : f64 to f32
    %1 = arith.addf %acc, %0 : f32
    linalg.yield %1 : f32
  }
  return
}

// CHECK-LABEL: func.func @reduced_product
// CHECK-NOT: {{vir.(reduce|truncf)}}
// CHECK: arith.mulf %{{.*}}, %{{.*}} upward : f32
// CHECK-NOT: {{vir.(reduce|truncf)}}
func.func @reduced_product(%x: memref<8x64xf32>, %o: memref<8xf32>) {
  linalg.generic {indexing_maps = [#id, #row],
                  iterator_types = ["parallel", "reduction"]}
      ins(%x : memref<8x64xf32>) outs(%o : memref<8xf32>) {
  ^bb0(%a: f32, %acc: f32):
    %0 = arith.mulf %a, %a upward : f32
    %1 = arith.addf %acc, %0 : f32
    linalg.yield %1 : f32
  }
  return
}

// CHECK-LABEL: func.func @combiner
// CHECK-NOT: {{vir.(reduce|truncf)}}
// CHECK: arith.addf %{{.*}}, %{{.*}} downward : f32
// CHECK-NOT: {{vir.(reduce|truncf)}}
func.func @combiner(%x: memref<8x64xf32>, %o: memref<8xf32>) {
  linalg.generic {indexing_maps = [#id, #row],
                  iterator_types = ["parallel", "reduction"]}
      ins(%x : memref<8x64xf32>) outs(%o : memref<8xf32>) {
  ^bb0(%a: f32, %acc: f32):
    %0 = arith.addf %acc, %a downward : f32
    linalg.yield %0 : f32
  }
  return
}

// Left to -convert-linalg-to-loops.
// CHECK-LABEL: func.func @named_reduce
// CHECK: linalg.reduce
// CHECK: arith.addf %{{.*}}, %{{.*}} downward : f32
func.func @named_reduce(%x: memref<8x64xf32>, %o: memref<8xf32>) {
  linalg.reduce ins(%x : memref<8x64xf32>) outs(%o : memref<8xf32>)
    dimensions = [1]
    (%a: f32, %acc: f32) {
      %0 = arith.addf %a, %acc downward : f32
      linalg.yield %0 : f32
    }
  return
}

// CHECK-LABEL: func.func @elementwise
// CHECK-NOT: {{vir.(reduce|truncf)}}
// CHECK: arith.truncf %{{.*}} toward_zero : f64 to f32
// CHECK-NOT: {{vir.(reduce|truncf)}}
func.func @elementwise(%x: memref<8x64xf64>, %o: memref<8x64xf32>) {
  linalg.generic {indexing_maps = [#id, #id],
                  iterator_types = ["parallel", "parallel"]}
      ins(%x : memref<8x64xf64>) outs(%o : memref<8x64xf32>) {
  ^bb0(%a: f64, %out: f32):
    %0 = arith.truncf %a toward_zero : f64 to f32
    %1 = arith.mulf %0, %0 : f32
    linalg.yield %1 : f32
  }
  return
}

// The other casts are vectorized.
// CHECK-LABEL: func.func @default_rounding
// CHECK: vir.truncf
// CHECK: vir.reduce
func.func @default_rounding(%x: memref<8x64xf64>, %o: memref<8xf32>) {
  linalg.generic {indexing_maps = [#id, #row],
                  iterator_types = ["parallel", "reduction"]}
      ins(%x : memref<8x64xf64>) outs(%o : memref<8xf32>) {
  ^bb0(%a: f64, %acc: f32):
    %0 = arith.truncf %a : f64 to f32
    %1 = arith.addf %acc, %0 : f32
    linalg.yield %1 : f32
  }
  return
}

// TILED-LABEL: func.func @matmul
// TILED-NOT: vir.fma
// TILED: arith.addf %{{.*}}, %{{.*}} toward_zero : f32
func.func @matmul(%a: memref<8x16xf32>, %b: memref<16x32xf32>,
                  %c: memref<8x32xf32>) {
  linalg.generic {indexing_maps = [affine_map<(i, j, k) -> (i, k)>,
                                   affine_map<(i, j, k) -> (k, j)>,
                                   affine_map<(i, j, k) -> (i, j)>],
                  iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%a, %b : memref<8x16xf32>, memref<16x32xf32>)
      outs(%c : memref<8x32xf32>) {
  ^bb0(%x: f32, %y: f32, %acc: f32):
    %0 = arith.mulf %x, %y : f32
    %1 = arith.addf %acc, %0 toward_zero : f32
    linalg.yield %1 : f32
  }
  return
}

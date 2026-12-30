// RUN: buddy-opt %s -lower-linalg-to-vir | FileCheck %s

// A linalg.generic whose only reduction is its innermost loop: the other loops
// run in parallel, the innermost one is a vir.set_vl with a vir.reduce.

#id = affine_map<(i, j) -> (i, j)>
#row = affine_map<(i, j) -> (i)>
#col = affine_map<(i, j) -> (j)>

// The sum of w[j] (x[i, j]^2) s[i]: a vector, a vector for all rows, and an
// element per row.
// CHECK-LABEL: func.func @sum_of_squares
// CHECK: scf.parallel (%[[I:.*]]) = (%{{.*}}) to (%{{.*}}) step
// CHECK: memref.load %{{.*}}[%[[I]]] : memref<8xf32>
// CHECK: %[[S:.*]] = memref.load %{{.*}}[%[[I]]] : memref<8xf32>
// CHECK: vir.set_vl
// CHECK: vir.load %{{.*}}[%[[I]], %{{.*}}] : memref<8x64xf32>
// CHECK: vir.load %{{.*}} : memref<64xf32>
// CHECK: arith.mulf
// CHECK: vir.broadcast %[[S]]
// CHECK: vir.reduce
// CHECK-SAME: kind = "add"
// CHECK-NOT: reassoc
// CHECK: memref.store %{{.*}}[%[[I]]] : memref<8xf32>
func.func @sum_of_squares(%x: memref<8x64xf32>, %w: memref<64xf32>,
                          %s: memref<8xf32>, %o: memref<8xf32>) {
  linalg.generic {indexing_maps = [#id, #col, #row, #row],
                  iterator_types = ["parallel", "reduction"]}
      ins(%x, %w, %s : memref<8x64xf32>, memref<64xf32>, memref<8xf32>)
      outs(%o : memref<8xf32>) {
  ^bb0(%a: f32, %b: f32, %c: f32, %acc: f32):
    %0 = arith.mulf %a, %a : f32
    %1 = arith.mulf %0, %b : f32
    %2 = arith.mulf %1, %c : f32
    %3 = arith.addf %acc, %2 : f32
    linalg.yield %3 : f32
  }
  return
}

// The order of the sum may change.
// CHECK-LABEL: func.func @reassociated
// CHECK: vir.reduce
// CHECK-SAME: reassoc
func.func @reassociated(%x: memref<8x64xf32>, %o: memref<8xf32>) {
  linalg.generic {indexing_maps = [#id, #row],
                  iterator_types = ["parallel", "reduction"]}
      ins(%x : memref<8x64xf32>) outs(%o : memref<8xf32>) {
  ^bb0(%a: f32, %acc: f32):
    %0 = arith.addf %a, %acc fastmath<reassoc> : f32
    linalg.yield %0 : f32
  }
  return
}

// The accumulator is used twice: scalar loops.
// CHECK-LABEL: func.func @accumulator_used_twice
// CHECK-NOT: vir.reduce
// CHECK: return
func.func @accumulator_used_twice(%x: memref<8x64xf32>, %o: memref<8xf32>) {
  linalg.generic {indexing_maps = [#id, #row],
                  iterator_types = ["parallel", "reduction"]}
      ins(%x : memref<8x64xf32>) outs(%o : memref<8xf32>) {
  ^bb0(%a: f32, %acc: f32):
    %0 = arith.mulf %a, %acc : f32
    %1 = arith.addf %0, %acc : f32
    linalg.yield %1 : f32
  }
  return
}

// The reduction is not the innermost loop: scalar loops.
// CHECK-LABEL: func.func @outer_reduction
// CHECK-NOT: vir.reduce
// CHECK: return
func.func @outer_reduction(%x: memref<8x64xf32>, %o: memref<64xf32>) {
  linalg.generic {indexing_maps = [#id, #col],
                  iterator_types = ["reduction", "parallel"]}
      ins(%x : memref<8x64xf32>) outs(%o : memref<64xf32>) {
  ^bb0(%a: f32, %acc: f32):
    %0 = arith.mulf %a, %a : f32
    %1 = arith.addf %0, %acc : f32
    linalg.yield %1 : f32
  }
  return
}

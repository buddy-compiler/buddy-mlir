// RUN: buddy-opt %s -lower-linalg-to-vir=elementwise-ops=math.exp,math.tanh | FileCheck %s --check-prefix=SELECTED
// RUN: buddy-opt %s -lower-linalg-to-vir=exp-only=true | FileCheck %s --check-prefix=EXP

#id = affine_map<(i) -> (i)>

// SELECTED-LABEL: func.func @exp
// SELECTED: math.exp {{.*}} : !vir.vec<
// EXP-LABEL: func.func @exp
// EXP: math.exp {{.*}} : !vir.vec<
func.func @exp(%in: memref<32xf32>, %out: memref<32xf32>) {
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%in : memref<32xf32>) outs(%out : memref<32xf32>) {
  ^bb0(%x: f32, %unused: f32):
    %y = math.exp %x : f32
    linalg.yield %y : f32
  }
  return
}

// SELECTED-LABEL: func.func @tanh
// SELECTED: math.tanh {{.*}} : !vir.vec<
// EXP-LABEL: func.func @tanh
// EXP: linalg.generic
func.func @tanh(%in: memref<32xf32>, %out: memref<32xf32>) {
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%in : memref<32xf32>) outs(%out : memref<32xf32>) {
  ^bb0(%x: f32, %unused: f32):
    %y = math.tanh %x : f32
    linalg.yield %y : f32
  }
  return
}

// SELECTED-LABEL: func.func @abs
// SELECTED: linalg.generic
// EXP-LABEL: func.func @abs
// EXP: linalg.generic
func.func @abs(%in: memref<32xf32>, %out: memref<32xf32>) {
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%in : memref<32xf32>) outs(%out : memref<32xf32>) {
  ^bb0(%x: f32, %unused: f32):
    %y = math.absf %x : f32
    linalg.yield %y : f32
  }
  return
}

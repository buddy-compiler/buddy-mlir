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

#id2d = affine_map<(i, j) -> (i, j)>
#swap = affine_map<(i, j) -> (j, i)>

// The two operands use distinct views of the same SSA value.
// SELECTED-LABEL: func.func @same_input_different_maps
// SELECTED: %[[NORMAL:[[:alnum:]_]+]] = vir.load {{.*}} : memref<2x2xf32{{(, strided<\[2, 1\]>)?}}>
// SELECTED: %[[TRANSPOSED:[[:alnum:]_]+]] = vir.load {{.*}} : memref<2x2xf32, strided<[1, 2]>>
// SELECTED: arith.addf %[[NORMAL]], %[[TRANSPOSED]]
func.func @same_input_different_maps(%in: memref<2x2xf32>, %out: memref<2x2xf32>) {
  linalg.generic {indexing_maps = [#id2d, #swap, #id2d],
                  iterator_types = ["parallel", "parallel"]}
      ins(%in, %in : memref<2x2xf32>, memref<2x2xf32>) outs(%out : memref<2x2xf32>) {
  ^bb0(%x: f32, %y: f32, %unused: f32):
    %sum = arith.addf %x, %y : f32
    %value = math.tanh %sum : f32
    linalg.yield %value : f32
  }
  return
}

#step = affine_map<(i) -> (i * 2)>

// Unsupported maps leave the original op available for scalar lowering.
// SELECTED-LABEL: func.func @strided_tanh
// SELECTED-NOT: vir.set_vl
// SELECTED: linalg.generic
// SELECTED-NOT: vir.set_vl
func.func @strided_tanh(%in: memref<8xf32>, %out: memref<4xf32>) {
  linalg.generic {indexing_maps = [#step, #id], iterator_types = ["parallel"]}
      ins(%in : memref<8xf32>) outs(%out : memref<4xf32>) {
  ^bb0(%x: f32, %unused: f32):
    %value = math.tanh %x : f32
    linalg.yield %value : f32
  }
  return
}

// A vector element cannot be wrapped in a VIR vector.
// SELECTED-LABEL: func.func @vector_element_tanh
// SELECTED-NOT: vir.set_vl
// SELECTED: linalg.generic
// SELECTED: math.tanh {{.*}} : vector<2xf32>
// SELECTED-NOT: vir.set_vl
func.func @vector_element_tanh(%in: memref<4xvector<2xf32>>,
                               %out: memref<4xvector<2xf32>>) {
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%in : memref<4xvector<2xf32>>) outs(%out : memref<4xvector<2xf32>>) {
  ^bb0(%x: vector<2xf32>, %unused: vector<2xf32>):
    %value = math.tanh %x : vector<2xf32>
    linalg.yield %value : vector<2xf32>
  }
  return
}

#tile = affine_map<(i, j) -> (i floordiv 2, j, i mod 2)>

// Tiled memref layouts are legal but do not have strided views.
// SELECTED-LABEL: func.func @tiled_input_tanh
// SELECTED-NOT: vir.set_vl
// SELECTED: linalg.generic
// SELECTED-NOT: vir.set_vl
func.func @tiled_input_tanh(%in: memref<4x4xf32, #tile>, %out: memref<4x4xf32>) {
  linalg.generic {indexing_maps = [#id2d, #id2d],
                  iterator_types = ["parallel", "parallel"]}
      ins(%in : memref<4x4xf32, #tile>) outs(%out : memref<4x4xf32>) {
  ^bb0(%x: f32, %unused: f32):
    %value = math.tanh %x : f32
    linalg.yield %value : f32
  }
  return
}

// SELECTED-LABEL: func.func @tiled_output_tanh
// SELECTED-NOT: vir.set_vl
// SELECTED: linalg.generic
// SELECTED-NOT: vir.set_vl
func.func @tiled_output_tanh(%in: memref<4x4xf32>, %out: memref<4x4xf32, #tile>) {
  linalg.generic {indexing_maps = [#id2d, #id2d],
                  iterator_types = ["parallel", "parallel"]}
      ins(%in : memref<4x4xf32>) outs(%out : memref<4x4xf32, #tile>) {
  ^bb0(%x: f32, %unused: f32):
    %value = math.tanh %x : f32
    linalg.yield %value : f32
  }
  return
}

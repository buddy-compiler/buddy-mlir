// RUN: buddy-opt %s -linalg-flatten-elementwise | FileCheck %s

#id = affine_map<(b, s, d) -> (b, s, d)>
#broadcast = affine_map<(b, s, d) -> (d)>

// CHECK-LABEL: func.func @flatten
// CHECK: tensor.collapse_shape {{.*}} : tensor<2x3x4xf32> into tensor<24xf32>
// CHECK: linalg.generic
// CHECK-SAME: tensor<24xf32>, tensor<24xf32>
// CHECK: arith.addf
// CHECK: tensor.expand_shape {{.*}} : tensor<24xf32> into tensor<2x3x4xf32>
// CHECK: linalg.generic
// CHECK-SAME: tensor<24xf32>
// CHECK: arith.mulf
// CHECK: tensor.expand_shape {{.*}} : tensor<24xf32> into tensor<2x3x4xf32>
// CHECK: linalg.generic
// CHECK-SAME: tensor<2x3x4xf32>
// CHECK: math.tanh
// CHECK: linalg.generic
// CHECK-SAME: tensor<2x3x4xf32>, tensor<4xf32>
func.func @flatten(%a: tensor<2x3x4xf32>, %b: tensor<2x3x4xf32>,
                   %bias: tensor<4xf32>, %scale: f32) -> tensor<2x3x4xf32> {
  %sum = linalg.generic {indexing_maps = [#id, #id, #id],
      iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%a, %b : tensor<2x3x4xf32>, tensor<2x3x4xf32>) outs(%a : tensor<2x3x4xf32>) {
  ^bb0(%x: f32, %y: f32, %unused: f32):
    %v = arith.addf %x, %y : f32
    linalg.yield %v : f32
  } -> tensor<2x3x4xf32>
  %mul = linalg.generic {indexing_maps = [#id, #id],
      iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%sum : tensor<2x3x4xf32>) outs(%a : tensor<2x3x4xf32>) {
  ^bb0(%x: f32, %unused: f32):
    %v = arith.mulf %x, %scale : f32
    linalg.yield %v : f32
  } -> tensor<2x3x4xf32>
  %tanh = linalg.generic {indexing_maps = [#id, #id],
      iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%mul : tensor<2x3x4xf32>) outs(%a : tensor<2x3x4xf32>) {
  ^bb0(%x: f32, %unused: f32):
    %v = math.tanh %x : f32
    linalg.yield %v : f32
  } -> tensor<2x3x4xf32>
  %result = linalg.generic {indexing_maps = [#id, #broadcast, #id],
      iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%tanh, %bias : tensor<2x3x4xf32>, tensor<4xf32>) outs(%a : tensor<2x3x4xf32>) {
  ^bb0(%x: f32, %y: f32, %unused: f32):
    %v = arith.addf %x, %y : f32
    linalg.yield %v : f32
  } -> tensor<2x3x4xf32>
  return %result : tensor<2x3x4xf32>
}

#sparse = #sparse_tensor.encoding<{
  map = (d0, d1, d2) -> (d0 : compressed, d1 : compressed, d2 : compressed)
}>

// CHECK-LABEL: func.func @encoded
// CHECK-NOT: tensor.collapse_shape
// CHECK: linalg.generic
// CHECK-SAME: tensor<2x3x4xf32,
// CHECK-NOT: tensor.expand_shape
// CHECK: return
func.func @encoded(%a: tensor<2x3x4xf32, #sparse>,
                   %b: tensor<2x3x4xf32, #sparse>) -> tensor<2x3x4xf32, #sparse> {
  %r = linalg.generic {indexing_maps = [#id, #id, #id],
      iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%a, %b : tensor<2x3x4xf32, #sparse>, tensor<2x3x4xf32, #sparse>)
      outs(%a : tensor<2x3x4xf32, #sparse>) {
  ^bb0(%x: f32, %y: f32, %unused: f32):
    %v = arith.addf %x, %y : f32
    linalg.yield %v : f32
  } -> tensor<2x3x4xf32, #sparse>
  return %r : tensor<2x3x4xf32, #sparse>
}

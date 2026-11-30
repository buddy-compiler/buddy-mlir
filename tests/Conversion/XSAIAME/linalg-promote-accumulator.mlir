// RUN: buddy-opt %s -linalg-promote-xsai-ame-accumulator | FileCheck %s

// A half matmul accumulates in f32, like mma, and truncates its result once.
// The zero C of an imported matmul becomes an f32 constant.
// CHECK-LABEL: func.func @splat_zero
// CHECK-SAME: %[[A:[a-zA-Z0-9_]+]]: tensor<128x64xf16>, %[[B:[a-zA-Z0-9_]+]]: tensor<64x256xf16>
// CHECK: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<128x256xf32>
// CHECK: %[[ACC:.*]] = linalg.matmul ins(%[[A]], %[[B]] : tensor<128x64xf16>, tensor<64x256xf16>) outs(%[[ZERO]] : tensor<128x256xf32>) -> tensor<128x256xf32>
// CHECK: %[[R:.*]] = linalg.generic {{.*}} ins(%[[ACC]] : tensor<128x256xf32>) outs(%{{.*}} : tensor<128x256xf16>)
// CHECK: arith.truncf %{{.*}} : f32 to f16
// CHECK: return %[[R]]
func.func @splat_zero(%a: tensor<128x64xf16>, %b: tensor<64x256xf16>) -> tensor<128x256xf16> {
  %zero = arith.constant dense<0.0> : tensor<128x256xf16>
  %r = linalg.matmul ins(%a, %b : tensor<128x64xf16>, tensor<64x256xf16>) outs(%zero : tensor<128x256xf16>) -> tensor<128x256xf16>
  return %r : tensor<128x256xf16>
}

// Any other C, a bias here, is converted element by element.
// CHECK-LABEL: func.func @bias
// CHECK-SAME: %[[C:[a-zA-Z0-9_]+]]: tensor<?x?xbf16>) -> tensor<?x?xbf16>
// CHECK: %[[C32:.*]] = linalg.generic {{.*}} ins(%[[C]] : tensor<?x?xbf16>) outs(%{{.*}} : tensor<?x?xf32>)
// CHECK: arith.extf %{{.*}} : bf16 to f32
// CHECK: %[[ACC:.*]] = linalg.matmul ins(%{{.*}}, %{{.*}} : tensor<?x?xbf16>, tensor<?x?xbf16>) outs(%[[C32]] : tensor<?x?xf32>) -> tensor<?x?xf32>
// CHECK: %[[R:.*]] = linalg.generic {{.*}} ins(%[[ACC]] : tensor<?x?xf32>) outs(%{{.*}} : tensor<?x?xbf16>)
// CHECK: arith.truncf %{{.*}} : f32 to bf16
// CHECK: return %[[R]]
func.func @bias(%a: tensor<?x?xbf16>, %b: tensor<?x?xbf16>, %c: tensor<?x?xbf16>) -> tensor<?x?xbf16> {
  %r = linalg.matmul ins(%a, %b : tensor<?x?xbf16>, tensor<?x?xbf16>) outs(%c : tensor<?x?xbf16>) -> tensor<?x?xbf16>
  return %r : tensor<?x?xbf16>
}

// A filled C converts its scalar.
// CHECK-LABEL: func.func @fill
// CHECK: %[[ONE:.*]] = arith.constant 1.000000e+00 : f16
// CHECK: %[[ONE32:.*]] = arith.extf %[[ONE]] : f16 to f32
// CHECK: %[[INIT:.*]] = linalg.fill ins(%[[ONE32]] : f32) outs(%{{.*}} : tensor<8x8xf32>) -> tensor<8x8xf32>
// CHECK: linalg.matmul ins(%{{.*}}, %{{.*}} : tensor<8x32xf16>, tensor<32x8xf16>) outs(%[[INIT]] : tensor<8x8xf32>) -> tensor<8x8xf32>
func.func @fill(%a: tensor<8x32xf16>, %b: tensor<32x8xf16>) -> tensor<8x8xf16> {
  %one = arith.constant 1.0 : f16
  %e = tensor.empty() : tensor<8x8xf16>
  %c = linalg.fill ins(%one : f16) outs(%e : tensor<8x8xf16>) -> tensor<8x8xf16>
  %r = linalg.matmul ins(%a, %b : tensor<8x32xf16>, tensor<32x8xf16>) outs(%c : tensor<8x8xf16>) -> tensor<8x8xf16>
  return %r : tensor<8x8xf16>
}

// Left unchanged: a transposed B, which -linalg-to-xsai-ame does not take, a
// C already in f32, f32 inputs, and buffers.
// CHECK-LABEL: func.func @unchanged
// CHECK-NEXT: linalg.matmul indexing_maps = {{.*}} outs(%{{.*}} : tensor<8x8xf16>) -> tensor<8x8xf16>
// CHECK-NEXT: linalg.matmul ins(%{{.*}}, %{{.*}} : tensor<8x32xf16>, tensor<32x8xf16>) outs(%{{.*}} : tensor<8x8xf32>) -> tensor<8x8xf32>
// CHECK-NEXT: linalg.matmul ins(%{{.*}}, %{{.*}} : tensor<8x32xf32>, tensor<32x8xf32>) outs(%{{.*}} : tensor<8x8xf32>) -> tensor<8x8xf32>
// CHECK-NEXT: linalg.matmul ins(%{{.*}}, %{{.*}} : memref<8x32xf16>, memref<32x8xf16>) outs(%{{.*}} : memref<8x8xf16>)
// CHECK-NEXT: return
#ma = affine_map<(m, n, k) -> (m, k)>
#mbt = affine_map<(m, n, k) -> (n, k)>
#mc = affine_map<(m, n, k) -> (m, n)>
func.func @unchanged(%a: tensor<8x32xf16>, %bt: tensor<8x32xf16>, %c16: tensor<8x8xf16>,
                     %b: tensor<32x8xf16>, %c32: tensor<8x8xf32>,
                     %a32: tensor<8x32xf32>, %b32: tensor<32x8xf32>,
                     %ma: memref<8x32xf16>, %mb: memref<32x8xf16>, %mc: memref<8x8xf16>)
    -> (tensor<8x8xf16>, tensor<8x8xf32>, tensor<8x8xf32>) {
  %t = linalg.matmul indexing_maps = [#ma, #mbt, #mc] ins(%a, %bt : tensor<8x32xf16>, tensor<8x32xf16>) outs(%c16 : tensor<8x8xf16>) -> tensor<8x8xf16>
  %f = linalg.matmul ins(%a, %b : tensor<8x32xf16>, tensor<32x8xf16>) outs(%c32 : tensor<8x8xf32>) -> tensor<8x8xf32>
  %s = linalg.matmul ins(%a32, %b32 : tensor<8x32xf32>, tensor<32x8xf32>) outs(%c32 : tensor<8x8xf32>) -> tensor<8x8xf32>
  linalg.matmul ins(%ma, %mb : memref<8x32xf16>, memref<32x8xf16>) outs(%mc : memref<8x8xf16>)
  return %t, %f, %s : tensor<8x8xf16>, tensor<8x8xf32>, tensor<8x8xf32>
}

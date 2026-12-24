// RUN: buddy-opt %s --lower-linalg-to-ame='target=gem5' | \
// RUN:   FileCheck %s --check-prefixes=CHECK,TILE4
// RUN: buddy-opt %s --lower-linalg-to-ame | \
// RUN:   FileCheck %s --check-prefixes=CHECK,TILE8

#id = affine_map<(i, j) -> (i, j)>

// Issue #1123: multiplication is in FP32, even though both sources are BF16.
func.func @bf16_product(%a: memref<4x256xbf16>, %b: memref<4x256xbf16>,
                        %out: memref<4x256xf32>) {
  linalg.generic {indexing_maps = [#id, #id, #id],
                  iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : memref<4x256xbf16>, memref<4x256xbf16>)
      outs(%out : memref<4x256xf32>) {
  ^bb0(%x: bf16, %y: bf16, %old: f32):
    %xf = arith.extf %x : bf16 to f32
    %yf = arith.extf %y : bf16 to f32
    %product = arith.mulf %xf, %yf : f32
    linalg.yield %product : f32
  }
  return
}
// CHECK-LABEL: func.func @bf16_product(
// CHECK-NOT: linalg.generic
// CHECK: ame.acquire
// BF16/f32 descriptors enable IEEE infinities and subnormal values with RNE.
// CHECK: %[[BF_DESC:.*]] = arith.constant 540016912 : i64
// CHECK: ame.msettyp {{.*}}, %[[BF_DESC]]
// CHECK: %[[A:.*]] = ame.mls.rm
// TILE4: !llvm.target<"riscv.ztt.matrix", bf16, 4, 4>
// TILE8: !llvm.target<"riscv.ztt.matrix", bf16, 8, 8>
// CHECK: %[[B:.*]] = ame.mls.rm
// CHECK: %[[ZERO_A:.*]] = arith.constant 0 : i64
// CHECK: %[[F32_DESC:.*]] = arith.constant 540016928 : i64
// CHECK: ame.msettyp {{.*}}, %[[F32_DESC]]
// CHECK: %[[A0:.*]] = ame.munpack.ew.x {{.*}}, %[[ZERO_A]], %[[A]]
// CHECK: %[[ONE_A:.*]] = arith.constant 1 : i64
// CHECK: %[[A1:.*]] = ame.munpack.ew.x {{.*}}, %[[ONE_A]], %[[A]]
// CHECK: %[[ZERO_B:.*]] = arith.constant 0 : i64
// CHECK: %[[B0:.*]] = ame.munpack.ew.x {{.*}}, %[[ZERO_B]], %[[B]]
// CHECK: %[[ONE_B:.*]] = arith.constant 1 : i64
// CHECK: %[[B1:.*]] = ame.munpack.ew.x {{.*}}, %[[ONE_B]], %[[B]]
// CHECK: %[[PRODUCT0:.*]] = ame.mmul.ew {{.*}}, %[[A0]], %[[B0]]
// CHECK: %[[PRODUCT1:.*]] = ame.mmul.ew {{.*}}, %[[A1]], %[[B1]]
// CHECK: ame.mss.rm %[[PRODUCT0]],
// CHECK: ame.mss.rm %[[PRODUCT1]],
// CHECK: ame.release
// CHECK: } else {
// CHECK-NOT: ame.
// CHECK: arith.extf {{.*}} : bf16 to f32
// CHECK: arith.extf {{.*}} : bf16 to f32
// CHECK: arith.mulf {{.*}} : f32
// CHECK: memref.store {{.*}} : memref<4x256xf32>
// CHECK-NOT: linalg.generic
// CHECK: return

// Keep each FP32 operation separate, preserving arithmetic order and precision.
// Reading the output argument requires loading its existing value as well.
func.func @f32_arithmetic(%a: memref<?x?xf32, strided<[?, ?], offset: ?>>,
                          %b: memref<?x?xf32, strided<[?, ?], offset: ?>>,
                          %out: memref<?x?xf32, strided<[?, ?], offset: ?>>) {
  linalg.generic {indexing_maps = [#id, #id, #id],
                  iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : memref<?x?xf32, strided<[?, ?], offset: ?>>,
                   memref<?x?xf32, strided<[?, ?], offset: ?>>)
      outs(%out : memref<?x?xf32, strided<[?, ?], offset: ?>>) {
  ^bb0(%x: f32, %y: f32, %old: f32):
    %sum = arith.addf %x, %y : f32
    %difference = arith.subf %sum, %old : f32
    %product = arith.mulf %difference, %x : f32
    linalg.yield %product : f32
  }
  return
}
// CHECK-LABEL: func.func @f32_arithmetic(
// CHECK-NOT: linalg.generic
// CHECK: ame.acquire
// CHECK: memref.load
// CHECK: ame.madd.ew
// CHECK: ame.msub.ew
// CHECK: ame.mmul.ew
// CHECK: ame.mss.rm
// CHECK: ame.release
// CHECK: } else {
// CHECK-NOT: ame.
// CHECK: arith.addf
// CHECK: arith.subf
// CHECK: arith.mulf
// CHECK-NOT: linalg.generic
// CHECK: return

// Native BF16 arithmetic retains BF16 rounding at each operation. Projected
// inputs, a transposed input and a scalar capture must use their own layouts.
func.func @bf16_native(%a: memref<7x5xbf16>, %b: memref<7xbf16>,
                       %c: memref<5x7xbf16>, %bias: bf16) {
  linalg.generic {indexing_maps = [affine_map<(i, j) -> (j, i)>,
                                  affine_map<(i, j) -> (j)>, #id],
                  iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : memref<7x5xbf16>, memref<7xbf16>)
      outs(%c : memref<5x7xbf16>) {
  ^bb0(%x: bf16, %y: bf16, %old: bf16):
    %sum = arith.addf %x, %y : bf16
    %difference = arith.subf %sum, %bias : bf16
    %product = arith.mulf %difference, %x : bf16
    %min = arith.minimumf %product, %x : bf16
    %max = arith.maximumf %min, %old : bf16
    linalg.yield %max : bf16
  }
  return
}
// CHECK-LABEL: func.func @bf16_native(
// CHECK-NOT: linalg.generic
// CHECK: ame.acquire
// CHECK: ame.madd.ew
// CHECK: ame.msub.ew
// CHECK: ame.mmul.ew
// CHECK: ame.mmin.ew
// CHECK: ame.mmax.ew
// CHECK: ame.mss.rm
// CHECK: ame.release
// CHECK: } else {
// CHECK: arith.minimumf
// CHECK: arith.maximumf
// CHECK-NOT: linalg.generic
// CHECK: return

// Widen both halves of the packed FP16 tile and narrow the computed FP32
// results. The original FP32 multiplication must not become a FP16 multiply.
func.func @f16_roundtrip(%a: memref<5x7xf16>, %b: memref<5x7xf32>,
                         %c: memref<5x7xf16>) {
  linalg.generic {indexing_maps = [#id, #id, #id],
                  iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : memref<5x7xf16>, memref<5x7xf32>)
      outs(%c : memref<5x7xf16>) {
  ^bb0(%x: f16, %y: f32, %old: f16):
    %xf = arith.extf %x : f16 to f32
    %product = arith.mulf %xf, %y : f32
    %result = arith.truncf %product : f32 to f16
    linalg.yield %result : f16
  }
  return
}
// CHECK-LABEL: func.func @f16_roundtrip(
// CHECK-NOT: linalg.generic
// CHECK: ame.acquire
// CHECK: arith.constant 338690320 : i64
// CHECK: ame.munpack.ew.x
// CHECK: ame.mmul.ew
// CHECK: ame.mpack.ew.x
// CHECK: ame.mss.rm
// CHECK: ame.release
// CHECK: } else {
// CHECK: arith.extf {{.*}} : f16 to f32
// CHECK: arith.mulf {{.*}} : f32
// CHECK: arith.truncf {{.*}} : f32 to f16
// CHECK-NOT: linalg.generic
// CHECK: return

// Explicit round-to-nearest-even narrowing with rank-one buffers.
func.func @bf16_narrow(%a: memref<19xf32>, %c: memref<19xbf16>) {
  linalg.generic {indexing_maps = [affine_map<(i) -> (i)>,
                                  affine_map<(i) -> (i)>],
                  iterator_types = ["parallel"]}
      ins(%a : memref<19xf32>) outs(%c : memref<19xbf16>) {
  ^bb0(%x: f32, %old: bf16):
    %result = arith.truncf %x to_nearest_even : f32 to bf16
    linalg.yield %result : bf16
  }
  return
}
// CHECK-LABEL: func.func @bf16_narrow(
// CHECK-NOT: linalg.generic
// CHECK: ame.acquire
// CHECK: ame.mpack.ew.x
// CHECK: ame.mss.rm
// CHECK: ame.release
// CHECK-NOT: linalg.generic
// CHECK: return

// Division has no exact pointwise AME equivalent.
func.func @unsupported_divf(%a: memref<5x7xf32>, %b: memref<5x7xf32>,
                            %c: memref<5x7xf32>) {
  linalg.generic {indexing_maps = [#id, #id, #id],
                  iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : memref<5x7xf32>, memref<5x7xf32>)
      outs(%c : memref<5x7xf32>) {
  ^bb0(%x: f32, %y: f32, %old: f32):
    %result = arith.divf %x, %y : f32
    linalg.yield %result : f32
  }
  return
}
// CHECK-LABEL: func.func @unsupported_divf(
// CHECK-NOT: ame.
// CHECK: linalg.generic
// CHECK: arith.divf
// CHECK-NOT: ame.
// CHECK: return

func.func @unsupported_add_rounding(%a: memref<5x7xf32>, %b: memref<5x7xf32>,
                                    %c: memref<5x7xf32>) {
  linalg.generic {indexing_maps = [#id, #id, #id],
                  iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : memref<5x7xf32>, memref<5x7xf32>)
      outs(%c : memref<5x7xf32>) {
  ^bb0(%x: f32, %y: f32, %old: f32):
    %result = arith.addf %x, %y downward : f32
    linalg.yield %result : f32
  }
  return
}
// CHECK-LABEL: func.func @unsupported_add_rounding(
// CHECK-NOT: ame.
// CHECK: linalg.generic
// CHECK: arith.addf {{.*}} downward
// CHECK-NOT: ame.
// CHECK: return

// Numeric min/max discard a single NaN, whereas ZTT minimum/maximum propagate
// it. Leave these operations for later passes.
func.func @unsupported_minnumf(%a: memref<5x7xf32>, %b: memref<5x7xf32>,
                               %c: memref<5x7xf32>) {
  linalg.generic {indexing_maps = [#id, #id, #id],
                  iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : memref<5x7xf32>, memref<5x7xf32>)
      outs(%c : memref<5x7xf32>) {
  ^bb0(%x: f32, %y: f32, %old: f32):
    %result = arith.minnumf %x, %y : f32
    linalg.yield %result : f32
  }
  return
}
// CHECK-LABEL: func.func @unsupported_minnumf(
// CHECK-NOT: ame.
// CHECK: linalg.generic
// CHECK: arith.minnumf
// CHECK-NOT: ame.
// CHECK: return

func.func @unsupported_narrow_rounding(%a: memref<5x7xf32>,
                                       %c: memref<5x7xbf16>) {
  linalg.generic {indexing_maps = [#id, #id],
                  iterator_types = ["parallel", "parallel"]}
      ins(%a : memref<5x7xf32>) outs(%c : memref<5x7xbf16>) {
  ^bb0(%x: f32, %old: bf16):
    %result = arith.truncf %x downward : f32 to bf16
    linalg.yield %result : bf16
  }
  return
}
// CHECK-LABEL: func.func @unsupported_narrow_rounding(
// CHECK-NOT: ame.
// CHECK: linalg.generic
// CHECK: arith.truncf {{.*}} downward
// CHECK-NOT: ame.
// CHECK: return

func.func @unsupported_integer_cast(%a: memref<5x7xi32>, %c: memref<5x7xf32>) {
  linalg.generic {indexing_maps = [#id, #id],
                  iterator_types = ["parallel", "parallel"]}
      ins(%a : memref<5x7xi32>) outs(%c : memref<5x7xf32>) {
  ^bb0(%x: i32, %old: f32):
    %result = arith.sitofp %x : i32 to f32
    linalg.yield %result : f32
  }
  return
}
// CHECK-LABEL: func.func @unsupported_integer_cast(
// CHECK-NOT: ame.
// CHECK: linalg.generic
// CHECK: arith.sitofp
// CHECK-NOT: ame.
// CHECK: return

// Without reassociation permission, a sum reduction must retain the original
// floating-point accumulation order.
func.func @ordered_sum(%a: memref<5x7xf32>, %c: memref<5xf32>) {
  linalg.generic {indexing_maps = [#id, affine_map<(i, j) -> (i)>],
                  iterator_types = ["parallel", "reduction"]}
      ins(%a : memref<5x7xf32>) outs(%c : memref<5xf32>) {
  ^bb0(%x: f32, %old: f32):
    %sum = arith.addf %old, %x : f32
    linalg.yield %sum : f32
  }
  return
}
// CHECK-LABEL: func.func @ordered_sum(
// CHECK-NOT: ame.
// CHECK: linalg.generic
// CHECK: arith.addf
// CHECK-NOT: ame.
// CHECK: return

func.func @unsupported_f64(%a: memref<5x7xf64>, %b: memref<5x7xf64>,
                           %c: memref<5x7xf64>) {
  linalg.generic {indexing_maps = [#id, #id, #id],
                  iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : memref<5x7xf64>, memref<5x7xf64>)
      outs(%c : memref<5x7xf64>) {
  ^bb0(%x: f64, %y: f64, %old: f64):
    %sum = arith.addf %x, %y : f64
    linalg.yield %sum : f64
  }
  return
}
// CHECK-LABEL: func.func @unsupported_f64(
// CHECK-NOT: ame.
// CHECK: linalg.generic
// CHECK: arith.addf
// CHECK-NOT: ame.
// CHECK: return

// RUN: buddy-opt %s -linalg-to-xsai-ame | FileCheck %s --implicit-check-not=xsai_ame.mzero --implicit-check-not=xsai_ame.msyncregreset
// RUN: buddy-opt %s -linalg-to-xsai-ame -lower-xsai-ame | FileCheck %s --check-prefix=LLVM
// LLVM-LABEL: func.func @static_matmul
// LLVM: llvm.call_intrinsic "llvm.riscv.xsai.zames.mla"
// LLVM: llvm.call_intrinsic "llvm.riscv.xsai.zames.mlbt"
// LLVM: llvm.call_intrinsic "llvm.riscv.xsai.zames.mlc"
// LLVM: llvm.call_intrinsic "llvm.riscv.xsai.zames.mmacc"
// LLVM: llvm.call_intrinsic "llvm.riscv.xsai.zames.msc"

// Exactly one complete tile lowers directly to mma.
// CHECK-LABEL: func.func @static_matmul
// CHECK: %[[A:.*]] = memref.alloc() : memref<128x32xf16>
// CHECK: %[[B:.*]] = memref.alloc() : memref<32x128xf16>
// CHECK: %[[C:.*]] = memref.alloc() : memref<128x128xf32>
// CHECK: linalg.fill {{.*}} outs(%[[C]] : memref<128x128xf32>)
// CHECK: %[[TA:.*]] = xsai_ame.load %[[A]] : memref<128x32xf16> -> !xsai_ame.tile<a, 128x32, fp16>
// CHECK: %[[TB:.*]] = xsai_ame.load %[[B]] <transpose = true> : memref<32x128xf16> -> !xsai_ame.tile<b, 128x32, fp16>
// CHECK: %[[TC:.*]] = xsai_ame.load %[[C]] : memref<128x128xf32> -> !xsai_ame.tile<c, 128x128, fp32>
// CHECK: %[[RESULT:.*]] = xsai_ame.mma %[[TA]], %[[TB]], %[[TC]]
// CHECK: xsai_ame.store %[[RESULT]], %[[C]] : !xsai_ame.tile<c, 128x128, fp32>, memref<128x128xf32>
// CHECK-NOT: linalg.matmul
// CHECK: return
func.func @static_matmul() {
  %a = memref.alloc() : memref<128x32xf16>
  %b = memref.alloc() : memref<32x128xf16>
  %c = memref.alloc() : memref<128x128xf32>
  %initial = arith.constant 7.0 : f32
  linalg.fill ins(%initial : f32) outs(%c : memref<128x128xf32>)
  linalg.matmul ins(%a, %b : memref<128x32xf16>, memref<32x128xf16>)
               outs(%c : memref<128x128xf32>)
  return
}

// Only complete tiles lower: partial tiles must be padded on tensors, before
// bufferization; buffer matmul are never padded.
// CHECK-LABEL: func.func @partial_tile
// CHECK-NOT: xsai_ame.
// CHECK: linalg.matmul ins({{.*}} : memref<4x8xf16>, memref<8x6xf16>) outs({{.*}} : memref<4x6xf32>)
// CHECK-NOT: xsai_ame.
// CHECK: return
func.func @partial_tile() {
  %a = memref.alloc() : memref<4x8xf16>
  %b = memref.alloc() : memref<8x6xf16>
  %c = memref.alloc() : memref<4x6xf32>
  linalg.matmul ins(%a, %b : memref<4x8xf16>, memref<8x6xf16>)
               outs(%c : memref<4x6xf32>)
  return
}

// Larger static matmul are not tiled on buffers either.
// CHECK-LABEL: func.func @tiled_matmul
// CHECK-NOT: xsai_ame.
// CHECK: linalg.matmul ins({{.*}} : memref<129x65xf16>, memref<65x129xf16>) outs({{.*}} : memref<129x129xf32>)
// CHECK-NOT: xsai_ame.
// CHECK: return
func.func @tiled_matmul() {
  %a = memref.alloc() : memref<129x65xf16>
  %b = memref.alloc() : memref<65x129xf16>
  %c = memref.alloc() : memref<129x129xf32>
  linalg.matmul ins(%a, %b : memref<129x65xf16>, memref<65x129xf16>)
               outs(%c : memref<129x129xf32>)
  return
}

// Dynamic shapes must be tiled before bufferization.
// CHECK-LABEL: func.func @dynamic_matmul
// CHECK-NOT: xsai_ame.
// CHECK: linalg.matmul ins({{.*}} : memref<?x?xf16>, memref<?x?xf16>) outs({{.*}} : memref<?x?xf32>)
// CHECK-NOT: xsai_ame.
// CHECK: return
func.func @dynamic_matmul(%m: index, %k: index, %n: index) {
  %a = memref.alloc(%m, %k) : memref<?x?xf16>
  %b = memref.alloc(%k, %n) : memref<?x?xf16>
  %c = memref.alloc(%m, %n) : memref<?x?xf32>
  linalg.matmul ins(%a, %b : memref<?x?xf16>, memref<?x?xf16>)
               outs(%c : memref<?x?xf32>)
  return
}

// Potentially aliasing function arguments are left unchanged because the XSAIAME
// path loads whole tiles before writing C.
// CHECK-LABEL: func.func @possibly_aliasing
// CHECK-NOT: xsai_ame.
// CHECK: linalg.matmul
// CHECK-NOT: xsai_ame.
// CHECK: return
func.func @possibly_aliasing(%a: memref<128x32xf16>, %b: memref<32x128xf16>,
                             %c: memref<128x128xf32>) {
  linalg.matmul ins(%a, %b : memref<128x32xf16>, memref<32x128xf16>)
               outs(%c : memref<128x128xf32>)
  return
}

// Unsupported layouts and accumulator/input types remain Linalg.
// CHECK-LABEL: func.func @nonunit_minor_stride
// CHECK-NOT: xsai_ame.
// CHECK: linalg.matmul
// CHECK-NOT: xsai_ame.
// CHECK: return
func.func @nonunit_minor_stride() {
  %a = memref.alloc() : memref<128x32xf16, strided<[64, 2]>>
  %b = memref.alloc() : memref<32x128xf16>
  %c = memref.alloc() : memref<128x128xf32>
  linalg.matmul ins(%a, %b : memref<128x32xf16, strided<[64, 2]>>, memref<32x128xf16>)
               outs(%c : memref<128x128xf32>)
  return
}

// CHECK-LABEL: func.func @nondefault_memory_space
// CHECK-NOT: xsai_ame.
// CHECK: linalg.matmul
// CHECK-NOT: xsai_ame.
// CHECK: return
func.func @nondefault_memory_space() {
  %a = memref.alloc() : memref<128x32xf16, 3>
  %b = memref.alloc() : memref<32x128xf16>
  %c = memref.alloc() : memref<128x128xf32>
  linalg.matmul ins(%a, %b : memref<128x32xf16, 3>, memref<32x128xf16>)
               outs(%c : memref<128x128xf32>)
  return
}

// Any dynamic operand keeps the matmul on Linalg, even when a static
// counterpart refines M.
// CHECK-LABEL: func.func @mixed_dimensions
// CHECK-NOT: xsai_ame.
// CHECK: linalg.matmul ins({{.*}} : memref<?x32xbf16>, memref<32x?xbf16>) outs({{.*}} : memref<128x?xf32>)
// CHECK-NOT: xsai_ame.
// CHECK: return
func.func @mixed_dimensions(%m: index, %n: index) {
  %a = memref.alloc(%m) : memref<?x32xbf16>
  %b = memref.alloc(%n) : memref<32x?xbf16>
  %c = memref.alloc(%n) : memref<128x?xf32>
  linalg.matmul ins(%a, %b : memref<?x32xbf16>, memref<32x?xbf16>)
               outs(%c : memref<128x?xf32>)
  return
}

// Native integer dot products retain their signed i32 accumulator.
// CHECK-LABEL: func.func @i8_accumulator
// CHECK: xsai_ame.mma {{.*}} : !xsai_ame.tile<a, 128x64, i8>, !xsai_ame.tile<b, 128x64, i8>, !xsai_ame.tile<c, 128x128, i32>
func.func @i8_accumulator() {
  %a = memref.alloc() : memref<128x64xi8>
  %b = memref.alloc() : memref<64x128xi8>
  %ci = memref.alloc() : memref<128x128xi32>
  linalg.matmul ins(%a, %b : memref<128x64xi8>, memref<64x128xi8>)
               outs(%ci : memref<128x128xi32>)
  return
}

// Mixed integer inputs with floating accumulation have different rounding
// semantics; preserve the original Linalg operation for the vector backend.
// CHECK-LABEL: func.func @mixed_i8_f32
// CHECK-NOT: xsai_ame.
// CHECK: linalg.matmul ins({{.*}} : memref<128x64xi8>, memref<64x128xi8>) outs({{.*}} : memref<128x128xf32>)
// CHECK-NOT: xsai_ame.
// CHECK: return
// LLVM-LABEL: func.func @mixed_i8_f32
// LLVM-NOT: llvm.riscv.xsai.zames
// LLVM: linalg.matmul ins({{.*}} : memref<128x64xi8>, memref<64x128xi8>) outs({{.*}} : memref<128x128xf32>)
// LLVM-NOT: llvm.riscv.xsai.zames
// LLVM: return
func.func @mixed_i8_f32() {
  %a = memref.alloc() : memref<128x64xi8>
  %b = memref.alloc() : memref<64x128xi8>
  %c = memref.alloc() : memref<128x128xf32>
  linalg.matmul ins(%a, %b : memref<128x64xi8>, memref<64x128xi8>)
               outs(%c : memref<128x128xf32>)
  return
}

// FP8 formats keep their typed views and distinct XSAIAME element tokens.
// CHECK-LABEL: func.func @fp8_formats
// CHECK: xsai_ame.load {{.*}} : memref<128x64xf8E4M3FN> -> !xsai_ame.tile<a, 128x64, fp8e4m3>
// CHECK: xsai_ame.load {{.*}} <transpose = true> : memref<64x128xf8E4M3FN> -> !xsai_ame.tile<b, 128x64, fp8e4m3>
// CHECK: xsai_ame.mma {{.*}} : !xsai_ame.tile<a, 128x64, fp8e4m3>, !xsai_ame.tile<b, 128x64, fp8e4m3>, !xsai_ame.tile<c, 128x128, fp32>
// CHECK: xsai_ame.load {{.*}} : memref<128x64xf8E5M2> -> !xsai_ame.tile<a, 128x64, fp8e5m2>
// CHECK: xsai_ame.load {{.*}} <transpose = true> : memref<64x128xf8E5M2> -> !xsai_ame.tile<b, 128x64, fp8e5m2>
// CHECK: xsai_ame.mma {{.*}} : !xsai_ame.tile<a, 128x64, fp8e5m2>, !xsai_ame.tile<b, 128x64, fp8e5m2>, !xsai_ame.tile<c, 128x128, fp32>
func.func @fp8_formats() {
  %a4 = memref.alloc() : memref<128x64xf8E4M3FN>
  %b4 = memref.alloc() : memref<64x128xf8E4M3FN>
  %a5 = memref.alloc() : memref<128x64xf8E5M2>
  %b5 = memref.alloc() : memref<64x128xf8E5M2>
  %c = memref.alloc() : memref<128x128xf32>
  linalg.matmul ins(%a4, %b4 : memref<128x64xf8E4M3FN>, memref<64x128xf8E4M3FN>)
               outs(%c : memref<128x128xf32>)
  linalg.matmul ins(%a5, %b5 : memref<128x64xf8E5M2>, memref<64x128xf8E5M2>)
               outs(%c : memref<128x128xf32>)
  return
}

// Do not silently interpret an already transposed NxK B as a KxN view.
// CHECK-LABEL: func.func @transposed_maps
// CHECK-NOT: xsai_ame.
// CHECK: linalg.matmul indexing_maps
// CHECK-NOT: xsai_ame.
// CHECK: return
func.func @transposed_maps() {
  %a = memref.alloc() : memref<128x32xf16>
  %b = memref.alloc() : memref<128x32xf16>
  %c = memref.alloc() : memref<128x128xf32>
  linalg.matmul indexing_maps = [affine_map<(m, n, k) -> (m, k)>,
                                 affine_map<(m, n, k) -> (n, k)>,
                                 affine_map<(m, n, k) -> (m, n)>]
      ins(%a, %b : memref<128x32xf16>, memref<128x32xf16>)
      outs(%c : memref<128x128xf32>)
  return
}

// CHECK-LABEL: func.func @unsigned_cast
// CHECK-NOT: xsai_ame.
// CHECK: linalg.matmul {cast = #linalg.type_fn<cast_unsigned>}
// CHECK-NOT: xsai_ame.
// CHECK: return
func.func @unsigned_cast() {
  %a = memref.alloc() : memref<128x64xi8>
  %b = memref.alloc() : memref<64x128xi8>
  %c = memref.alloc() : memref<128x128xi32>
  linalg.matmul {cast = #linalg.type_fn<cast_unsigned>}
      ins(%a, %b : memref<128x64xi8>, memref<64x128xi8>)
      outs(%c : memref<128x128xi32>)
  return
}

// CHECK-LABEL: func.func @tensor_semantics
// CHECK-NOT: xsai_ame.
// CHECK: linalg.matmul
// CHECK: return
func.func @tensor_semantics(%a: tensor<128x32xf16>, %b: tensor<32x128xf16>,
                            %c: tensor<128x128xf32>) -> tensor<128x128xf32> {
  %result = linalg.matmul ins(%a, %b : tensor<128x32xf16>, tensor<32x128xf16>)
                         outs(%c : tensor<128x128xf32>) -> tensor<128x128xf32>
  return %result : tensor<128x128xf32>
}

// Native MMA does not accept FP32 inputs or an FP16 accumulator.
// CHECK-LABEL: func.func @unsupported_types
// CHECK-NOT: xsai_ame.
// CHECK: linalg.matmul
// CHECK: linalg.matmul
// CHECK-NOT: xsai_ame.
// CHECK: return
func.func @unsupported_types() {
  %a = memref.alloc() : memref<128x16xf32>
  %b = memref.alloc() : memref<16x128xf32>
  %c = memref.alloc() : memref<128x128xf32>
  %ah = memref.alloc() : memref<128x32xf16>
  %bh = memref.alloc() : memref<32x128xf16>
  %ch = memref.alloc() : memref<128x128xf16>
  linalg.matmul ins(%a, %b : memref<128x16xf32>, memref<16x128xf32>)
               outs(%c : memref<128x128xf32>)
  linalg.matmul ins(%ah, %bh : memref<128x32xf16>, memref<32x128xf16>)
               outs(%ch : memref<128x128xf16>)
  return
}

// Static empty reductions must not construct an invalid zero-sized tile.
// CHECK-LABEL: func.func @empty_reduction
// CHECK-NOT: xsai_ame.
// CHECK: return
func.func @empty_reduction() {
  %a = memref.alloc() : memref<128x0xi8>
  %b = memref.alloc() : memref<0x128xi8>
  %c = memref.alloc() : memref<128x128xi32>
  linalg.matmul ins(%a, %b : memref<128x0xi8>, memref<0x128xi8>)
               outs(%c : memref<128x128xi32>)
  return
}

// Static complete extents permit target lowering even when the source row
// strides and subview offsets are dynamic. Dynamic layout is not a dynamic
// operand shape.
// CHECK-LABEL: func.func @static_subviews_dynamic_layout
// CHECK: %[[LA:.*]] = memref.subview {{.*}} to memref<128x32xf16, strided<[?, 1], offset: ?>>
// CHECK: %[[LB:.*]] = memref.subview {{.*}} to memref<32x128xf16, strided<[?, 1], offset: ?>>
// CHECK: %[[LC:.*]] = memref.subview {{.*}} to memref<128x128xf32, strided<[?, 1], offset: ?>>
// CHECK: xsai_ame.load %[[LA]] : memref<128x32xf16, strided<[?, 1], offset: ?>> -> !xsai_ame.tile<a, 128x32, fp16>
// CHECK: xsai_ame.load %[[LB]] <transpose = true> : memref<32x128xf16, strided<[?, 1], offset: ?>> -> !xsai_ame.tile<b, 128x32, fp16>
// CHECK: xsai_ame.load %[[LC]] : memref<128x128xf32, strided<[?, 1], offset: ?>> -> !xsai_ame.tile<c, 128x128, fp32>
// CHECK: xsai_ame.mma
// CHECK: xsai_ame.store {{.*}}, %[[LC]]
// CHECK-NOT: linalg.matmul
// CHECK: return
func.func @static_subviews_dynamic_layout(%m: index, %n: index, %k: index,
                                          %i: index, %j: index) {
  %a_base = memref.alloc(%m, %k) : memref<?x?xf16>
  %b_base = memref.alloc(%k, %n) : memref<?x?xf16>
  %c_base = memref.alloc(%m, %n) : memref<?x?xf32>
  %a = memref.subview %a_base[%i, %j] [128, 32] [1, 1]
      : memref<?x?xf16> to memref<128x32xf16, strided<[?, 1], offset: ?>>
  %b = memref.subview %b_base[%i, %j] [32, 128] [1, 1]
      : memref<?x?xf16> to memref<32x128xf16, strided<[?, 1], offset: ?>>
  %c = memref.subview %c_base[%i, %j] [128, 128] [1, 1]
      : memref<?x?xf32> to memref<128x128xf32, strided<[?, 1], offset: ?>>
  linalg.matmul
      ins(%a, %b : memref<128x32xf16, strided<[?, 1], offset: ?>>,
                   memref<32x128xf16, strided<[?, 1], offset: ?>>)
      outs(%c : memref<128x128xf32, strided<[?, 1], offset: ?>>)
  return
}

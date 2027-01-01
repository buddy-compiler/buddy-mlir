// RUN: buddy-opt %s -linalg-tensor-matmul-pad-tile | FileCheck %s --check-prefix=TENSOR --implicit-check-not=memref. --implicit-check-not=xsai_ame.
// RUN: buddy-opt %s -linalg-tensor-matmul-pad-tile -canonicalize -cse -one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" -canonicalize -cse -linalg-to-xsai-ame | FileCheck %s --check-prefix=NATIVE
// RUN: buddy-opt %s -linalg-to-xsai-ame | FileCheck %s --check-prefix=UNCHANGED --implicit-check-not=xsai_ame.
// RUN: buddy-opt %s -linalg-tensor-matmul-pad-tile -canonicalize -cse | FileCheck %s --check-prefix=STATIC

// Tensor tiling preserves functional result semantics. Each axis is peeled:
// complete tiles slice the operands directly, and only the single tail tile
// pads its valid part to a complete tile. The original C stays available as a
// separate result; empty ranges skip every loop and tail.
// TENSOR-LABEL: func.func @tensor_dynamic
// TENSOR-SAME: %[[A:[a-zA-Z0-9_]+]]: tensor<?x?xf16>, %[[B:[a-zA-Z0-9_]+]]: tensor<?x?xf16>, %[[C:[a-zA-Z0-9_]+]]: tensor<?x?xf32>
// TENSOR-NOT: tensor.pad
// TENSOR: %[[ML:.*]] = scf.for %[[MI:.*]] = {{.*}} iter_args(%[[MC:.*]] = %[[C]])
// TENSOR: %[[NL:.*]] = scf.for %[[NI:.*]] = {{.*}} iter_args(%[[NC:.*]] = %[[MC]])
// TENSOR: %[[CT:.*]] = tensor.extract_slice %[[NC]][%[[MI]], %[[NI]]] [128, 128] [1, 1] : tensor<?x?xf32> to tensor<128x128xf32>
// TENSOR: %[[KL:.*]] = scf.for %[[KI:.*]] = {{.*}} iter_args(%[[ACC:.*]] = %[[CT]]) -> (tensor<128x128xf32>)
// TENSOR: %[[AT:.*]] = tensor.extract_slice %[[A]][%[[MI]], %[[KI]]] [128, 32] [1, 1] : tensor<?x?xf16> to tensor<128x32xf16>
// TENSOR: %[[BT:.*]] = tensor.extract_slice %[[B]][%[[KI]], %[[NI]]] [32, 128] [1, 1] : tensor<?x?xf16> to tensor<32x128xf16>
// TENSOR: %[[NEXT:.*]] = linalg.matmul ins(%[[AT]], %[[BT]] : tensor<128x32xf16>, tensor<32x128xf16>) outs(%[[ACC]] : tensor<128x128xf32>) -> tensor<128x128xf32>
// TENSOR: scf.yield %[[NEXT]]
// TENSOR: %[[KTAIL:.*]] = scf.if {{.*}} -> (tensor<128x128xf32>) {
// TENSOR: %[[AV:.*]] = tensor.extract_slice %[[A]][%[[MI]], %{{.*}}] [128, %{{.*}}] [1, 1] : tensor<?x?xf16> to tensor<128x?xf16>
// TENSOR: %[[AP:.*]] = tensor.pad %[[AV]] low[0, 0] high[0, %{{.*}}] {
// TENSOR: tensor.yield {{.*}} : f16
// TENSOR: } : tensor<128x?xf16> to tensor<128x32xf16>
// TENSOR: %[[BV:.*]] = tensor.extract_slice %[[B]][%{{.*}}, %[[NI]]] [%{{.*}}, 128] [1, 1] : tensor<?x?xf16> to tensor<?x128xf16>
// TENSOR: %[[BP:.*]] = tensor.pad %[[BV]] low[0, 0] high[%{{.*}}, 0] {
// TENSOR: tensor.yield {{.*}} : f16
// TENSOR: } : tensor<?x128xf16> to tensor<32x128xf16>
// TENSOR: %[[TAILR:.*]] = linalg.matmul ins(%[[AP]], %[[BP]] : tensor<128x32xf16>, tensor<32x128xf16>) outs(%[[KL]] : tensor<128x128xf32>) -> tensor<128x128xf32>
// TENSOR: scf.yield %[[TAILR]]
// TENSOR: } else {
// TENSOR: scf.yield %[[KL]]
// TENSOR: %[[INSERTED:.*]] = tensor.insert_slice %[[KTAIL]] into %[[NC]][%[[MI]], %[[NI]]] [128, 128] [1, 1]
// TENSOR: scf.yield %[[INSERTED]]
// N tail: C is padded to a complete tile and only its valid part is inserted.
// TENSOR: %[[NTAIL:.*]] = scf.if {{.*}} -> (tensor<?x?xf32>) {
// TENSOR: %[[CV:.*]] = tensor.extract_slice %[[NL]][%[[MI]], %[[N0:.*]]] [128, %[[NS:.*]]] [1, 1] : tensor<?x?xf32> to tensor<128x?xf32>
// TENSOR: tensor.pad %[[CV]] low[0, 0] high[0, %{{.*}}] {
// TENSOR: tensor.yield {{.*}} : f32
// TENSOR: } : tensor<128x?xf32> to tensor<128x128xf32>
// TENSOR: %[[CROP:.*]] = tensor.extract_slice %{{.*}}[0, 0] [128, %[[NS]]] [1, 1] : tensor<128x128xf32> to tensor<128x?xf32>
// TENSOR: tensor.insert_slice %[[CROP]] into %[[NL]][%[[MI]], %[[N0]]] [128, %[[NS]]] [1, 1]
// TENSOR: } else {
// TENSOR: scf.yield %[[NL]]
// TENSOR: %[[MTAIL:.*]] = scf.if {{.*}} -> (tensor<?x?xf32>) {
// TENSOR: } else {
// TENSOR: scf.yield %[[ML]]
// TENSOR: return %[[MTAIL]], %[[C]]
// NATIVE-LABEL: func.func @tensor_dynamic
// NATIVE: scf.for
// NATIVE: scf.for
// NATIVE: %[[INIT:.*]] = xsai_ame.load {{.*}} -> !xsai_ame.tile<c, 128x128, fp32>
// NATIVE: scf.for {{.*}} iter_args(%[[TACC:.*]] = %[[INIT]])
// NATIVE: %[[TA:.*]] = xsai_ame.load {{.*}} -> !xsai_ame.tile<a, 128x32, fp16>
// NATIVE: %[[TB:.*]] = xsai_ame.load {{.*}} <transpose = true> : {{.*}} -> !xsai_ame.tile<b, 128x32, fp16>
// NATIVE: %[[TR:.*]] = xsai_ame.mma %[[TA]], %[[TB]], %[[TACC]]
// NATIVE: scf.yield %[[TR]]
// NATIVE: xsai_ame.store
// The padded K tail lowers from its contiguous complete scratch tiles.
// NATIVE: xsai_ame.load {{.*}} : memref<128x32xf16> -> !xsai_ame.tile<a, 128x32, fp16>
// NATIVE: xsai_ame.load {{.*}} <transpose = true> : memref<32x128xf16> -> !xsai_ame.tile<b, 128x32, fp16>
// NATIVE: xsai_ame.mma
// NATIVE-NOT: linalg.matmul
// NATIVE: return
// UNCHANGED-LABEL: func.func @tensor_dynamic
// UNCHANGED: linalg.matmul
func.func @tensor_dynamic(%a: tensor<?x?xf16>, %b: tensor<?x?xf16>,
                          %c: tensor<?x?xf32>) -> (tensor<?x?xf32>, tensor<?x?xf32>) {
  %r = linalg.matmul ins(%a, %b : tensor<?x?xf16>, tensor<?x?xf16>)
                     outs(%c : tensor<?x?xf32>) -> tensor<?x?xf32>
  return %r, %c : tensor<?x?xf32>, tensor<?x?xf32>
}

// A static counterpart can refine M/K, but a dynamic operand still selects
// tiling. Static M=4 and K=8 are tails padded to complete tiles, and only the
// valid C rows return into C's mixed static/dynamic type.
// TENSOR-LABEL: func.func @tensor_mixed
// TENSOR: scf.for {{.*}} -> (tensor<4x?xf32>)
// TENSOR: tensor.extract_slice {{.*}} [4, 128] [1, 1] : tensor<4x?xf32> to tensor<4x128xf32>
// TENSOR: } : tensor<4x128xf32> to tensor<128x128xf32>
// TENSOR: tensor.extract_slice {{.*}} [4, 8] [1, 1] : tensor<?x8xbf16> to tensor<4x8xbf16>
// TENSOR: } : tensor<4x8xbf16> to tensor<128x32xbf16>
// TENSOR: tensor.extract_slice {{.*}} [8, 128] [1, 1] : tensor<8x?xbf16> to tensor<8x128xbf16>
// TENSOR: } : tensor<8x128xbf16> to tensor<32x128xbf16>
// TENSOR: linalg.matmul ins({{.*}} : tensor<128x32xbf16>, tensor<32x128xbf16>) outs({{.*}} : tensor<128x128xf32>) -> tensor<128x128xf32>
// TENSOR: %[[MIXED_VALID:.*]] = tensor.extract_slice {{.*}}[0, 0] [4, 128] [1, 1] : tensor<128x128xf32> to tensor<4x128xf32>
// TENSOR: tensor.insert_slice %[[MIXED_VALID]] into {{.*}} [4, 128] [1, 1] : tensor<4x128xf32> into tensor<4x?xf32>
// NATIVE-LABEL: func.func @tensor_mixed
// NATIVE: xsai_ame.mma {{.*}}<a, 128x32, bf16>
func.func @tensor_mixed(%a: tensor<?x8xbf16>, %b: tensor<8x?xbf16>,
                        %c: tensor<4x?xf32>) -> tensor<4x?xf32> {
  %r = linalg.matmul ins(%a, %b : tensor<?x8xbf16>, tensor<8x?xbf16>)
                     outs(%c : tensor<4x?xf32>) -> tensor<4x?xf32>
  return %r : tensor<4x?xf32>
}

// mma multiplies signed integers: unsigned widening is neither tiled nor
// lowered.
// TENSOR-LABEL: func.func @tensor_unsigned
// TENSOR-NOT: scf.for
// TENSOR: linalg.matmul {cast = #linalg.type_fn<cast_unsigned>} ins({{.*}} : tensor<?x?xi8>, tensor<?x?xi8>) outs({{.*}} : tensor<?x?xi32>)
// TENSOR-NOT: scf.for
// TENSOR: return
// NATIVE-LABEL: func.func @tensor_unsigned
// NATIVE-NOT: xsai_ame.
// NATIVE: linalg.matmul {cast = #linalg.type_fn<cast_unsigned>}
// NATIVE-NOT: xsai_ame.
// NATIVE: return
func.func @tensor_unsigned(%a: tensor<?x?xi8>, %b: tensor<?x?xi8>,
                           %c: tensor<?x?xi32>) -> tensor<?x?xi32> {
  %r = linalg.matmul {cast = #linalg.type_fn<cast_unsigned>}
      ins(%a, %b : tensor<?x?xi8>, tensor<?x?xi8>)
      outs(%c : tensor<?x?xi32>) -> tensor<?x?xi32>
  return %r : tensor<?x?xi32>
}

// A static partial tile pads every operand to one complete tile and returns
// only the valid part of C.
// TENSOR-LABEL: func.func @tensor_static
// TENSOR-NOT: scf.for
// TENSOR: } : tensor<4x6xi32> to tensor<128x128xi32>
// TENSOR: } : tensor<4x8xi8> to tensor<128x64xi8>
// TENSOR: } : tensor<8x6xi8> to tensor<64x128xi8>
// TENSOR: linalg.matmul ins({{.*}} : tensor<128x64xi8>, tensor<64x128xi8>) outs({{.*}} : tensor<128x128xi32>) -> tensor<128x128xi32>
// TENSOR: tensor.extract_slice {{.*}}[0, 0] [4, 6] [1, 1] : tensor<128x128xi32> to tensor<4x6xi32>
// TENSOR: return
// NATIVE-LABEL: func.func @tensor_static
// NATIVE: xsai_ame.mma {{.*}}<a, 128x64, i8>
// NATIVE-NOT: linalg.matmul
// NATIVE: return
func.func @tensor_static(%a: tensor<4x8xi8>, %b: tensor<8x6xi8>,
                         %c: tensor<4x6xi32>) -> tensor<4x6xi32> {
  %r = linalg.matmul ins(%a, %b : tensor<4x8xi8>, tensor<8x6xi8>)
                     outs(%c : tensor<4x6xi32>) -> tensor<4x6xi32>
  return %r : tensor<4x6xi32>
}

// Non-default indexing maps are not reinterpreted as ordinary A[M,K]*B[K,N].
// TENSOR-LABEL: func.func @tensor_transposed
// TENSOR-NOT: tensor.pad
// TENSOR: linalg.matmul indexing_maps
// TENSOR: return
func.func @tensor_transposed(%a: tensor<?x?xf32>, %b: tensor<?x?xf32>,
                             %c: tensor<?x?xf32>) -> tensor<?x?xf32> {
  %r = linalg.matmul indexing_maps = [affine_map<(m,n,k) -> (m,k)>,
                                      affine_map<(m,n,k) -> (n,k)>,
                                      affine_map<(m,n,k) -> (m,n)>]
      ins(%a, %b : tensor<?x?xf32>, tensor<?x?xf32>)
      outs(%c : tensor<?x?xf32>) -> tensor<?x?xf32>
  return %r : tensor<?x?xf32>
}

// The row capacity is 64 bytes, not 64 elements. A half K32 is exactly one
// complete tile; K33 slices the complete K32 tile and pads only its K1 tail,
// carrying the first dot into the tail accumulation.
// STATIC-LABEL: func.func @tensor_half_k32
// STATIC-NOT: tensor.pad
// STATIC-NOT: tensor.extract_slice
// STATIC-NOT: scf.for
// STATIC: linalg.matmul ins({{.*}} : tensor<128x32xf16>, tensor<32x128xf16>) outs({{.*}} : tensor<128x128xf32>)
// STATIC: return
func.func @tensor_half_k32(%a: tensor<128x32xf16>, %b: tensor<32x128xf16>,
                           %c: tensor<128x128xf32>) -> tensor<128x128xf32> {
  %r = linalg.matmul ins(%a, %b : tensor<128x32xf16>, tensor<32x128xf16>)
      outs(%c : tensor<128x128xf32>) -> tensor<128x128xf32>
  return %r : tensor<128x128xf32>
}

// STATIC-LABEL: func.func @tensor_half_k33
// STATIC-NOT: tensor.pad
// STATIC: tensor.extract_slice {{.*}}[0, 0] [128, 32] [1, 1] : tensor<128x33xf16> to tensor<128x32xf16>
// STATIC: tensor.extract_slice {{.*}}[0, 0] [32, 128] [1, 1] : tensor<33x128xf16> to tensor<32x128xf16>
// STATIC: %[[HMAIN:.*]] = linalg.matmul ins({{.*}} : tensor<128x32xf16>, tensor<32x128xf16>) outs({{.*}} : tensor<128x128xf32>)
// STATIC: tensor.extract_slice {{.*}}[0, 32] [128, 1] [1, 1] : tensor<128x33xf16> to tensor<128x1xf16>
// STATIC: tensor.pad {{.*}} low[0, 0] high[0, 31]
// STATIC: } : tensor<128x1xf16> to tensor<128x32xf16>
// STATIC: tensor.extract_slice {{.*}}[32, 0] [1, 128] [1, 1] : tensor<33x128xf16> to tensor<1x128xf16>
// STATIC: tensor.pad {{.*}} low[0, 0] high[31, 0]
// STATIC: } : tensor<1x128xf16> to tensor<32x128xf16>
// STATIC: linalg.matmul ins({{.*}} : tensor<128x32xf16>, tensor<32x128xf16>) outs(%[[HMAIN]] : tensor<128x128xf32>)
// STATIC-NOT: linalg.matmul
// STATIC: return
func.func @tensor_half_k33(%a: tensor<128x33xf16>, %b: tensor<33x128xf16>,
                           %c: tensor<128x128xf32>) -> tensor<128x128xf32> {
  %r = linalg.matmul ins(%a, %b : tensor<128x33xf16>, tensor<33x128xf16>)
      outs(%c : tensor<128x128xf32>) -> tensor<128x128xf32>
  return %r : tensor<128x128xf32>
}

// Only matmul mma computes are tiled: FP32 inputs and an FP16 accumulator
// (unpromoted) stay whole Linalg for the vector backend.
// STATIC-LABEL: func.func @tensor_float_k17
// STATIC-NOT: tensor.pad
// STATIC-NOT: tensor.extract_slice
// STATIC: linalg.matmul ins({{.*}} : tensor<128x17xf32>, tensor<17x128xf32>) outs({{.*}} : tensor<128x128xf32>)
// STATIC-NOT: linalg.matmul
// STATIC: return
func.func @tensor_float_k17(%a: tensor<128x17xf32>, %b: tensor<17x128xf32>,
                            %c: tensor<128x128xf32>) -> tensor<128x128xf32> {
  %r = linalg.matmul ins(%a, %b : tensor<128x17xf32>, tensor<17x128xf32>)
      outs(%c : tensor<128x128xf32>) -> tensor<128x128xf32>
  return %r : tensor<128x128xf32>
}

// A static empty reduction leaves C unchanged without building any tile.
// STATIC-LABEL: func.func @tensor_static_empty
// STATIC-SAME: %{{.*}}: tensor<128x0xi8>, %{{.*}}: tensor<0x128xi8>, %[[EMPTY_C:[a-zA-Z0-9_]+]]: tensor<128x128xi32>
// STATIC-NOT: linalg.matmul
// STATIC: return %[[EMPTY_C]]
func.func @tensor_static_empty(%a: tensor<128x0xi8>, %b: tensor<0x128xi8>,
                               %c: tensor<128x128xi32>) -> tensor<128x128xi32> {
  %r = linalg.matmul ins(%a, %b : tensor<128x0xi8>, tensor<0x128xi8>)
      outs(%c : tensor<128x128xi32>) -> tensor<128x128xi32>
  return %r : tensor<128x128xi32>
}

// TENSOR-LABEL: func.func @tensor_float_dynamic
// TENSOR-NOT: scf.for
// TENSOR: linalg.matmul ins({{.*}} : tensor<?x?xf32>, tensor<?x?xf32>) outs({{.*}} : tensor<?x?xf32>)
// TENSOR: return
func.func @tensor_float_dynamic(%a: tensor<?x?xf32>, %b: tensor<?x?xf32>,
                                %c: tensor<?x?xf32>) -> tensor<?x?xf32> {
  %r = linalg.matmul ins(%a, %b : tensor<?x?xf32>, tensor<?x?xf32>)
      outs(%c : tensor<?x?xf32>) -> tensor<?x?xf32>
  return %r : tensor<?x?xf32>
}

// STATIC-LABEL: func.func @tensor_half_accumulator
// STATIC-NOT: tensor.extract_slice
// STATIC: linalg.matmul ins({{.*}} : tensor<128x33xf16>, tensor<33x128xf16>) outs({{.*}} : tensor<128x128xf16>)
// STATIC: return
func.func @tensor_half_accumulator(%a: tensor<128x33xf16>, %b: tensor<33x128xf16>,
                                   %c: tensor<128x128xf16>) -> tensor<128x128xf16> {
  %r = linalg.matmul ins(%a, %b : tensor<128x33xf16>, tensor<33x128xf16>)
      outs(%c : tensor<128x128xf16>) -> tensor<128x128xf16>
  return %r : tensor<128x128xf16>
}

// Tiling happens only before bufferization: buffer matmul are left unchanged.
// STATIC-LABEL: func.func @buffer_untouched
// STATIC-NOT: memref.subview
// STATIC: linalg.matmul ins({{.*}} : memref<129x65xi8>, memref<65x129xi8>) outs({{.*}} : memref<129x129xi32>)
// STATIC: return
func.func @buffer_untouched(%a: memref<129x65xi8>, %b: memref<65x129xi8>,
                            %c: memref<129x129xi32>) {
  linalg.matmul ins(%a, %b : memref<129x65xi8>, memref<65x129xi8>)
               outs(%c : memref<129x129xi32>)
  return
}

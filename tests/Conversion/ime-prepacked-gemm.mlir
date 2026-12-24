// RUN: split-file %s %t
// RUN: buddy-opt %t/gemm.mlir -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=16x32 prepacked-gemm-count=1 fold-gemm-zero-init=true pair-gemm-rows=true' | FileCheck %s
// RUN: buddy-opt %t/gemm.mlir -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=16x32 prepacked-gemm-count=1 fold-gemm-zero-init=true pair-gemm-rows=true' -lower-ime=target=k3 | FileCheck %s --check-prefix=ASM
// RUN: buddy-opt %t/gemm.mlir -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=16x32 prepacked-gemm-count=1' | FileCheck %s --check-prefix=OFF --implicit-check-not=pair_rows --implicit-check-not=zero_init
// RUN: not buddy-opt %t/gemm.mlir -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=16x32' 2>&1 | FileCheck %s --check-prefix=COUNT
// RUN: not buddy-opt %t/stride.mlir -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=16x32 prepacked-gemm-count=1' 2>&1 | FileCheck %s --check-prefix=STRIDE
// RUN: not buddy-opt %t/partial.mlir -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=16x32 prepacked-gemm-count=1' 2>&1 | FileCheck %s --check-prefix=PARTIAL
// RUN: not buddy-opt %t/invalid.mlir -lower-ime=target=k3 2>&1 | FileCheck %s --check-prefix=INVALID

//--- gemm.mlir
// COUNT: packed IME weight count mismatch
// Dynamic strides need checks, but inserting them must not hide the zero copy.
// OFF-LABEL: func.func @packed_init(
// OFF: memref.copy
// CHECK-LABEL: func.func @packed_init(
// CHECK-NOT: memref.copy
// CHECK-COUNT-2: cf.assert
// CHECK: memref.collapse_shape
// CHECK: memref.subview
// CHECK-NOT: ime.pack_b_f16
// CHECK: ime.gemm_f16 {{.*}}pair_rows, zero_init
memref.global "private" constant @zeros : memref<16x32xf16> = dense<0.0>
func.func @packed_init(%a: memref<16x16xf16>, %b: memref<16x32xf16, strided<[?, ?], offset: ?>> {buddy.ime_n32k8}) -> memref<16x32xf16> {
  %z = memref.get_global @zeros : memref<16x32xf16>
  %c = memref.alloc() : memref<16x32xf16>
  memref.copy %z, %c : memref<16x32xf16> to memref<16x32xf16>
  linalg.matmul ins(%a, %b : memref<16x16xf16>, memref<16x32xf16, strided<[?, ?], offset: ?>>)
    outs(%c : memref<16x32xf16>)
  return %c : memref<16x32xf16>
}

// Reuse one B panel for the paired rows and keep the final eight rows.
memref.global "private" constant @z24 : memref<24x32xf16> = dense<0.0>
// CHECK-LABEL: func.func @tail(
// CHECK: %[[END:.*]] = arith.constant 16 : index
// CHECK: ime.pack_b_f16
// CHECK: scf.for %[[ROW:.*]] = {{.*}} to %[[END]] step %[[END]]
// CHECK: ime.gemm_f16 {{.*}}, %[[B:[a-zA-Z0-9_]+]], %[[ROW]], {{.*}}pair_rows, zero_init
// CHECK: }
// CHECK: ime.gemm_f16 {{.*}}, %[[B]], %[[END]], {{.*}}n = 32 : i64, zero_init
// CHECK: memref.dealloc %[[B]]
// CHECK-NOT: ime.gemm_f16
// CHECK: return
// ASM-LABEL: func.func @tail(
// ASM: vmv.v.i v30, 0
// ASM-SAME: vle16.v v8, (t6)
// ASM-SAME: .word 0x9e81482b
// ASM-NOT: vle16.v
// ASM-SAME: .word 0x9e834c2b
// ASM: .word 0x9e81482b
// ASM-NOT: .word 0x9e834c2b
// ASM: return
func.func @tail(%a: memref<24x16xf16>, %b: memref<16x32xf16>) -> memref<24x32xf16> {
  %z = memref.get_global @z24 : memref<24x32xf16>
  %c = memref.alloc() : memref<24x32xf16>
  memref.copy %z, %c : memref<24x32xf16> to memref<24x32xf16>
  linalg.matmul ins(%a, %b : memref<24x16xf16>, memref<16x32xf16>) outs(%c : memref<24x32xf16>)
  return %c : memref<24x32xf16>
}

// A negative zero initializer or intervening store requires reading C.
memref.global "private" constant @z8 : memref<8x32xf16> = dense<0.0>
memref.global "private" constant @negative : memref<8x32xf16> = dense<-0.0>
// CHECK-LABEL: func.func @keep_negative(
// CHECK: memref.copy
// CHECK: ime.gemm_f16
// CHECK-NOT: zero_init
// CHECK: return
// ASM-LABEL: func.func @keep_negative(
// ASM: vluxei32.v
// ASM-SAME: vfwcvt.f.f.v
func.func @keep_negative(%a: memref<8x16xf16>, %b: memref<16x32xf16>) -> memref<8x32xf16> {
  %z = memref.get_global @negative : memref<8x32xf16>
  %c = memref.alloc() : memref<8x32xf16>
  memref.copy %z, %c : memref<8x32xf16> to memref<8x32xf16>
  linalg.matmul ins(%a, %b : memref<8x16xf16>, memref<16x32xf16>) outs(%c : memref<8x32xf16>)
  return %c : memref<8x32xf16>
}

// CHECK-LABEL: func.func @modified(
// CHECK: memref.copy
// CHECK: ime.gemm_f16
// CHECK-NOT: zero_init
// CHECK: return
func.func @modified(%a: memref<8x16xf16>, %b: memref<16x32xf16>) -> memref<8x32xf16> {
  %z = memref.get_global @z8 : memref<8x32xf16>
  %c = memref.alloc() : memref<8x32xf16>
  memref.copy %z, %c : memref<8x32xf16> to memref<8x32xf16>
  %i = arith.constant 0 : index
  %v = arith.constant 2.0 : f16
  memref.store %v, %c[%i, %i] : memref<8x32xf16>
  linalg.matmul ins(%a, %b : memref<8x16xf16>, memref<16x32xf16>) outs(%c : memref<8x32xf16>)
  return %c : memref<8x32xf16>
}

//--- stride.mlir
// STRIDE: packed IME weight requires contiguous storage
func.func @strided(%a: memref<8x16xf16>,
                   %b: memref<16x32xf16, strided<[64, 2]>> {buddy.ime_n32k8},
                   %c: memref<8x32xf16>) {
  linalg.matmul ins(%a, %b : memref<8x16xf16>, memref<16x32xf16, strided<[64, 2]>>)
    outs(%c : memref<8x32xf16>)
  return
}

//--- partial.mlir
// PARTIAL: packed IME weight requires complete 8-row tiles
memref.global "private" constant @zeros : memref<17x32xf16> = dense<0.0>
func.func @partial(%a: memref<17x16xf16>, %b: memref<16x32xf16> {buddy.ime_n32k8}) -> memref<17x32xf16> {
  %z = memref.get_global @zeros : memref<17x32xf16>
  %c = memref.alloc() : memref<17x32xf16>
  memref.copy %z, %c : memref<17x32xf16> to memref<17x32xf16>
  linalg.matmul ins(%a, %b : memref<17x16xf16>, memref<16x32xf16>) outs(%c : memref<17x32xf16>)
  return %c : memref<17x32xf16>
}

//--- invalid.mlir
// INVALID: paired A100 GEMM requires zero_init and 16 valid rows
func.func @past_end(%c: memref<24x32xf16>, %a: memref<384xf16>, %b: memref<512xf16>) {
  %r = arith.constant 16 : index
  %col = arith.constant 0 : index
  ime.gemm_f16 %c, %a, %b, %r, %col {k = 16 : i64, n = 32 : i64, pair_rows, zero_init} : memref<24x32xf16>, memref<384xf16>, memref<512xf16>
  return
}

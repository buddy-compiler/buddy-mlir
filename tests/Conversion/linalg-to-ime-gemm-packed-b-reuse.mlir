// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=16x32 prepacked-gemm-count=1 fold-gemm-zero-init=true pair-gemm-rows=true' | FileCheck %s
// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=16x32 prepacked-gemm-count=1 fold-gemm-zero-init=true pair-gemm-rows=true' -lower-ime=target=k3 | FileCheck %s --check-prefix=ASM
// RUN: not buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=16x32' 2>&1 | FileCheck %s --check-prefix=COUNT

// COUNT: packed IME weight count mismatch
// CHECK-LABEL: func.func @reuse_packed_weights_for_16_rows_and_8_row_tail
// CHECK: %[[TAIL:.*]] = arith.constant 16 : index
// CHECK-NOT: memref.copy
// CHECK-COUNT-2: cf.assert
// CHECK-NOT: ime.pack_b_f16
// CHECK: %[[PANEL:.*]] = memref.subview
// CHECK: ime.gemm_f16 {{.*}}, %[[PANEL]], {{.*}}pair_rows, zero_init
// CHECK: ime.gemm_f16 {{.*}}, %[[PANEL]], %[[TAIL]], {{.*}}n = 32 : i64, zero_init
// CHECK-NOT: ime.gemm_f16
// CHECK: return

// The second set of accumulators uses the B registers loaded for the first.
// ASM: vle16.v v8, (t6)
// ASM-SAME: smt.vfwmadot v16, v2, v8
// ASM-NOT: vle16.v
// ASM-SAME: smt.vfwmadot v24, v6, v8
// ASM: smt.vfwmadot v16, v2, v8
// ASM-NOT: smt.vfwmadot v24
// ASM: return
memref.global "private" constant @zeros : memref<24x32xf16> = dense<0.0>
func.func @reuse_packed_weights_for_16_rows_and_8_row_tail(
    %a: memref<24x16xf16>,
    %b: memref<16x32xf16, strided<[?, ?], offset: ?>> {buddy.ime_n32k8})
    -> memref<24x32xf16> {
  %z = memref.get_global @zeros : memref<24x32xf16>
  %c = memref.alloc() : memref<24x32xf16>
  memref.copy %z, %c : memref<24x32xf16> to memref<24x32xf16>
  linalg.matmul ins(%a, %b : memref<24x16xf16>, memref<16x32xf16, strided<[?, ?], offset: ?>>)
    outs(%c : memref<24x32xf16>)
  return %c : memref<24x32xf16>
}

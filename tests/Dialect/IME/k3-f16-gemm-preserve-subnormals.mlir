// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true' | FileCheck %s --check-prefix=NATIVE
// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true a100-gemm-preserve-subnormals=true' | FileCheck %s --check-prefix=PRESERVE
// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true a100-gemm-preserve-subnormals=true' -lower-ime=target=k3 | FileCheck %s --check-prefix=ASM
// RUN: not buddy-opt %s -lower-linalg-to-ime='target=k3 a100-gemm-preserve-subnormals=true' 2>&1 | FileCheck %s --check-prefix=ERROR

// NATIVE-LABEL: func.func @gemm
// NATIVE-NOT: math.ctlz
// NATIVE: ime.pack_b_f16
// NATIVE: ime.gemm_f16 {{.*}} {k = 16 : i64, n = 64 : i64}
// NATIVE-NOT: vector.gather
// NATIVE-NOT: math.ctlz
// NATIVE: return

// PRESERVE-LABEL: func.func @gemm
// PRESERVE: vector.reduction <minui>
// PRESERVE: vector.reduction <maxui>
// PRESERVE: math.ctlz
// PRESERVE: ime.pack_b_f16
// PRESERVE: math.ctlz
// PRESERVE: arith.mulf {{.*}} : vector<256xf16>
// PRESERVE: vector.gather
// PRESERVE-NOT: vector.gather
// PRESERVE-COUNT-8: vector.fma
// PRESERVE: ime.gemm_f16 {{.*}} {k = 16 : i64, n = 64 : i64}
// PRESERVE: ime.gemm_f16 {{.*}} scale {{.*}} {k = 16 : i64, n = 64 : i64}

// ASM-LABEL: func.func @gemm
// ASM: llvm.inline_asm {{.*}}smt.vfwmadot
// ASM: llvm.inline_asm {{.*}}vmv.v.i v16, 0{{.*}}smt.vfwmadot{{.*}}vfmacc.vf v8, $5, v16{{.*}}vfncvt.f.f.w

// ERROR: a100-gemm-preserve-subnormals requires a100-gemm
func.func @gemm(%a: memref<16x16xf16>,
                %b: memref<16x64xf16, strided<[?, ?], offset: ?>>,
                %c: memref<16x64xf16>) {
  linalg.matmul ins(%a, %b : memref<16x16xf16>, memref<16x64xf16, strided<[?, ?], offset: ?>>)
                outs(%c : memref<16x64xf16>)
  return
}

// The export table selects safe scaling for the first B panel and widening
// RVV for the second. Packing still happens in both branches.
// NATIVE-LABEL: func.func @gemm_frozen_b
// NATIVE: ime.pack_b_f16 {{.*}} {k = 16 : i64}
// NATIVE-NOT: math.ctlz
// NATIVE: return
// PRESERVE-LABEL: func.func @gemm_frozen_b
// PRESERVE: math.ctlz
// PRESERVE-NOT: math.ctlz
// PRESERVE: ime.pack_b_f16 {{.*}} scale {{.*}} {k = 16 : i64}
// PRESERVE-NEXT: } else {
// PRESERVE-NEXT: ime.pack_b_f16 {{.*}} {k = 16 : i64}
// PRESERVE-NOT: math.ctlz
// PRESERVE: return
// ASM-LABEL: func.func @gemm_frozen_b
// ASM: llvm.inline_asm {{.*}}vle16.v v8{{.*}}vfmul.vf v8, v8, $5{{.*}}vsseg8e16.v v8
func.func @gemm_frozen_b(%a: memref<16x16xf16>,
                         %b: memref<16x64xf16, strided<[?, ?], offset: ?>>,
                         %c: memref<16x64xf16>) {
  linalg.matmul {ime.prefill_b_exponents = array<i8: 10, -1>}
      ins(%a, %b : memref<16x16xf16>, memref<16x64xf16, strided<[?, ?], offset: ?>>)
      outs(%c : memref<16x64xf16>)
  return
}

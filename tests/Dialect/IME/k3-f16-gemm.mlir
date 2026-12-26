// RUN: buddy-opt %s -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true" | FileCheck %s --check-prefix=BASE
// RUN: buddy-opt %s -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true a100-gemm-tile-m=16" | FileCheck %s --check-prefix=PAIRED
// RUN: buddy-opt %s -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true a100-gemm-tile-m=16" -lower-ime="target=k3" | FileCheck %s --check-prefix=ASM

// BASE-LABEL: func.func @paired
// BASE: scf.for
// BASE: ime.gemm_f16
// BASE-NOT: tile_m = 16
// BASE: return
// PAIRED-LABEL: func.func @paired
// PAIRED: ime.pack_b_f16
// PAIRED: scf.for
// PAIRED: ime.gemm_f16 {{.*}}tile_m = 16
// ASM-LABEL: func.func @paired
// ASM: llvm.inline_asm {{.*}}vsseg8e16.v
// ASM: scf.for
// ASM: %[[KBLOCKS:.*]] = arith.constant 2 : i64
// ASM: arith.constant 128 : i64
// ASM: %[[ASTRIDE:.*]] = arith.constant 256 : i64
// ASM: llvm.inline_asm {{.*}}add t5, t1, $5{{.*}}vl4re16.v v8, (t2){{.*}}smt.vfwmadot v16, v2, v8{{.*}}smt.vfwmadot v24, v3, v8{{.*}}%[[KBLOCKS]], {{.*}}%[[ASTRIDE]]
func.func @paired(%a: memref<32x16xf16>, %b: memref<16x64xf16>,
                  %c: memref<32x64xf16>) {
  linalg.matmul ins(%a, %b : memref<32x16xf16>, memref<16x64xf16>)
                outs(%c : memref<32x64xf16>)
  return
}

// PAIRED-LABEL: func.func @tail
// PAIRED: ime.gemm_f16 {{.*}}tile_m = 16
// PAIRED: ime.gemm_f16
// PAIRED-NOT: tile_m = 16
// ASM-LABEL: func.func @tail
// ASM: llvm.inline_asm {{.*}}smt.vfwmadot v24, v3, v8
// ASM: llvm.inline_asm {{.*}}smt.vfwmadot v16, v2, v8
// ASM-NOT: smt.vfwmadot v24, v3, v8
// ASM: return
func.func @tail(%a: memref<24x16xf16>, %b: memref<16x32xf16>,
                %c: memref<24x32xf16>) {
  linalg.matmul ins(%a, %b : memref<24x16xf16>, memref<16x32xf16>)
                outs(%c : memref<24x32xf16>)
  return
}

// M=28 lowers as one 16-row tile, one 8-row tile, and a 4-row vector tail.
// PAIRED-LABEL: func.func @row_tail
// PAIRED: ime.gemm_f16 {{.*}}tile_m = 16
// PAIRED: ime.gemm_f16
// PAIRED-NOT: tile_m = 16
// PAIRED: vector.fma
func.func @row_tail(%a: memref<28x16xf16>, %b: memref<16x32xf16>,
                    %c: memref<28x32xf16>) {
  linalg.matmul ins(%a, %b : memref<28x16xf16>, memref<16x32xf16>)
                outs(%c : memref<28x32xf16>)
  return
}

// PAIRED-LABEL: func.func @one_row_tile
// PAIRED: ime.gemm_f16
// PAIRED-NOT: tile_m = 16
// PAIRED: return
func.func @one_row_tile(%a: memref<8x16xf16>, %b: memref<16x32xf16>,
                        %c: memref<8x32xf16>) {
  linalg.matmul ins(%a, %b : memref<8x16xf16>, memref<16x32xf16>)
                outs(%c : memref<8x32xf16>)
  return
}

// K-blocked 1D subview of packedA: full K=512, block len=256.
// Span from offset = row*512 + begin*8 is 8 * (512 + 256) = 6144 elements.
// Loop iterates 256/8 = 32 K8 steps while t5 advances by 512*16 = 8192 bytes.
// ASM-LABEL: func.func @k_blocked_subview
// ASM-DAG: %[[KB:.*]] = arith.constant 32 : i64
// ASM-DAG: %[[STRIDE:.*]] = arith.constant 8192 : i64
// ASM: llvm.inline_asm {{.*}}add t5, t1, $5{{.*}}vl4re16.v v8, (t2){{.*}}smt.vfwmadot v24, v3, v8{{.*}}%[[KB]], {{.*}}%[[STRIDE]]
func.func @k_blocked_subview(
    %a: memref<6144xf16, strided<[1], offset: ?>>,
    %b: memref<8192xf16>,
    %c: memref<16x32xf16>) {
  %zero = arith.constant 0 : index
  ime.gemm_f16 %c, %a, %b, %zero, %zero {a_k_stride = 512 : i64, k = 256 : i64, n = 32 : i64, tile_m = 16 : i64} : memref<16x32xf16>, memref<6144xf16, strided<[1], offset: ?>>, memref<8192xf16>
  return
}

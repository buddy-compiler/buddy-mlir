// RUN: not buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=16x32 prepacked-gemm-count=1' 2>&1 | FileCheck %s
// RUN: sed 's/ {buddy.ime_n32k8}//' %s | buddy-opt -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=16x32 fold-gemm-zero-init=true pair-gemm-rows=true' | FileCheck %s --check-prefix=PLAIN

// CHECK: packed IME weight requires complete 8-row tiles
// PLAIN: memref.copy
// PLAIN: ime.pack_b_f16
// PLAIN: ime.gemm_f16 {{.*}}n = 32 : i64}
// PLAIN: scf.for
// PLAIN: vector.store
memref.global "private" constant @zeros : memref<17x32xf16> = dense<0.0>
func.func @partial(%a: memref<17x16xf16>, %b: memref<16x32xf16> {buddy.ime_n32k8}) -> memref<17x32xf16> {
  %z = memref.get_global @zeros : memref<17x32xf16>
  %c = memref.alloc() : memref<17x32xf16>
  memref.copy %z, %c : memref<17x32xf16> to memref<17x32xf16>
  linalg.matmul ins(%a, %b : memref<17x16xf16>, memref<16x32xf16>) outs(%c : memref<17x32xf16>)
  return %c : memref<17x32xf16>
}

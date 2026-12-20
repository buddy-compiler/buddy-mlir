// RUN: not buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=16x32 prepacked-gemm-count=1' 2>&1 | FileCheck %s
// CHECK: packed IME weight requires contiguous storage
func.func @strided(%a: memref<8x16xf16>,
                   %b: memref<16x32xf16, strided<[64, 2]>> {buddy.ime_n32k8},
                   %c: memref<8x32xf16>) {
  linalg.matmul ins(%a, %b : memref<8x16xf16>, memref<16x32xf16, strided<[64, 2]>>)
    outs(%c : memref<8x32xf16>)
  return
}

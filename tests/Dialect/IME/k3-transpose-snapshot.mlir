// RUN: buddy-opt %s '-lower-linalg-to-ime=target=k3 a100-fp16=true a100-gemm=true matmul-shapes=64x32' | FileCheck %s

// A buffer transpose snapshots the source before the fill.
// CHECK-LABEL: func.func @clobber(
// CHECK: linalg.transpose
// CHECK: linalg.fill
// CHECK-NOT: cf.assert
func.func @clobber(%a:memref<1x64xf16>, %src:memref<32x64xf16>, %c:memref<1x32xf16>){
 %b = memref.alloc() : memref<64x32xf16>
 linalg.transpose ins(%src : memref<32x64xf16>) outs(%b : memref<64x32xf16>) permutation = [1,0]
 %z = arith.constant 0.0 : f16
 linalg.fill ins(%z : f16) outs(%src : memref<32x64xf16>)
 linalg.matmul ins(%a,%b : memref<1x64xf16>,memref<64x32xf16>) outs(%c : memref<1x32xf16>)
 memref.dealloc %b : memref<64x32xf16>
 return
}

// CHECK-LABEL: func.func @strided(
// CHECK: linalg.transpose
// CHECK-NOT: cf.assert
func.func @strided(%a:memref<1x64xf16>, %src:memref<32x64xf16, strided<[128,2]>>, %c:memref<1x32xf16>){
 %b = memref.alloc() : memref<64x32xf16>
 linalg.transpose ins(%src : memref<32x64xf16, strided<[128,2]>>) outs(%b : memref<64x32xf16>) permutation = [1,0]
 linalg.matmul ins(%a,%b : memref<1x64xf16>,memref<64x32xf16>) outs(%c : memref<1x32xf16>)
 memref.dealloc %b : memref<64x32xf16>
 return
}

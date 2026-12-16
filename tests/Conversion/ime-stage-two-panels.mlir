// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=1024x512 prepacked-gemm-count=2 stage-gemm-weights=true' | FileCheck %s

// The long projection stages two contiguous 32-column panels per worker.
// Both the local slot and the original weights feed the same panel views.
// CHECK-LABEL: func.func @long
// CHECK: @buddy_spacemit_tcm_worker_panel
// CHECK: scf.if {{.*}} -> (memref<65536xf16
// CHECK: } else {
// CHECK: scf.yield
// CHECK: scf.for
// CHECK-NEXT: scf.for
// CHECK: memref.subview {{.*}}[32768] [1]
// CHECK: ime.gemm_f16
func.func @long(%a: memref<512x1024xf16>, %b: memref<1024x512xf16>, %c: memref<512x512xf16>) {
  linalg.matmul ins(%a, %b : memref<512x1024xf16>, memref<1024x512xf16>) outs(%c : memref<512x512xf16>)
  return
}

// CHECK-LABEL: func.func @short
// CHECK: scf.if {{.*}} -> (memref<32768xf16
// CHECK-NOT: memref.subview
// CHECK: ime.gemm_f16
func.func @short(%a: memref<128x1024xf16>, %b: memref<1024x512xf16>, %c: memref<128x512xf16>) {
  linalg.matmul ins(%a, %b : memref<128x1024xf16>, memref<1024x512xf16>) outs(%c : memref<128x512xf16>)
  return
}

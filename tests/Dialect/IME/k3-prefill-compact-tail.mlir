// RUN: buddy-opt %s -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true gemm-k-block=256 gemm-double-buffer=true" | FileCheck %s
// RUN: buddy-opt %s -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true gemm-k-block=256" | FileCheck %s --check-prefix=SINGLE

// With one full panel and one K8 tail, the second view needs only 512 bytes.
// Its base must still follow the whole 16 KiB first panel.
func.func @short_tail(%a: memref<80x264xf16>, %b: memref<264x64xf16>,
                      %c: memref<80x64xf16>) {
  linalg.matmul ins(%a, %b : memref<80x264xf16>, memref<264x64xf16>)
                outs(%c : memref<80x64xf16>)
  return
}
// CHECK-LABEL: func.func @short_tail
// CHECK-DAG: %[[BYTES:.*]] = arith.constant 16896 : i64
// CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : i64
// CHECK-DAG: %[[OFFSET:.*]] = arith.constant 16384 : index
// CHECK: %[[BUF:.*]] = func.call @buddy_spacemit_acquire_panels(%[[BYTES]], %[[ONE]])
// CHECK: memref.view %[[BUF]]{{.*}} to memref<8192xf16>
// CHECK: memref.view %[[BUF]][%[[OFFSET]]][] : memref<?xi8> to memref<256xf16>
// CHECK: ime.gemm_f16 {{.*}}k = 256
// CHECK: ime.pack_b_f16 {{.*}}k = 8
// CHECK: ime.gemm_f16 {{.*}}k = 8
// CHECK: func.call @buddy_spacemit_release_panels(%[[BUF]])
// SINGLE-LABEL: func.func @short_tail
// SINGLE-DAG: %[[SIZE:.*]] = arith.constant 16384 : i64
// SINGLE-DAG: %[[ONE:.*]] = arith.constant 1 : i64
// SINGLE: func.call @buddy_spacemit_acquire_panels(%[[SIZE]], %[[ONE]])
// SINGLE: memref.view
// SINGLE-NOT: memref.view
// SINGLE: func.call @buddy_spacemit_release_panels

// With two complete panels the loop rotates equally sized views.
func.func @two_full(%a: memref<80x512xf16>, %b: memref<512x64xf16>,
                    %c: memref<80x64xf16>) {
  linalg.matmul ins(%a, %b : memref<80x512xf16>, memref<512x64xf16>)
                outs(%c : memref<80x64xf16>)
  return
}
// CHECK-LABEL: func.func @two_full
// CHECK-DAG: %[[FULL:.*]] = arith.constant 16384 : i64
// CHECK-DAG: %[[TWO:.*]] = arith.constant 2 : i64
// CHECK: func.call @buddy_spacemit_acquire_panels(%[[FULL]], %[[TWO]])
// CHECK-COUNT-2: memref.view {{.*}} to memref<8192xf16>
// CHECK: scf.for {{.*}}iter_args
// CHECK: scf.yield

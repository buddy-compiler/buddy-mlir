// RUN: buddy-opt %s -matmul-vectorization-decode="vector-size=64 match-blis-tail=true" | FileCheck %s
// RUN: buddy-opt %s -matmul-vectorization-decode="vector-size=64" | FileCheck %s --check-prefix=FUSED

// CHECK-LABEL: func.func @project
// CHECK: scf.for
// CHECK: arith.minui
// CHECK: scf.for
// CHECK: %[[P:.*]] = arith.mulf {{.*}} : vector<64xf16>
// CHECK-NEXT: arith.addf {{.*}}, %[[P]] : vector<64xf16>
// CHECK: arith.addf {{.*}} : vector<64xf16>
// CHECK-NOT: vector.fma
// CHECK: vector.store
// FUSED-LABEL: func.func @project
// FUSED: vector.fma {{.*}} : vector<64xf16>
func.func @project(%a: memref<1x192xf16>, %b: memref<192x64xf16>,
                   %c: memref<1x64xf16>) {
  linalg.matmul ins(%a, %b : memref<1x192xf16>, memref<192x64xf16>)
                outs(%c : memref<1x64xf16>)
  return
}

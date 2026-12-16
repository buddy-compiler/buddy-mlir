// RUN: buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true matmul-shapes=4096x1024,1024x1024 prepacked-gemm-count=3 paired-gemm-shape=4096x1024' | FileCheck %s
// RUN: not buddy-opt %s -lower-linalg-to-ime='target=k3 a100-fp16=true a100-gemm=true paired-gemm-shape=4096x1024' 2>&1 | FileCheck %s --check-prefix=BAD

// BAD: paired-gemm-shape requires prepacked GEMM panels
func.func @down(%a: memref<128x4096xf16>, %b: memref<4096x1024xf16>,
                %out: memref<128x1024xf16>) {
  linalg.matmul ins(%a, %b : memref<128x4096xf16>, memref<4096x1024xf16>)
                outs(%out : memref<128x1024xf16>)
  return
}

func.func @square(%a: memref<128x1024xf16>, %b: memref<1024x1024xf16>,
                  %out: memref<128x1024xf16>) {
  linalg.matmul ins(%a, %b : memref<128x1024xf16>, memref<1024x1024xf16>)
                outs(%out : memref<128x1024xf16>)
  return
}

func.func @single_tile(%a: memref<16x4096xf16>, %b: memref<4096x1024xf16>,
                       %out: memref<16x1024xf16>) {
  linalg.matmul ins(%a, %b : memref<16x4096xf16>, memref<4096x1024xf16>)
                outs(%out : memref<16x1024xf16>)
  return
}

// CHECK-LABEL: func.func @down
// CHECK: scf.parallel (%[[ID:.*]]) = (%c0) to (%c8) step (%c1)
// CHECK: %[[PAIR:.*]] = arith.divui %[[ID]], %c2
// CHECK: %[[LANE:.*]] = arith.remui %[[ID]], %c2
// CHECK-DAG: %[[FIRST:.*]] = arith.muli %[[PAIR]], %c256
// CHECK-DAG: %[[LIMIT:.*]] = arith.addi %[[FIRST]], %c256
// CHECK-DAG: %[[ROW:.*]] = arith.muli %[[LANE]], %c16
// CHECK: scf.for %[[N:.*]] = %[[FIRST]] to %[[LIMIT]] step %c32
// CHECK: scf.for %[[M:.*]] = %[[ROW]] to %c128 step %c32
// CHECK: ime.gemm_f16 {{.*}}, %[[M]], %[[N]]
// CHECK-SAME: tile_m = 16
// CHECK-LABEL: func.func @square
// CHECK: scf.parallel {{.*}} to (%c1024) step (%c32)
// CHECK: scf.for {{.*}} = %c0 to %c128 step %c16
// CHECK: ime.gemm_f16
// CHECK-LABEL: func.func @single_tile
// CHECK: scf.parallel {{.*}} to (%c1024) step (%c32)
// CHECK: scf.for {{.*}} = %c0 to %c16 step %c16
// CHECK: ime.gemm_f16

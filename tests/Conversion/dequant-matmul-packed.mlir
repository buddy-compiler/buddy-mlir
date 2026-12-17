// RUN: sed 's/5x/16x/g' %s | buddy-opt -dequant-matmul-vectorization-packed=a100-ime=true | sed 's/panel = 64/panel = 48/g' | not buddy-opt -lower-ime=target=k3 2>&1 | FileCheck %s --check-prefix=BAD-PANEL
// BAD-PANEL: panels divisible by 32
// RUN: sed 's/5x/16x/g' %s | buddy-opt -dequant-matmul-vectorization-packed=a100-ime=true | FileCheck %s --check-prefix=PAIR
// RUN: sed 's/5x/16x/g' %s | buddy-opt -dequant-matmul-vectorization-packed=a100-ime=true -lower-ime=target=k3 | FileCheck %s --check-prefix=ASM
// PAIR-LABEL: func.func @decode
// PAIR: %[[STEP:.*]] = arith.constant 16 : index
// PAIR: scf.for {{.*}} step %[[STEP]]
// PAIR: ime.gemm_f16
// PAIR-SAME: paired_rows
// ASM: arith.divui
// ASM: arith.remui
// ASM: vle16.v v4
// ASM-SAME: vle8.v v16
// ASM-SAME: vfwcvt.f.x.v v8, v16
// ASM-SAME: vfmul.vv v8, v8, v4
// ASM-SAME: vsseg8e16.v v8
// ASM: vle16.v v6, (t5)
// ASM-SAME: 0x9e81482b
// ASM-SAME: 0x9e834c2b
// ASM-SAME: 0x9ee34f2b
// ASM-SAME: vfncvt.f.f.w v6, v30
// RUN: sed 's/5x/8x/g' %s | buddy-opt -dequant-matmul-vectorization-packed=a100-ime=true | FileCheck %s --check-prefix=A100
// RUN: not buddy-opt %s -dequant-matmul-vectorization-packed=a100-ime=true 2>&1 | FileCheck %s --check-prefix=INVALID-M
// RUN: sed 's/64 : i64/63 : i64/g' %s | not buddy-opt -dequant-matmul-vectorization-packed 2>&1 | FileCheck %s --check-prefix=INVALID
// INVALID: unsupported packed W8A16 GEMM
// RUN: buddy-opt %s -dequant-matmul-vectorization-packed | FileCheck %s
// CHECK-LABEL: func.func @decode
// CHECK: memref.extract_strided_metadata
// CHECK: memref.reinterpret_cast
// CHECK: scf.parallel
// CHECK: vector.load
// CHECK: arith.sitofp
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK-NOT: linalg.matmul
// CHECK: return
#id = affine_map<(k, n) -> (k, n)>
#scale = affine_map<(k, n) -> (0, n)>
func.func @decode(%a: memref<5x128xf16>, %w: memref<128x512xi8>,
                  %s: memref<1x512xf16>, %out: memref<5x512xf16>) {
  %cast = memref.alloc() : memref<128x512xf16>
  %scaled = memref.alloc() : memref<128x512xf16>
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%w : memref<128x512xi8>) outs(%cast : memref<128x512xf16>) {
    ^bb0(%x: i8, %dst: f16):
      %f = arith.sitofp %x : i8 to f16
      linalg.yield %f : f16
  }
  linalg.generic {indexing_maps = [#id, #scale, #id], iterator_types = ["parallel", "parallel"]}
      ins(%cast, %s : memref<128x512xf16>, memref<1x512xf16>) outs(%scaled : memref<128x512xf16>) {
    ^bb0(%x: f16, %scale: f16, %dst: f16):
      %f = arith.mulf %x, %scale : f16
      linalg.yield %f : f16
  }
  linalg.matmul {buddy.packed_panel = 64 : i64} ins(%a, %scaled : memref<5x128xf16>, memref<128x512xf16>) outs(%out : memref<5x512xf16>)
  memref.dealloc %scaled : memref<128x512xf16>
  memref.dealloc %cast : memref<128x512xf16>
  return
}

// CHECK-LABEL: func.func @unpacked
// CHECK: linalg.matmul
func.func @unpacked(%a: memref<5x128xf16>, %w: memref<128x512xi8>,
                  %s: memref<1x512xf16>, %out: memref<5x512xf16>) {
  %cast = memref.alloc() : memref<128x512xf16>
  %scaled = memref.alloc() : memref<128x512xf16>
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%w : memref<128x512xi8>) outs(%cast : memref<128x512xf16>) {
    ^bb0(%x: i8, %dst: f16):
      %f = arith.sitofp %x : i8 to f16
      linalg.yield %f : f16
  }
  linalg.generic {indexing_maps = [#id, #scale, #id], iterator_types = ["parallel", "parallel"]}
      ins(%cast, %s : memref<128x512xf16>, memref<1x512xf16>) outs(%scaled : memref<128x512xf16>) {
    ^bb0(%x: f16, %scale: f16, %dst: f16):
      %f = arith.mulf %x, %scale : f16
      linalg.yield %f : f16
  }
  linalg.matmul ins(%a, %scaled : memref<5x128xf16>, memref<128x512xf16>) outs(%out : memref<5x512xf16>)
  memref.dealloc %scaled : memref<128x512xf16>
  memref.dealloc %cast : memref<128x512xf16>
  return
}

// INVALID-M: unsupported packed W8A16 GEMM
// A100-LABEL: func.func @decode
// A100-NOT: memref.alloc() : memref<128x512xf16>
// A100: memref.extract_strided_metadata
// A100: memref.reinterpret_cast
// A100: scf.parallel
// A100: scf.parallel
// A100-NOT: memref.alloc() : memref<128x32xf16>
// A100: memref.alloc() : memref<4096xf16>
// A100-NOT: memref.alloc() : memref<128x32xf16>
// A100: ime.dequant_pack_b
// A100-SAME: k = 128 : i64, panel = 64 : i64
// A100-NOT: ime.pack_b_f16
// A100: ime.gemm_f16
// A100-NOT: paired_rows
// A100: memref.dealloc
// A100-NOT: linalg.matmul
// A100: return
// A100-LABEL: func.func @unpacked
// A100: linalg.matmul

// CHECK-LABEL: func.func @fused
// CHECK: arith.sitofp
// CHECK-NOT: linalg.matmul
// CHECK: return
// A100-LABEL: func.func @fused
// A100: ime.dequant_pack_b
// A100: ime.gemm_f16
// A100-NOT: paired_rows
// A100-NOT: linalg.matmul
// A100: return
func.func @fused(%a: memref<8x128xf16>, %w: memref<128x512xi8>,
                       %s: memref<1x512xf16>, %out: memref<8x512xf16>) {
  %scaled = memref.alloc() : memref<128x512xf16>
  linalg.generic {indexing_maps = [#id, #scale, #id], iterator_types = ["parallel", "parallel"]}
      ins(%w, %s : memref<128x512xi8>, memref<1x512xf16>) outs(%scaled : memref<128x512xf16>) {
    ^bb0(%x: i8, %scale: f16, %dst: f16):
      %cast = arith.sitofp %x : i8 to f16
      %value = arith.mulf %cast, %scale : f16
      linalg.yield %value : f16
  }
  linalg.matmul {buddy.packed_panel = 64 : i64} ins(%a, %scaled : memref<8x128xf16>, memref<128x512xf16>) outs(%out : memref<8x512xf16>)
  memref.dealloc %scaled : memref<128x512xf16>
  return
}

// CHECK-LABEL: func.func @prefill_head
// CHECK: arith.sitofp
// CHECK-NOT: linalg.matmul
// CHECK: return
// A100-LABEL: func.func @prefill_head
// A100: arith.sitofp
// A100: arith.mulf
// A100: vector.fma
// A100-NOT: linalg.matmul
// A100: return
func.func @prefill_head(%a: memref<1x128xf16>, %w: memref<128x512xi8>,
                       %s: memref<1x512xf16>, %out: memref<1x512xf16>) {
  %scaled = memref.alloc() : memref<128x512xf16>
  linalg.generic {indexing_maps = [#id, #scale, #id], iterator_types = ["parallel", "parallel"]}
      ins(%w, %s : memref<128x512xi8>, memref<1x512xf16>) outs(%scaled : memref<128x512xf16>) {
    ^bb0(%x: i8, %scale: f16, %dst: f16):
      %cast = arith.sitofp %x : i8 to f16
      %value = arith.mulf %cast, %scale : f16
      linalg.yield %value : f16
  }
  linalg.matmul {buddy.packed_panel = 64 : i64} ins(%a, %scaled : memref<1x128xf16>, memref<128x512xf16>) outs(%out : memref<1x512xf16>)
  memref.dealloc %scaled : memref<128x512xf16>
  return
}

// RUN: buddy-opt %s --lower-linalg-to-ame='target=gem5' | \
// RUN:   FileCheck %s --check-prefixes=CHECK,TILE4
// RUN: buddy-opt %s --lower-linalg-to-ame | \
// RUN:   FileCheck %s --check-prefixes=CHECK,TILE8
// RUN: buddy-opt %s --lower-linalg-to-ame='target=gem5' --lower-ame \
// RUN:   --convert-linalg-to-loops --lower-affine --convert-scf-to-cf \
// RUN:   --expand-strided-metadata --lower-affine --convert-cf-to-llvm \
// RUN:   --convert-arith-to-llvm --convert-func-to-llvm \
// RUN:   --finalize-memref-to-llvm --reconcile-unrealized-casts | \
// RUN:   buddy-translate --buddy-to-llvmir -o %t.ll
// RUN: buddy-llc %t.ll -mtriple=riscv64 \
// RUN:   -mattr=+m,+f,+d,+zfh,+xame,+xame-gem5 -target-abi=lp64 \
// RUN:   -verify-machineinstrs -filetype=obj -o %t.o
// RUN: buddy-llc %t.ll -mtriple=riscv64 \
// RUN:   -mattr=+m,+f,+d,+zfh,+xame,+xame-gem5 -target-abi=lp64 \
// RUN:   -verify-machineinstrs -o - | \
// RUN:   FileCheck %s --check-prefix=ASM
// RUN: buddy-opt %s --lower-linalg-to-ame --lower-ame \
// RUN:   --convert-linalg-to-loops --lower-affine --convert-scf-to-cf \
// RUN:   --expand-strided-metadata --lower-affine --convert-cf-to-llvm \
// RUN:   --convert-arith-to-llvm --convert-func-to-llvm \
// RUN:   --finalize-memref-to-llvm --reconcile-unrealized-casts | \
// RUN:   buddy-translate --buddy-to-llvmir -o %t.generic.ll
// RUN: buddy-llc %t.generic.ll -mtriple=riscv64 -mattr=+m,+f,+d,+zfh,+xame \
// RUN:   -target-abi=lp64 -verify-machineinstrs -filetype=obj -o %t.generic.o

#lhs = affine_map<(m, n, k) -> (m, k)>
#rhs = affine_map<(m, n, k) -> (k, n)>
#out = affine_map<(m, n, k) -> (m, n)>

// Standard FP32 matmul must preserve separate multiplication and addition,
// including the original K iteration order. The dynamic memrefs exercise
// offset and stride handling without requiring contiguous user buffers.
func.func @named_f32(
    %a: memref<?x?xf32, strided<[?, ?], offset: ?>>,
    %b: memref<?x?xf32, strided<[?, ?], offset: ?>>,
    %c: memref<?x?xf32, strided<[?, ?], offset: ?>>) {
  linalg.matmul ins(%a, %b : memref<?x?xf32, strided<[?, ?], offset: ?>>,
                             memref<?x?xf32, strided<[?, ?], offset: ?>>)
                outs(%c : memref<?x?xf32, strided<[?, ?], offset: ?>>)
  return
}
// CHECK-LABEL: func.func @named_f32(
// CHECK-NOT: linalg.
// CHECK: ame.acquire
// TILE4: !llvm.target<"riscv.ztt.matrix", f32, 4, 4>
// TILE8: !llvm.target<"riscv.ztt.matrix", f32, 8, 8>
// CHECK-NOT: ame.mmulacc.2d
// CHECK: ame.mmul.ew
// CHECK-NOT: ame.mmulacc.2d
// CHECK: ame.madd.ew
// CHECK-NOT: ame.mmulacc.2d
// CHECK: ame.release
// CHECK: } else {
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK-NOT: linalg.
// CHECK: return
// ASM-LABEL: named_f32:
// ASM: ame.acquire
// ASM-NOT: mmulacc.2d
// ASM: mmul.ew
// ASM-NOT: mmulacc.2d
// ASM: madd.ew
// ASM-NOT: mmulacc.2d
// ASM: ame.release

// A generic with these maps and a commuted multiply/add is also matmul.
func.func @generic_f32(
    %a: memref<?x?xf32, strided<[?, ?], offset: ?>>,
    %b: memref<?x?xf32, strided<[?, ?], offset: ?>>,
    %c: memref<?x?xf32, strided<[?, ?], offset: ?>>) {
  linalg.generic {indexing_maps = [#lhs, #rhs, #out],
                  iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%a, %b : memref<?x?xf32, strided<[?, ?], offset: ?>>,
                   memref<?x?xf32, strided<[?, ?], offset: ?>>)
      outs(%c : memref<?x?xf32, strided<[?, ?], offset: ?>>) {
  ^bb0(%x: f32, %y: f32, %initial: f32):
    %product = arith.mulf %y, %x : f32
    %sum = arith.addf %initial, %product : f32
    linalg.yield %sum : f32
  }
  return
}
// CHECK-LABEL: func.func @generic_f32(
// CHECK-NOT: linalg.
// CHECK: ame.acquire
// CHECK-NOT: ame.mmulacc.2d
// CHECK: ame.mmul.ew
// CHECK-NOT: ame.mmulacc.2d
// CHECK: ame.madd.ew
// CHECK-NOT: ame.mmulacc.2d
// CHECK: ame.release
// CHECK: } else {
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK-NOT: linalg.
// CHECK: return
// ASM-LABEL: generic_f32:
// ASM: ame.acquire
// ASM-NOT: mmulacc.2d
// ASM: mmul.ew
// ASM-NOT: mmulacc.2d
// ASM: madd.ew
// ASM-NOT: mmulacc.2d
// ASM: ame.release

// Narrow inputs are explicitly promoted to FP32 before multiplication.
func.func @named_bf16(
    %a: memref<5x17xbf16>,
    %b: memref<17x6xbf16>,
    %c: memref<5x6xf32>) {
  linalg.matmul ins(%a, %b : memref<5x17xbf16>, memref<17x6xbf16>)
                outs(%c : memref<5x6xf32>)
  return
}
// CHECK-LABEL: func.func @named_bf16(
// CHECK-NOT: linalg.
// CHECK: ame.acquire
// CHECK-NOT: ame.mmulacc.2d
// CHECK: ame.mmul.ew
// CHECK-NOT: ame.mmulacc.2d
// CHECK: ame.madd.ew
// CHECK-NOT: ame.mmulacc.2d
// CHECK: ame.release
// CHECK: } else {
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK-NOT: linalg.
// CHECK: return
// ASM-LABEL: named_bf16:
// ASM: ame.acquire
// ASM-NOT: mmulacc.2d
// ASM: mmul.ew
// ASM-NOT: mmulacc.2d
// ASM: madd.ew
// ASM-NOT: mmulacc.2d
// ASM: ame.release

func.func @generic_bf16(
    %a: memref<5x17xbf16>,
    %b: memref<17x6xbf16>,
    %c: memref<5x6xf32>) {
  linalg.generic {indexing_maps = [#lhs, #rhs, #out],
                  iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%a, %b : memref<5x17xbf16>, memref<17x6xbf16>)
      outs(%c : memref<5x6xf32>) {
  ^bb0(%x: bf16, %y: bf16, %initial: f32):
    %xf = arith.extf %x : bf16 to f32
    %yf = arith.extf %y : bf16 to f32
    %product = arith.mulf %yf, %xf : f32
    %sum = arith.addf %initial, %product : f32
    linalg.yield %sum : f32
  }
  return
}
// CHECK-LABEL: func.func @generic_bf16(
// CHECK-NOT: linalg.
// CHECK: ame.acquire
// CHECK-NOT: ame.mmulacc.2d
// CHECK: ame.mmul.ew
// CHECK-NOT: ame.mmulacc.2d
// CHECK: ame.madd.ew
// CHECK-NOT: ame.mmulacc.2d
// CHECK: ame.release
// CHECK: } else {
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK-NOT: linalg.
// CHECK: return
// ASM-LABEL: generic_bf16:
// ASM: ame.acquire
// ASM-NOT: mmulacc.2d
// ASM: mmul.ew
// ASM-NOT: mmulacc.2d
// ASM: madd.ew
// ASM-NOT: mmulacc.2d
// ASM: ame.release

func.func @named_f16(
    %a: memref<5x17xf16>,
    %b: memref<17x6xf16>,
    %c: memref<5x6xf32>) {
  linalg.matmul ins(%a, %b : memref<5x17xf16>, memref<17x6xf16>)
                outs(%c : memref<5x6xf32>)
  return
}
// CHECK-LABEL: func.func @named_f16(
// CHECK-NOT: linalg.
// CHECK: ame.acquire
// TILE4: memref<8x4xf16>
// TILE8: memref<16x8xf16>
// CHECK: ame.asettyp
// CHECK: ame.mmulacc.2d
// TILE4: !llvm.target<"riscv.ztt.matrix", f16, 4, 4>
// TILE8: !llvm.target<"riscv.ztt.matrix", f16, 8, 8>
// CHECK: ame.mmul.ew
// CHECK: ame.madd.ew
// CHECK: ame.release
// CHECK: } else {
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK-NOT: linalg.
// CHECK: return
// ASM-LABEL: named_f16:
// ASM: ame.acquire
// ASM: mmulacc.2d
// ASM: mmul.ew
// ASM: madd.ew
// ASM: ame.release

func.func @generic_f16(
    %a: memref<5x17xf16>,
    %b: memref<17x6xf16>,
    %c: memref<5x6xf32>) {
  linalg.generic {indexing_maps = [#lhs, #rhs, #out],
                  iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%a, %b : memref<5x17xf16>, memref<17x6xf16>)
      outs(%c : memref<5x6xf32>) {
  ^bb0(%x: f16, %y: f16, %initial: f32):
    %xf = arith.extf %x : f16 to f32
    %yf = arith.extf %y : f16 to f32
    %product = arith.mulf %yf, %xf : f32
    %sum = arith.addf %initial, %product : f32
    linalg.yield %sum : f32
  }
  return
}
// CHECK-LABEL: func.func @generic_f16(
// CHECK-NOT: linalg.
// CHECK: ame.acquire
// TILE4: memref<8x4xf16>
// TILE8: memref<16x8xf16>
// CHECK: ame.asettyp
// CHECK: ame.mmulacc.2d
// TILE4: !llvm.target<"riscv.ztt.matrix", f16, 4, 4>
// TILE8: !llvm.target<"riscv.ztt.matrix", f16, 8, 8>
// CHECK: ame.mmul.ew
// CHECK: ame.madd.ew
// CHECK: ame.release
// CHECK: } else {
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK-NOT: linalg.
// CHECK: return
// ASM-LABEL: generic_f16:
// ASM: ame.acquire
// ASM: mmulacc.2d
// ASM: mmul.ew
// ASM: madd.ew
// ASM: ame.release

// Contract permission permits a fused 2-D matrix multiply-accumulate. The
// 17-element K dimension also requires a tail on both supported tile sizes.
func.func @contract_f32(
    %a: memref<5x17xf32>,
    %b: memref<17x6xf32>,
    %c: memref<5x6xf32>) {
  linalg.generic {indexing_maps = [#lhs, #rhs, #out],
                  iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%a, %b : memref<5x17xf32>, memref<17x6xf32>)
      outs(%c : memref<5x6xf32>) {
  ^bb0(%x: f32, %y: f32, %initial: f32):
    %product = arith.mulf %y, %x fastmath<contract> : f32
    %sum = arith.addf %initial, %product fastmath<contract> : f32
    linalg.yield %sum : f32
  }
  return
}
// CHECK-LABEL: func.func @contract_f32(
// CHECK-NOT: linalg.
// CHECK: ame.acquire
// CHECK: ame.asettyp
// CHECK: ame.mmulacc.2d
// CHECK: ame.release
// CHECK: } else {
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK-NOT: linalg.
// CHECK: return
// ASM-LABEL: contract_f32:
// ASM: ame.acquire
// ASM: mmulacc.2d
// ASM: ame.release

// Explicit contraction permits BF16 input squares to be accumulated directly
// into one FP32 accumulator. Both packed K squares must contribute to the
// result, and a nonempty tail must preserve the original reduction length.
func.func @contract_bf16(%a: memref<5x17xbf16>, %b: memref<17x6xbf16>,
                        %c: memref<5x6xf32>) {
  linalg.generic {indexing_maps = [#lhs, #rhs, #out],
                  iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%a, %b : memref<5x17xbf16>, memref<17x6xbf16>)
      outs(%c : memref<5x6xf32>) {
  ^bb0(%x: bf16, %y: bf16, %initial: f32):
    %xf = arith.extf %x : bf16 to f32
    %yf = arith.extf %y : bf16 to f32
    %product = arith.mulf %xf, %yf fastmath<contract> : f32
    %sum = arith.addf %initial, %product fastmath<contract> : f32
    linalg.yield %sum : f32
  }
  return
}
// CHECK-LABEL: func.func @contract_bf16(
// CHECK-NOT: linalg.
// CHECK: ame.acquire
// TILE4: memref<8x4xbf16>
// TILE8: memref<16x8xbf16>
// CHECK: ame.asettyp
// CHECK: ame.mmulacc.2d
// TILE4: !llvm.target<"riscv.ztt.matrix", bf16, 4, 4>
// TILE8: !llvm.target<"riscv.ztt.matrix", bf16, 8, 8>
// CHECK: ame.mmul.ew
// CHECK: ame.madd.ew
// CHECK: ame.release
// CHECK: } else {
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK-NOT: linalg.
// CHECK: return
// ASM-LABEL: contract_bf16:
// ASM: ame.acquire
// ASM: mmulacc.2d
// ASM: mmul.ew
// ASM: madd.ew
// ASM: ame.release

// Same-type FP16 and BF16 use packed narrow destination tiles. Keep both
// multiply and accumulator updates in the destination's original precision.
func.func @native_bf16(%a: memref<5x17xbf16>, %b: memref<17x6xbf16>,
                      %c: memref<5x6xbf16>) {
  linalg.matmul ins(%a, %b : memref<5x17xbf16>, memref<17x6xbf16>)
                outs(%c : memref<5x6xbf16>)
  return
}
// CHECK-LABEL: func.func @native_bf16(
// CHECK-NOT: linalg.
// CHECK: ame.acquire
// TILE4: !llvm.target<"riscv.ztt.matrix", bf16, 4, 4>
// TILE8: !llvm.target<"riscv.ztt.matrix", bf16, 8, 8>
// CHECK-NOT: ame.mmulacc.2d
// CHECK: ame.mmul.ew
// CHECK-NOT: ame.mmulacc.2d
// CHECK: ame.madd.ew
// CHECK-NOT: ame.mmulacc.2d
// CHECK: ame.release
// CHECK: } else {
// CHECK: arith.mulf {{.*}} : bf16
// CHECK: arith.addf {{.*}} : bf16
// CHECK-NOT: linalg.
// CHECK: return
// ASM-LABEL: native_bf16:
// ASM: ame.acquire
// ASM: mmul.ew
// ASM: madd.ew
// ASM: ame.release

func.func @native_f16(%a: memref<5x17xf16>, %b: memref<17x6xf16>,
                      %c: memref<5x6xf16>) {
  linalg.generic {indexing_maps = [#lhs, #rhs, #out],
                  iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%a, %b : memref<5x17xf16>, memref<17x6xf16>)
      outs(%c : memref<5x6xf16>) {
  ^bb0(%x: f16, %y: f16, %initial: f16):
    %product = arith.mulf %x, %y : f16
    %sum = arith.addf %initial, %product : f16
    linalg.yield %sum : f16
  }
  return
}
// CHECK-LABEL: func.func @native_f16(
// CHECK-NOT: linalg.
// CHECK: ame.acquire
// TILE4: !llvm.target<"riscv.ztt.matrix", f16, 4, 4>
// TILE8: !llvm.target<"riscv.ztt.matrix", f16, 8, 8>
// CHECK-NOT: ame.mmulacc.2d
// CHECK: ame.mmul.ew
// CHECK-NOT: ame.mmulacc.2d
// CHECK: ame.madd.ew
// CHECK-NOT: ame.mmulacc.2d
// CHECK: ame.release
// CHECK: } else {
// CHECK: arith.mulf {{.*}} : f16
// CHECK: arith.addf {{.*}} : f16
// CHECK-NOT: linalg.
// CHECK: return
// ASM-LABEL: native_f16:
// ASM: ame.acquire
// ASM: mmul.ew
// ASM: madd.ew
// ASM: ame.release

// A product rounded to FP32 is exactly 1.0 for these operands. Adding -1.0
// yields +0, whereas contracting gives -2^-46. The first output element
// exposes accidental contraction even when a complete 4x4 tile is available.
func.func @check_strict() -> i1 {
  %as = memref.alloca() : memref<16x16xf32>
  %bs = memref.alloca() : memref<16x16xf32>
  %cs = memref.alloca() : memref<16x16xf32>
  %a = memref.subview %as[2, 3] [5, 7] [2, 1] :
      memref<16x16xf32> to memref<5x7xf32, strided<[32, 1], offset: 35>>
  %b = memref.subview %bs[1, 2] [7, 6] [1, 2] :
      memref<16x16xf32> to memref<7x6xf32, strided<[16, 2], offset: 18>>
  %c = memref.subview %cs[3, 1] [5, 6] [1, 2] :
      memref<16x16xf32> to memref<5x6xf32, strided<[16, 2], offset: 49>>
  %ad = memref.cast %a : memref<5x7xf32, strided<[32, 1], offset: 35>>
      to memref<?x?xf32, strided<[?, ?], offset: ?>>
  %bd = memref.cast %b : memref<7x6xf32, strided<[16, 2], offset: 18>>
      to memref<?x?xf32, strided<[?, ?], offset: ?>>
  %cd = memref.cast %c : memref<5x6xf32, strided<[16, 2], offset: 49>>
      to memref<?x?xf32, strided<[?, ?], offset: ?>>
  %i0 = arith.constant 0 : index
  %i1 = arith.constant 1 : index
  %i5 = arith.constant 5 : index
  %i6 = arith.constant 6 : index
  %i7 = arith.constant 7 : index
  %i16 = arith.constant 16 : index
  %false = arith.constant false
  %zero = arith.constant 0.0 : f32
  %negative_zero = arith.constant -0.0 : f32
  %sentinel = arith.constant 99.0 : f32
  %initial = arith.constant -1.0 : f32
  %x = arith.constant 0x3F800001 : f32
  %y = arith.constant 0x3F7FFFFE : f32
  scf.for %i = %i0 to %i16 step %i1 {
    scf.for %j = %i0 to %i16 step %i1 {
      memref.store %sentinel, %cs[%i, %j] : memref<16x16xf32>
    }
  }
  scf.for %i = %i0 to %i5 step %i1 {
    %row_zero = arith.cmpi eq, %i, %i0 : index
    %iv = arith.index_cast %i : index to i32
    scf.for %k = %i0 to %i7 step %i1 {
      %kv = arith.index_cast %k : index to i32
      %difference = arith.subi %iv, %kv : i32
      %f = arith.sitofp %difference : i32 to f32
      %first = arith.cmpi eq, %k, %i0 : index
      %special = arith.select %first, %x, %zero : f32
      %v = arith.select %row_zero, %special, %f : f32
      memref.store %v, %a[%i, %k] :
          memref<5x7xf32, strided<[32, 1], offset: 35>>
    }
    scf.for %j = %i0 to %i6 step %i1 {
      memref.store %initial, %c[%i, %j] :
          memref<5x6xf32, strided<[16, 2], offset: 49>>
    }
  }
  scf.for %k = %i0 to %i7 step %i1 {
    %kv = arith.index_cast %k : index to i32
    scf.for %j = %i0 to %i6 step %i1 {
      %jv = arith.index_cast %j : index to i32
      %difference = arith.subi %kv, %jv : i32
      %f = arith.sitofp %difference : i32 to f32
      %col_zero = arith.cmpi eq, %j, %i0 : index
      %first = arith.cmpi eq, %k, %i0 : index
      %special = arith.select %first, %y, %zero : f32
      %v = arith.select %col_zero, %special, %f : f32
      memref.store %v, %b[%k, %j] :
          memref<7x6xf32, strided<[16, 2], offset: 18>>
    }
  }
  func.call @named_f32(%ad, %bd, %cd) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>) -> ()
  // Compare the entire matrix with the separate scalar operations and reset C
  // to exercise the same contraction represented as a generic.
  %named_bad = func.call @check_strided_reference(%ad, %bd, %cd, %initial) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>, f32) -> i1
  func.call @generic_f32(%ad, %bd, %cd) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>) -> ()
  %generic_bad = func.call @check_strided_reference(%ad, %bd, %cd, %initial) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>, f32) -> i1
  // Zero K must preserve the original accumulator, including signed zero.
  %a0 = memref.subview %a[0, 0] [5, 0] [1, 1] :
      memref<5x7xf32, strided<[32, 1], offset: 35>> to
      memref<5x0xf32, strided<[32, 1], offset: 35>>
  %b0 = memref.subview %b[0, 0] [0, 6] [1, 1] :
      memref<7x6xf32, strided<[16, 2], offset: 18>> to
      memref<0x6xf32, strided<[16, 2], offset: 18>>
  %ad0 = memref.cast %a0 : memref<5x0xf32, strided<[32, 1], offset: 35>>
      to memref<?x?xf32, strided<[?, ?], offset: ?>>
  %bd0 = memref.cast %b0 : memref<0x6xf32, strided<[16, 2], offset: 18>>
      to memref<?x?xf32, strided<[?, ?], offset: ?>>
  memref.store %negative_zero, %c[%i0, %i0] :
      memref<5x6xf32, strided<[16, 2], offset: 49>>
  func.call @named_f32(%ad0, %bd0, %cd) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>) -> ()
  %empty_result = memref.load %c[%i0, %i0] :
      memref<5x6xf32, strided<[16, 2], offset: 49>>
  %got = arith.bitcast %empty_result : f32 to i32
  %want = arith.bitcast %negative_zero : f32 to i32
  %zero_k_bad = arith.cmpi ne, %got, %want : i32
  // The output's non-unit stride and masked tails must leave guard holes.
  %outside = memref.load %cs[%i0, %i0] : memref<16x16xf32>
  %hole = memref.load %cs[%i5, %i0] : memref<16x16xf32>
  %outside_bad = arith.cmpf une, %outside, %sentinel : f32
  %hole_bad = arith.cmpf une, %hole, %sentinel : f32
  %bad1 = arith.ori %named_bad, %generic_bad : i1
  %bad2 = arith.ori %zero_k_bad, %outside_bad : i1
  %bad3 = arith.ori %bad2, %hole_bad : i1
  %failed = arith.ori %bad1, %bad3 : i1
  return %failed : i1
}

func.func private @check_strided_reference(
    %a: memref<?x?xf32, strided<[?, ?], offset: ?>>,
    %b: memref<?x?xf32, strided<[?, ?], offset: ?>>,
    %c: memref<?x?xf32, strided<[?, ?], offset: ?>>,
    %initial: f32) -> i1 {
  %i0 = arith.constant 0 : index
  %i1 = arith.constant 1 : index
  %m = memref.dim %c, %i0 : memref<?x?xf32, strided<[?, ?], offset: ?>>
  %n = memref.dim %c, %i1 : memref<?x?xf32, strided<[?, ?], offset: ?>>
  %k = memref.dim %a, %i1 : memref<?x?xf32, strided<[?, ?], offset: ?>>
  %false = arith.constant false
  %bad = scf.for %i = %i0 to %m step %i1 iter_args(%bad_rows = %false) -> i1 {
    %row_bad = scf.for %j = %i0 to %n step %i1
        iter_args(%bad_cols = %bad_rows) -> i1 {
      %want = scf.for %l = %i0 to %k step %i1
          iter_args(%acc = %initial) -> f32 {
        %x = memref.load %a[%i, %l] :
            memref<?x?xf32, strided<[?, ?], offset: ?>>
        %y = memref.load %b[%l, %j] :
            memref<?x?xf32, strided<[?, ?], offset: ?>>
        %product = arith.mulf %x, %y : f32
        %next = arith.addf %acc, %product : f32
        scf.yield %next : f32
      }
      %got = memref.load %c[%i, %j] :
          memref<?x?xf32, strided<[?, ?], offset: ?>>
      %want_bits = arith.bitcast %want : f32 to i32
      %got_bits = arith.bitcast %got : f32 to i32
      %wrong = arith.cmpi ne, %want_bits, %got_bits : i32
      memref.store %initial, %c[%i, %j] :
          memref<?x?xf32, strided<[?, ?], offset: ?>>
      %failed = arith.ori %wrong, %bad_cols : i1
      scf.yield %failed : i1
    }
    scf.yield %row_bad : i1
  }
  return %bad : i1
}

// Exact small inputs are representable in BF16, FP16 and FP32, so all
// contractions (including the explicitly contracted version) have the same
// expected result. Shape 5x17 times 17x6 covers M/N/K tails
// and both packed slots.
func.func @check_widening() -> i1 {
  %a32 = memref.alloca() : memref<5x17xf32>
  %b32 = memref.alloca() : memref<17x6xf32>
  %ab = memref.alloca() : memref<5x17xbf16>
  %bb = memref.alloca() : memref<17x6xbf16>
  %ah = memref.alloca() : memref<5x17xf16>
  %bh = memref.alloca() : memref<17x6xf16>
  %c = memref.alloca() : memref<5x6xf32>
  %i0 = arith.constant 0 : index
  %i1 = arith.constant 1 : index
  %i5 = arith.constant 5 : index
  %i6 = arith.constant 6 : index
  %i17 = arith.constant 17 : index
  %half = arith.constant 0.5 : f32
  %quarter = arith.constant 0.25 : f32
  %initial = arith.constant 0.125 : f32
  scf.for %i = %i0 to %i5 step %i1 {
    %iv = arith.index_cast %i : index to i32
    scf.for %k = %i0 to %i17 step %i1 {
      %kv = arith.index_cast %k : index to i32
      %d = arith.subi %iv, %kv : i32
      %f = arith.sitofp %d : i32 to f32
      %value = arith.mulf %f, %half : f32
      %bv = arith.truncf %value : f32 to bf16
      %hv = arith.truncf %value : f32 to f16
      memref.store %value, %a32[%i, %k] : memref<5x17xf32>
      memref.store %bv, %ab[%i, %k] : memref<5x17xbf16>
      memref.store %hv, %ah[%i, %k] : memref<5x17xf16>
    }
    scf.for %j = %i0 to %i6 step %i1 {
      memref.store %initial, %c[%i, %j] : memref<5x6xf32>
    }
  }
  scf.for %k = %i0 to %i17 step %i1 {
    %kv = arith.index_cast %k : index to i32
    scf.for %j = %i0 to %i6 step %i1 {
      %jv = arith.index_cast %j : index to i32
      %d = arith.subi %kv, %jv : i32
      %f = arith.sitofp %d : i32 to f32
      %value = arith.mulf %f, %quarter : f32
      %bv = arith.truncf %value : f32 to bf16
      %hv = arith.truncf %value : f32 to f16
      memref.store %value, %b32[%k, %j] : memref<17x6xf32>
      memref.store %bv, %bb[%k, %j] : memref<17x6xbf16>
      memref.store %hv, %bh[%k, %j] : memref<17x6xf16>
    }
  }
  %ad = memref.cast %a32 : memref<5x17xf32>
      to memref<?x?xf32, strided<[?, ?], offset: ?>>
  %bd = memref.cast %b32 : memref<17x6xf32>
      to memref<?x?xf32, strided<[?, ?], offset: ?>>
  %cd = memref.cast %c : memref<5x6xf32>
      to memref<?x?xf32, strided<[?, ?], offset: ?>>
  func.call @named_bf16(%ab, %bb, %c) :
      (memref<5x17xbf16>, memref<17x6xbf16>, memref<5x6xf32>) -> ()
  %named_bf16_bad = func.call @check_strided_reference(
      %ad, %bd, %cd, %initial) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>, f32) -> i1
  func.call @generic_bf16(%ab, %bb, %c) :
      (memref<5x17xbf16>, memref<17x6xbf16>, memref<5x6xf32>) -> ()
  %generic_bf16_bad = func.call @check_strided_reference(
      %ad, %bd, %cd, %initial) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>, f32) -> i1
  func.call @named_f16(%ah, %bh, %c) :
      (memref<5x17xf16>, memref<17x6xf16>, memref<5x6xf32>) -> ()
  %named_f16_bad = func.call @check_strided_reference(%ad, %bd, %cd, %initial) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>, f32) -> i1
  func.call @generic_f16(%ah, %bh, %c) :
      (memref<5x17xf16>, memref<17x6xf16>, memref<5x6xf32>) -> ()
  %generic_f16_bad = func.call @check_strided_reference(
      %ad, %bd, %cd, %initial) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>, f32) -> i1
  func.call @contract_f32(%a32, %b32, %c) :
      (memref<5x17xf32>, memref<17x6xf32>, memref<5x6xf32>) -> ()
  %contract_f32_bad = func.call @check_strided_reference(
      %ad, %bd, %cd, %initial) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>, f32) -> i1
  func.call @contract_bf16(%ab, %bb, %c) :
      (memref<5x17xbf16>, memref<17x6xbf16>, memref<5x6xf32>) -> ()
  %contract_bf16_bad = func.call @check_strided_reference(
      %ad, %bd, %cd, %initial) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>, f32) -> i1
  // BF16 operands can generate half of the smallest FP32 subnormal.
  // This product must round to +0 before it is added to a subnormal
  // accumulator. Fusing the product with the accumulator would produce
  // two units instead of one.
  %tiny_bf16 = arith.constant 0x1A00 : bf16
  %tiny_f32 = arith.constant 0x1A000000 : f32
  %subnormal = arith.constant 0x00000001 : f32
  %zero_bf16 = arith.constant 0.0 : bf16
  %zero = arith.constant 0.0 : f32
  scf.for %i = %i0 to %i5 step %i1 {
    scf.for %k = %i0 to %i17 step %i1 {
      %first = arith.cmpi eq, %k, %i0 : index
      %v = arith.select %first, %tiny_bf16, %zero_bf16 : bf16
      %vf = arith.select %first, %tiny_f32, %zero : f32
      memref.store %v, %ab[%i, %k] : memref<5x17xbf16>
      memref.store %vf, %a32[%i, %k] : memref<5x17xf32>
    }
    scf.for %j = %i0 to %i6 step %i1 {
      memref.store %subnormal, %c[%i, %j] : memref<5x6xf32>
    }
  }
  scf.for %k = %i0 to %i17 step %i1 {
    scf.for %j = %i0 to %i6 step %i1 {
      memref.store %tiny_bf16, %bb[%k, %j] : memref<17x6xbf16>
      memref.store %tiny_f32, %b32[%k, %j] : memref<17x6xf32>
    }
  }
  func.call @named_bf16(%ab, %bb, %c) :
      (memref<5x17xbf16>, memref<17x6xbf16>, memref<5x6xf32>) -> ()
  %subnormal_named_bad = func.call @check_strided_reference(
      %ad, %bd, %cd, %subnormal) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>, f32) -> i1
  func.call @generic_bf16(%ab, %bb, %c) :
      (memref<5x17xbf16>, memref<17x6xbf16>, memref<5x6xf32>) -> ()
  %subnormal_generic_bad = func.call @check_strided_reference(
      %ad, %bd, %cd, %subnormal) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>, f32) -> i1
  // Contract permission alone does not permit changing a negative zero to
  // positive zero. A fused K tile padded with positive zeros would do so.
  %negative_zero = arith.constant -0.0 : f32
  %one = arith.constant 1.0 : f32
  %negative_zero_bf16 = arith.constant -0.0 : bf16
  %one_bf16 = arith.constant 1.0 : bf16
  %negative_zero_f16 = arith.constant -0.0 : f16
  %one_f16 = arith.constant 1.0 : f16
  scf.for %i = %i0 to %i5 step %i1 {
    scf.for %k = %i0 to %i17 step %i1 {
      memref.store %negative_zero, %a32[%i, %k] : memref<5x17xf32>
      memref.store %negative_zero_bf16, %ab[%i, %k] : memref<5x17xbf16>
      memref.store %negative_zero_f16, %ah[%i, %k] : memref<5x17xf16>
    }
    scf.for %j = %i0 to %i6 step %i1 {
      memref.store %negative_zero, %c[%i, %j] : memref<5x6xf32>
    }
  }
  scf.for %k = %i0 to %i17 step %i1 {
    scf.for %j = %i0 to %i6 step %i1 {
      memref.store %one, %b32[%k, %j] : memref<17x6xf32>
      memref.store %one_bf16, %bb[%k, %j] : memref<17x6xbf16>
      memref.store %one_f16, %bh[%k, %j] : memref<17x6xf16>
    }
  }
  func.call @contract_f32(%a32, %b32, %c) :
      (memref<5x17xf32>, memref<17x6xf32>, memref<5x6xf32>) -> ()
  %signed_zero_bad = func.call @check_strided_reference(
      %ad, %bd, %cd, %negative_zero) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>, f32) -> i1
  func.call @contract_bf16(%ab, %bb, %c) :
      (memref<5x17xbf16>, memref<17x6xbf16>, memref<5x6xf32>) -> ()
  %signed_zero_bf16_bad = func.call @check_strided_reference(
      %ad, %bd, %cd, %negative_zero) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>, f32) -> i1
  func.call @named_f16(%ah, %bh, %c) :
      (memref<5x17xf16>, memref<17x6xf16>, memref<5x6xf32>) -> ()
  %signed_zero_f16_bad = func.call @check_strided_reference(
      %ad, %bd, %cd, %negative_zero) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>, f32) -> i1
  %bad1 = arith.ori %named_bf16_bad, %generic_bf16_bad : i1
  %bad2 = arith.ori %named_f16_bad, %generic_f16_bad : i1
  %bad3 = arith.ori %bad1, %bad2 : i1
  %bad4 = arith.ori %bad3, %contract_f32_bad : i1
  %subnormal_bad = arith.ori %subnormal_named_bad, %subnormal_generic_bad : i1
  %bad5 = arith.ori %subnormal_bad, %signed_zero_bad : i1
  %bad6 = arith.ori %contract_bf16_bad, %signed_zero_bf16_bad : i1
  %bad7 = arith.ori %bad6, %signed_zero_f16_bad : i1
  %bad8 = arith.ori %bad4, %bad5 : i1
  %bad = arith.ori %bad8, %bad7 : i1
  return %bad : i1
}

// Native low-precision rounding is observable even when the FP32 result
// could represent the exact product. A(0,0)*B(0,0) rounds to 1.0 in the
// original type, so the initial -1.0 accumulator must cancel to +0. Other
// lanes contain distinct finite values to catch mistakes in packed placement.
func.func @check_native_narrow() -> i1 {
  %ab = memref.alloca() : memref<5x17xbf16>
  %bb = memref.alloca() : memref<17x6xbf16>
  %cb = memref.alloca() : memref<5x6xbf16>
  %ah = memref.alloca() : memref<5x17xf16>
  %bh = memref.alloca() : memref<17x6xf16>
  %ch = memref.alloca() : memref<5x6xf16>
  %i0 = arith.constant 0 : index
  %i1 = arith.constant 1 : index
  %i5 = arith.constant 5 : index
  %i6 = arith.constant 6 : index
  %i17 = arith.constant 17 : index
  %bf_x = arith.constant 0x3F81 : bf16
  %bf_y = arith.constant 0x3F7E : bf16
  %hf_x = arith.constant 0x3C01 : f16
  %hf_y = arith.constant 0x3BFE : f16
  %bf_zero = arith.constant 0.0 : bf16
  %hf_zero = arith.constant 0.0 : f16
  %bf_initial = arith.constant -1.0 : bf16
  %hf_initial = arith.constant -1.0 : f16
  %half = arith.constant 0.5 : f32
  %quarter = arith.constant 0.25 : f32
  %false = arith.constant false
  scf.for %i = %i0 to %i5 step %i1 {
    %row_zero = arith.cmpi eq, %i, %i0 : index
    %iv = arith.index_cast %i : index to i32
    scf.for %k = %i0 to %i17 step %i1 {
      %kv = arith.index_cast %k : index to i32
      %d = arith.subi %iv, %kv : i32
      %f = arith.sitofp %d : i32 to f32
      %value = arith.mulf %f, %half : f32
      %bv = arith.truncf %value : f32 to bf16
      %hv = arith.truncf %value : f32 to f16
      %first = arith.cmpi eq, %k, %i0 : index
      %b_special = arith.select %first, %bf_x, %bf_zero : bf16
      %h_special = arith.select %first, %hf_x, %hf_zero : f16
      %b_value = arith.select %row_zero, %b_special, %bv : bf16
      %h_value = arith.select %row_zero, %h_special, %hv : f16
      memref.store %b_value, %ab[%i, %k] : memref<5x17xbf16>
      memref.store %h_value, %ah[%i, %k] : memref<5x17xf16>
    }
    scf.for %j = %i0 to %i6 step %i1 {
      memref.store %bf_initial, %cb[%i, %j] : memref<5x6xbf16>
      memref.store %hf_initial, %ch[%i, %j] : memref<5x6xf16>
    }
  }
  scf.for %k = %i0 to %i17 step %i1 {
    %kv = arith.index_cast %k : index to i32
    scf.for %j = %i0 to %i6 step %i1 {
      %jv = arith.index_cast %j : index to i32
      %d = arith.subi %kv, %jv : i32
      %f = arith.sitofp %d : i32 to f32
      %value = arith.mulf %f, %quarter : f32
      %bv = arith.truncf %value : f32 to bf16
      %hv = arith.truncf %value : f32 to f16
      %col_zero = arith.cmpi eq, %j, %i0 : index
      %first = arith.cmpi eq, %k, %i0 : index
      %b_special = arith.select %first, %bf_y, %bf_zero : bf16
      %h_special = arith.select %first, %hf_y, %hf_zero : f16
      %b_value = arith.select %col_zero, %b_special, %bv : bf16
      %h_value = arith.select %col_zero, %h_special, %hv : f16
      memref.store %b_value, %bb[%k, %j] : memref<17x6xbf16>
      memref.store %h_value, %bh[%k, %j] : memref<17x6xf16>
    }
  }
  func.call @native_bf16(%ab, %bb, %cb) :
      (memref<5x17xbf16>, memref<17x6xbf16>, memref<5x6xbf16>) -> ()
  func.call @native_f16(%ah, %bh, %ch) :
      (memref<5x17xf16>, memref<17x6xf16>, memref<5x6xf16>) -> ()
  %bad = scf.for %i = %i0 to %i5 step %i1 iter_args(%bad_rows = %false) -> i1 {
    %row_bad = scf.for %j = %i0 to %i6 step %i1
        iter_args(%bad_cols = %bad_rows) -> i1 {
      %bf_want, %hf_want = scf.for %k = %i0 to %i17 step %i1
          iter_args(%bf_acc = %bf_initial, %hf_acc = %hf_initial)
          -> (bf16, f16) {
        %bx = memref.load %ab[%i, %k] : memref<5x17xbf16>
        %by = memref.load %bb[%k, %j] : memref<17x6xbf16>
        %hx = memref.load %ah[%i, %k] : memref<5x17xf16>
        %hy = memref.load %bh[%k, %j] : memref<17x6xf16>
        %bp = arith.mulf %bx, %by : bf16
        %hp = arith.mulf %hx, %hy : f16
        %bn = arith.addf %bf_acc, %bp : bf16
        %hn = arith.addf %hf_acc, %hp : f16
        scf.yield %bn, %hn : bf16, f16
      }
      %bf_got = memref.load %cb[%i, %j] : memref<5x6xbf16>
      %hf_got = memref.load %ch[%i, %j] : memref<5x6xf16>
      %bw = arith.bitcast %bf_want : bf16 to i16
      %bg = arith.bitcast %bf_got : bf16 to i16
      %hw = arith.bitcast %hf_want : f16 to i16
      %hg = arith.bitcast %hf_got : f16 to i16
      %bf_wrong = arith.cmpi ne, %bw, %bg : i16
      %hf_wrong = arith.cmpi ne, %hw, %hg : i16
      %wrong = arith.ori %bf_wrong, %hf_wrong : i1
      %failed = arith.ori %wrong, %bad_cols : i1
      scf.yield %failed : i1
    }
    scf.yield %row_bad : i1
  }
  return %bad : i1
}

// Standalone runtime test. Execute with available and busy AME states to check
// both the hardware path and the scalar fallback against the same references.
func.func @main() -> i32 {
  %strict_bad = func.call @check_strict() : () -> i1
  %wide_bad = func.call @check_widening() : () -> i1
  %native_bad = func.call @check_native_narrow() : () -> i1
  %wide_or_strict_bad = arith.ori %strict_bad, %wide_bad : i1
  %bad = arith.ori %wide_or_strict_bad, %native_bad : i1
  %status = arith.extui %bad : i1 to i32
  return %status : i32
}

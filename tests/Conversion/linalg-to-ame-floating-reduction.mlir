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
// RUN: buddy-llc %t.ll -mtriple=riscv64 -mattr=+m,+f,+d,+xame,+xame-gem5 \
// RUN:   -target-abi=lp64 -verify-machineinstrs -filetype=obj -o %t.o
// RUN: buddy-llc %t.ll -mtriple=riscv64 -mattr=+m,+f,+d,+xame,+xame-gem5 \
// RUN:   -target-abi=lp64 -verify-machineinstrs -o - | \
// RUN:   FileCheck %s --check-prefix=ASM
// RUN: buddy-opt %s --lower-linalg-to-ame --lower-ame \
// RUN:   --convert-linalg-to-loops --lower-affine --convert-scf-to-cf \
// RUN:   --expand-strided-metadata --lower-affine --convert-cf-to-llvm \
// RUN:   --convert-arith-to-llvm --convert-func-to-llvm \
// RUN:   --finalize-memref-to-llvm --reconcile-unrealized-casts | \
// RUN:   buddy-translate --buddy-to-llvmir -o %t.generic.ll
// RUN: buddy-llc %t.generic.ll -mtriple=riscv64 -mattr=+m,+f,+d,+xame \
// RUN:   -target-abi=lp64 -verify-machineinstrs -filetype=obj -o %t.generic.o

#id = affine_map<(i, j) -> (i, j)>
#swap = affine_map<(i, j) -> (j, i)>
#first = affine_map<(i, j) -> (i)>
#second = affine_map<(i, j) -> (j)>

// The outer iteration is a reduction, but the transposed input map makes the
// physical matrix operation a row reduction. Min padding is positive infinity.
func.func @row_min(%in: memref<?x?xf32, strided<[?, ?], offset: ?>>,
                   %out: memref<?xf32, strided<[?], offset: ?>>) {
  linalg.generic {indexing_maps = [#swap, #second],
                  iterator_types = ["reduction", "parallel"]}
      ins(%in : memref<?x?xf32, strided<[?, ?], offset: ?>>)
      outs(%out : memref<?xf32, strided<[?], offset: ?>>) {
  ^bb0(%x: f32, %init: f32):
    %r = arith.minimumf %init, %x : f32
    linalg.yield %r : f32
  }
  return
}
// CHECK-LABEL: func.func @row_min(
// CHECK-NOT: linalg.generic
// CHECK: ame.acquire
// TILE4: memref<4x4xf32>
// TILE8: memref<8x8xf32>
// CHECK: arith.constant 0x7F800000 : f32
// CHECK: ame.mls.rm
// CHECK: ame.mreducemin.row
// CHECK: ame.mss.rm
// CHECK: arith.minimumf
// CHECK: ame.release
// CHECK: } else {
// CHECK: arith.minimumf
// CHECK-NOT: linalg.generic
// CHECK: return
// ASM-LABEL: row_min:
// ASM: ame.acquire
// ASM: mreducemin.row
// ASM: ame.release

// The physical matrix dimension reduced here is the row index, independently
// of the iterator order. Maximum padding is negative infinity.
func.func @column_max(%in: memref<?x?xf32, strided<[?, ?], offset: ?>>,
                      %out: memref<?xf32, strided<[?], offset: ?>>) {
  linalg.generic {indexing_maps = [#id, #second],
                  iterator_types = ["reduction", "parallel"]}
      ins(%in : memref<?x?xf32, strided<[?, ?], offset: ?>>)
      outs(%out : memref<?xf32, strided<[?], offset: ?>>) {
  ^bb0(%x: f32, %init: f32):
    %r = arith.maximumf %x, %init : f32
    linalg.yield %r : f32
  }
  return
}
// CHECK-LABEL: func.func @column_max(
// CHECK-NOT: linalg.generic
// CHECK: ame.acquire
// CHECK: arith.constant 0xFF800000 : f32
// CHECK: ame.mreducemax.col
// CHECK: ame.mss.rm
// CHECK: arith.maximumf
// CHECK: ame.release
// CHECK: return
// ASM-LABEL: column_max:
// ASM: mreducemax.col
// ASM: ame.release

// Sum needs permission to regroup the original accumulator updates.
func.func @row_sum(%in: memref<?x?xf32, strided<[?, ?], offset: ?>>,
                   %out: memref<?xf32, strided<[?], offset: ?>>) {
  linalg.generic {indexing_maps = [#id, #first],
                  iterator_types = ["parallel", "reduction"]}
      ins(%in : memref<?x?xf32, strided<[?, ?], offset: ?>>)
      outs(%out : memref<?xf32, strided<[?], offset: ?>>) {
  ^bb0(%x: f32, %init: f32):
    %r = arith.addf %init, %x fastmath<reassoc,nsz> : f32
    linalg.yield %r : f32
  }
  return
}
// CHECK-LABEL: func.func @row_sum(
// CHECK-NOT: linalg.generic
// CHECK: ame.acquire
// CHECK: ame.mreduceadd.row
// CHECK: arith.addf {{.*}} fastmath<reassoc,nsz>
// CHECK: ame.release
// CHECK: } else {
// CHECK: arith.addf {{.*}} fastmath<reassoc,nsz>
// CHECK: return
// ASM-LABEL: row_sum:
// ASM: mreduceadd.row
// ASM: ame.release

func.func @column_sum(%in: memref<5x7xf32>, %out: memref<7xf32>) {
  linalg.generic {indexing_maps = [#id, #second],
                  iterator_types = ["reduction", "parallel"]}
      ins(%in : memref<5x7xf32>) outs(%out : memref<7xf32>) {
  ^bb0(%x: f32, %init: f32):
    %r = arith.addf %x, %init fastmath<fast> : f32
    linalg.yield %r : f32
  }
  return
}
// CHECK-LABEL: func.func @column_sum(
// CHECK-NOT: linalg.generic
// CHECK: ame.mreduceadd.col
// CHECK: ame.release
// CHECK: return
// ASM-LABEL: column_sum:
// ASM: mreduceadd.col

func.func @column_min(%in: memref<5x7xf32>, %out: memref<7xf32>) {
  linalg.generic {indexing_maps = [#id, #second],
                  iterator_types = ["reduction", "parallel"]}
      ins(%in : memref<5x7xf32>) outs(%out : memref<7xf32>) {
  ^bb0(%x: f32, %init: f32):
    %r = arith.minimumf %x, %init : f32
    linalg.yield %r : f32
  }
  return
}
// CHECK-LABEL: func.func @column_min(
// CHECK-NOT: linalg.generic
// CHECK: ame.mreducemin.col
// CHECK: ame.release
// CHECK: return
// ASM-LABEL: column_min:
// ASM: mreducemin.col

func.func @row_max(%in: memref<5x7xf32>, %out: memref<5xf32>) {
  linalg.generic {indexing_maps = [#id, #first],
                  iterator_types = ["parallel", "reduction"]}
      ins(%in : memref<5x7xf32>) outs(%out : memref<5xf32>) {
  ^bb0(%x: f32, %init: f32):
    %r = arith.maximumf %x, %init : f32
    linalg.yield %r : f32
  }
  return
}
// CHECK-LABEL: func.func @row_max(
// CHECK-NOT: linalg.generic
// CHECK: ame.mreducemax.row
// CHECK: ame.release
// CHECK: return
// ASM-LABEL: row_max:
// ASM: mreducemax.row

func.func @strict_sum(%in: memref<5x7xf32>, %out: memref<5xf32>) {
  linalg.generic {indexing_maps = [#id, #first],
                  iterator_types = ["parallel", "reduction"]}
      ins(%in : memref<5x7xf32>) outs(%out : memref<5xf32>) {
  ^bb0(%x: f32, %init: f32):
    %r = arith.addf %x, %init : f32
    linalg.yield %r : f32
  }
  return
}
// CHECK-LABEL: func.func @strict_sum(
// CHECK-NOT: ame.
// CHECK: linalg.generic
// CHECK: arith.addf
// CHECK-NOT: ame.
// CHECK: return

func.func @reassoc_only_sum(%in: memref<5x7xf32>, %out: memref<5xf32>) {
  linalg.generic {indexing_maps = [#id, #first],
                  iterator_types = ["parallel", "reduction"]}
      ins(%in : memref<5x7xf32>) outs(%out : memref<5xf32>) {
  ^bb0(%x: f32, %init: f32):
    %r = arith.addf %x, %init fastmath<reassoc> : f32
    linalg.yield %r : f32
  }
  return
}
// CHECK-LABEL: func.func @reassoc_only_sum(
// CHECK-NOT: ame.
// CHECK: linalg.generic
// CHECK: arith.addf {{.*}} fastmath<reassoc>
// CHECK-NOT: ame.
// CHECK: return

func.func @numeric_min(%in: memref<5x7xf32>, %out: memref<5xf32>) {
  linalg.generic {indexing_maps = [#id, #first],
                  iterator_types = ["parallel", "reduction"]}
      ins(%in : memref<5x7xf32>) outs(%out : memref<5xf32>) {
  ^bb0(%x: f32, %init: f32):
    %r = arith.minnumf %x, %init : f32
    linalg.yield %r : f32
  }
  return
}
// CHECK-LABEL: func.func @numeric_min(
// CHECK-NOT: ame.
// CHECK: linalg.generic
// CHECK: arith.minnumf
// CHECK-NOT: ame.
// CHECK: return

// Standalone gem5 main. Use nonzero offsets, strides, partial tiles, distinct
// initial values, signed zero, NaN and an empty reduction. The scalar reference
// runs outside Linalg. Sum inputs are exact small integers so reassociation
// cannot change their computed values in this test.
func.func @main() -> i32 {
  %storage = memref.alloca() : memref<12x16xf32>
  %data = memref.subview %storage[1, 1] [5, 7] [2, 2] : memref<12x16xf32>
      to memref<5x7xf32, strided<[32, 2], offset: 17>>
  %input = memref.cast %data : memref<5x7xf32, strided<[32, 2], offset: 17>>
      to memref<?x?xf32, strided<[?, ?], offset: ?>>
  %mins = memref.alloca() : memref<12xf32>
  %maxs = memref.alloca() : memref<16xf32>
  %sums = memref.alloca() : memref<5xf32>
  %min = memref.subview %mins[1] [5] [2] : memref<12xf32>
      to memref<5xf32, strided<[2], offset: 1>>
  %max = memref.subview %maxs[1] [7] [2] : memref<16xf32>
      to memref<7xf32, strided<[2], offset: 1>>
  %min_d = memref.cast %min : memref<5xf32, strided<[2], offset: 1>>
      to memref<?xf32, strided<[?], offset: ?>>
  %max_d = memref.cast %max : memref<7xf32, strided<[2], offset: 1>>
      to memref<?xf32, strided<[?], offset: ?>>
  %sum_d = memref.cast %sums : memref<5xf32>
      to memref<?xf32, strided<[?], offset: ?>>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c5 = arith.constant 5 : index
  %c6 = arith.constant 6 : index
  %c7 = arith.constant 7 : index
  %c12 = arith.constant 12 : index
  %c16 = arith.constant 16 : index
  %ten = arith.constant 10 : index
  %sentinel = arith.constant 77.0 : f32
  %sum_init = arith.constant 0.25 : f32
  %min_init = arith.constant 10.0 : f32
  %max_init = arith.constant -10.0 : f32
  %positive = arith.constant 20.0 : f32
  %negative = arith.constant -20.0 : f32
  %pos_zero = arith.constant 0.0 : f32
  %neg_zero = arith.constant -0.0 : f32
  %nan = arith.constant 0x7FC12345 : f32
  %false = arith.constant false
  scf.for %i = %c0 to %c12 step %c1 {
    memref.store %sentinel, %mins[%i] : memref<12xf32>
  }
  scf.for %j = %c0 to %c16 step %c1 {
    memref.store %sentinel, %maxs[%j] : memref<16xf32>
  }
  scf.for %i = %c0 to %c5 step %c1 {
    memref.store %sum_init, %sums[%i] : memref<5xf32>
    memref.store %min_init, %min[%i] : memref<5xf32, strided<[2], offset: 1>>
    scf.for %j = %c0 to %c7 step %c1 {
      %r = arith.muli %i, %ten : index
      %v = arith.subi %j, %r : index
      %v32 = arith.index_cast %v : index to i32
      %f = arith.sitofp %v32 : i32 to f32
      memref.store %f, %data[%i, %j] :
          memref<5x7xf32, strided<[32, 2], offset: 17>>
    }
  }
  scf.for %j = %c0 to %c7 step %c1 {
    memref.store %max_init, %max[%j] : memref<7xf32, strided<[2], offset: 1>>
  }
  func.call @row_sum(%input, %sum_d) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?xf32, strided<[?], offset: ?>>) -> ()
  %sum_bad = scf.for %i = %c0 to %c5 step %c1 iter_args(%bad = %false) -> i1 {
    %want = scf.for %j = %c0 to %c7 step %c1
        iter_args(%acc = %sum_init) -> f32 {
      %v = memref.load %data[%i, %j] :
          memref<5x7xf32, strided<[32, 2], offset: 17>>
      %next = arith.addf %acc, %v : f32
      scf.yield %next : f32
    }
    %got = memref.load %sums[%i] : memref<5xf32>
    %wrong = arith.cmpf une, %want, %got : f32
    %failed = arith.ori %bad, %wrong : i1
    scf.yield %failed : i1
  }
  // Row zero reduces +0 and -0 to -0. Row four has only positive values,
  // so its tail must not be padded with zero. Another lane is NaN.
  scf.for %j = %c0 to %c7 step %c1 {
    memref.store %pos_zero, %data[%c0, %j] :
        memref<5x7xf32, strided<[32, 2], offset: 17>>
    memref.store %positive, %data[%c4, %j] :
        memref<5x7xf32, strided<[32, 2], offset: 17>>
  }
  memref.store %neg_zero, %data[%c0, %c6] :
      memref<5x7xf32, strided<[32, 2], offset: 17>>
  memref.store %nan, %data[%c1, %c4] :
      memref<5x7xf32, strided<[32, 2], offset: 17>>
  func.call @row_min(%input, %min_d) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?xf32, strided<[?], offset: ?>>) -> ()
  %min_bad = scf.for %i = %c0 to %c5 step %c1 iter_args(%bad = %sum_bad) -> i1 {
    %want = scf.for %j = %c0 to %c7 step %c1
        iter_args(%acc = %min_init) -> f32 {
      %v = memref.load %data[%i, %j] :
          memref<5x7xf32, strided<[32, 2], offset: 17>>
      %next = arith.minimumf %acc, %v : f32
      scf.yield %next : f32
    }
    %got = memref.load %min[%i] : memref<5xf32, strided<[2], offset: 1>>
    %wrong = func.call @different(%want, %got) : (f32, f32) -> i1
    %failed = arith.ori %bad, %wrong : i1
    scf.yield %failed : i1
  }
  // Column zero includes +0 among negative zeros, requiring a +0 maximum.
  // Column five has only negative values, so zero padding would be wrong.
  scf.for %i = %c1 to %c5 step %c1 {
    memref.store %neg_zero, %data[%i, %c0] :
        memref<5x7xf32, strided<[32, 2], offset: 17>>
  }
  scf.for %i = %c0 to %c5 step %c1 {
    memref.store %negative, %data[%i, %c5] :
        memref<5x7xf32, strided<[32, 2], offset: 17>>
  }
  func.call @column_max(%input, %max_d) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?xf32, strided<[?], offset: ?>>) -> ()
  %max_bad = scf.for %j = %c0 to %c7 step %c1 iter_args(%bad = %min_bad) -> i1 {
    %want = scf.for %i = %c0 to %c5 step %c1
        iter_args(%acc = %max_init) -> f32 {
      %v = memref.load %data[%i, %j] :
          memref<5x7xf32, strided<[32, 2], offset: 17>>
      %next = arith.maximumf %acc, %v : f32
      scf.yield %next : f32
    }
    %got = memref.load %max[%j] : memref<7xf32, strided<[2], offset: 1>>
    %wrong = func.call @different(%want, %got) : (f32, f32) -> i1
    %failed = arith.ori %bad, %wrong : i1
    scf.yield %failed : i1
  }
  %min_guard_bad = scf.for %i = %c0 to %c12 step %c1
      iter_args(%bad = %max_bad) -> i1 {
    %valid = arith.cmpi ult, %i, %ten : index
    %mod = arith.remui %i, %c2 : index
    %odd = arith.cmpi eq, %mod, %c1 : index
    %used = arith.andi %odd, %valid : i1
    %wrong = scf.if %used -> i1 {
      scf.yield %false : i1
    } else {
      %v = memref.load %mins[%i] : memref<12xf32>
      %w = arith.cmpf une, %v, %sentinel : f32
      scf.yield %w : i1
    }
    %failed = arith.ori %bad, %wrong : i1
    scf.yield %failed : i1
  }
  %guard_bad = scf.for %i = %c0 to %c16 step %c1
      iter_args(%bad = %min_guard_bad) -> i1 {
    %mod = arith.remui %i, %c2 : index
    %odd = arith.cmpi eq, %mod, %c1 : index
    %end = arith.subi %c16, %c1 : index
    %before_end = arith.cmpi ult, %i, %end : index
    %used = arith.andi %odd, %before_end : i1
    %wrong = scf.if %used -> i1 {
      scf.yield %false : i1
    } else {
      %v = memref.load %maxs[%i] : memref<16xf32>
      %w = arith.cmpf une, %v, %sentinel : f32
      scf.yield %w : i1
    }
    %failed = arith.ori %bad, %wrong : i1
    scf.yield %failed : i1
  }
  %empty = memref.subview %data[0, 0] [5, 0] [1, 1] :
      memref<5x7xf32, strided<[32, 2], offset: 17>>
      to memref<5x0xf32, strided<[32, 2], offset: 17>>
  %empty_d = memref.cast %empty : memref<5x0xf32, strided<[32, 2], offset: 17>>
      to memref<?x?xf32, strided<[?, ?], offset: ?>>
  memref.store %nan, %min[%c0] : memref<5xf32, strided<[2], offset: 1>>
  func.call @row_min(%empty_d, %min_d) :
      (memref<?x?xf32, strided<[?, ?], offset: ?>>,
       memref<?xf32, strided<[?], offset: ?>>) -> ()
  %empty_result = memref.load %min[%c0] : memref<5xf32, strided<[2], offset: 1>>
  %a = arith.bitcast %empty_result : f32 to i32
  %b = arith.bitcast %nan : f32 to i32
  %empty_bad = arith.cmpi ne, %a, %b : i32
  %failed = arith.ori %guard_bad, %empty_bad : i1
  %result = arith.extui %failed : i1 to i32
  return %result : i32
}

// Check exact bits, including signed zero, except for permitted NaN payloads.
func.func private @different(%want: f32, %got: f32) -> i1 {
  %a = arith.bitcast %want : f32 to i32
  %b = arith.bitcast %got : f32 to i32
  %wrong_bits = arith.cmpi ne, %a, %b : i32
  %want_nan = arith.cmpf uno, %want, %want : f32
  %got_nan = arith.cmpf uno, %got, %got : f32
  %both_nan = arith.andi %want_nan, %got_nan : i1
  %false = arith.constant false
  %wrong = arith.select %both_nan, %false, %wrong_bits : i1
  return %wrong : i1
}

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
// RUN:   FileCheck %s
// RUN: buddy-opt %s --lower-linalg-to-ame --lower-ame \
// RUN:   --convert-linalg-to-loops --lower-affine --convert-scf-to-cf \
// RUN:   --expand-strided-metadata --lower-affine --convert-cf-to-llvm \
// RUN:   --convert-arith-to-llvm --convert-func-to-llvm \
// RUN:   --finalize-memref-to-llvm --reconcile-unrealized-casts | \
// RUN:   buddy-translate --buddy-to-llvmir -o %t.generic.ll
// RUN: buddy-llc %t.generic.ll -mtriple=riscv64 -mattr=+m,+f,+d,+zfh,+xame \
// RUN:   -target-abi=lp64 -verify-machineinstrs -filetype=obj -o %t.generic.o
// RUN: buddy-llc %t.ll -mtriple=riscv64 \
// RUN:   -mattr=+m,+f,+d,+zfh,+zfbfmin,+xame,+xame-gem5 -target-abi=lp64 \
// RUN:   -verify-machineinstrs -filetype=obj -o %t.bf16.o

// Standalone main for AME_gem5 Linux-SE with scalar F/D/Zfh enabled. Link an
// LP64 compiler runtime providing __truncsfbf2 for targets without Zfbfmin.
// Both available and busy AME backend states must return guest exit code zero.
// The 5x19 logical shape crosses tile boundaries in both dimensions, including
// both halves of a packed BF16 tile. Each logical element has a distinct value.
// Scalar references are computed outside Linalg and compared bit for bit.

#id = affine_map<(i, j) -> (i, j)>

func.func @bf16_product(
    %a: memref<?x?xbf16, strided<[?, ?], offset: ?>>,
    %b: memref<?x?xbf16, strided<[?, ?], offset: ?>>,
    %out: memref<?x?xf32, strided<[?, ?], offset: ?>>) {
  linalg.generic {indexing_maps = [#id, #id, #id],
                  iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : memref<?x?xbf16, strided<[?, ?], offset: ?>>,
                   memref<?x?xbf16, strided<[?, ?], offset: ?>>)
      outs(%out : memref<?x?xf32, strided<[?, ?], offset: ?>>) {
  ^bb0(%x: bf16, %y: bf16, %old: f32):
    %xf = arith.extf %x : bf16 to f32
    %yf = arith.extf %y : bf16 to f32
    %product = arith.mulf %xf, %yf : f32
    linalg.yield %product : f32
  }
  return
}
// CHECK-LABEL: bf16_product:
// CHECK: ame.acquire
// CHECK: msettyp
// CHECK: munpack.ew.x
// CHECK: mmul.ew
// CHECK: mss.rm
// CHECK: ame.release

func.func @f32_arithmetic(%a: memref<5x19xf32>, %b: memref<5x19xf32>,
                          %out: memref<5x19xf32>) {
  linalg.generic {indexing_maps = [#id, #id, #id],
                  iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : memref<5x19xf32>, memref<5x19xf32>)
      outs(%out : memref<5x19xf32>) {
  ^bb0(%x: f32, %y: f32, %old: f32):
    %sum = arith.addf %x, %y : f32
    %difference = arith.subf %sum, %old : f32
    %product = arith.mulf %difference, %x : f32
    linalg.yield %product : f32
  }
  return
}
// CHECK-LABEL: f32_arithmetic:
// CHECK: ame.acquire
// CHECK: madd.ew
// CHECK: msub.ew
// CHECK: mmul.ew
// CHECK: ame.release

func.func @bf16_roundtrip(%a: memref<5x19xbf16>, %b: memref<5x19xf32>,
                           %c: memref<5x19xbf16>) {
  linalg.generic {indexing_maps = [#id, #id, #id],
                  iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : memref<5x19xbf16>, memref<5x19xf32>)
      outs(%c : memref<5x19xbf16>) {
  ^bb0(%x: bf16, %scale: f32, %old: bf16):
    %xf = arith.extf %x : bf16 to f32
    %product = arith.mulf %xf, %scale : f32
    %narrow = arith.truncf %product : f32 to bf16
    %bias = arith.constant 0.125 : bf16
    %shifted = arith.subf %narrow, %bias : bf16
    %result = arith.mulf %shifted, %x : bf16
    linalg.yield %result : bf16
  }
  return
}
// CHECK-LABEL: bf16_roundtrip:
// CHECK: ame.acquire
// CHECK: munpack.ew.x
// CHECK: mmul.ew
// CHECK: mpack.ew.x
// CHECK: msub.ew
// CHECK: mmul.ew
// CHECK: ame.release

func.func @f16_roundtrip(%a: memref<5x19xf16>, %b: memref<5x19xf32>,
                          %c: memref<5x19xf16>) {
  linalg.generic {indexing_maps = [#id, #id, #id],
                  iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : memref<5x19xf16>, memref<5x19xf32>)
      outs(%c : memref<5x19xf16>) {
  ^bb0(%x: f16, %scale: f32, %old: f16):
    %xf = arith.extf %x : f16 to f32
    %product = arith.mulf %xf, %scale : f32
    %narrow = arith.truncf %product : f32 to f16
    %sum = arith.addf %narrow, %x : f16
    %result = arith.mulf %sum, %old : f16
    linalg.yield %result : f16
  }
  return
}
// CHECK-LABEL: f16_roundtrip:
// CHECK: ame.acquire
// CHECK: munpack.ew.x
// CHECK: mmul.ew
// CHECK: mpack.ew.x
// CHECK: madd.ew
// CHECK: mmul.ew
// CHECK: ame.release

func.func @check_narrow() -> i1 {
  %ba = memref.alloca() : memref<5x19xbf16>
  %bc = memref.alloca() : memref<5x19xbf16>
  %ha = memref.alloca() : memref<5x19xf16>
  %hc = memref.alloca() : memref<5x19xf16>
  %bf_scale = memref.alloca() : memref<5x19xf32>
  %hf_scale = memref.alloca() : memref<5x19xf32>
  %i0 = arith.constant 0 : index
  %i1 = arith.constant 1 : index
  %i5 = arith.constant 5 : index
  %i19 = arith.constant 19 : index
  %nineteen = arith.constant 19 : i32
  %bf_one = arith.constant 16256 : i32
  %hf_one = arith.constant 15360 : i32
  %bf_halfway = arith.constant 1.00390625 : f32
  %hf_halfway = arith.constant 1.00048828125 : f32
  %bias = arith.constant 0.125 : bf16
  %initial = arith.constant -0.5 : f16
  %false = arith.constant false
  scf.for %i = %i0 to %i5 step %i1 {
    %row = arith.index_cast %i : index to i32
    %offset = arith.muli %row, %nineteen : i32
    scf.for %j = %i0 to %i19 step %i1 {
      %col = arith.index_cast %j : index to i32
      %linear = arith.addi %offset, %col : i32
      %raw_bf = arith.addi %bf_one, %linear : i32
      %raw_hf = arith.addi %hf_one, %linear : i32
      %bits_bf = arith.trunci %raw_bf : i32 to i16
      %bits_hf = arith.trunci %raw_hf : i32 to i16
      %av = arith.bitcast %bits_bf : i16 to bf16
      %hv = arith.bitcast %bits_hf : i16 to f16
      memref.store %av, %ba[%i, %j] : memref<5x19xbf16>
      memref.store %hv, %ha[%i, %j] : memref<5x19xf16>
      memref.store %bf_halfway, %bf_scale[%i, %j] : memref<5x19xf32>
      memref.store %hf_halfway, %hf_scale[%i, %j] : memref<5x19xf32>
      memref.store %initial, %hc[%i, %j] : memref<5x19xf16>
    }
  }
  func.call @bf16_roundtrip(%ba, %bf_scale, %bc) :
      (memref<5x19xbf16>, memref<5x19xf32>, memref<5x19xbf16>) -> ()
  func.call @f16_roundtrip(%ha, %hf_scale, %hc) :
      (memref<5x19xf16>, memref<5x19xf32>, memref<5x19xf16>) -> ()
  %bad = scf.for %i = %i0 to %i5 step %i1
      iter_args(%bad_rows = %false) -> (i1) {
    %row_bad = scf.for %j = %i0 to %i19 step %i1
        iter_args(%bad_cols = %bad_rows) -> (i1) {
      %a = memref.load %ba[%i, %j] : memref<5x19xbf16>
      %af = arith.extf %a : bf16 to f32
      %bf_product = arith.mulf %af, %bf_halfway : f32
      %bf_narrow = arith.truncf %bf_product : f32 to bf16
      %bf_shifted = arith.subf %bf_narrow, %bias : bf16
      %bf_expected = arith.mulf %bf_shifted, %a : bf16
      %bf_actual = memref.load %bc[%i, %j] : memref<5x19xbf16>
      %bf_want = arith.bitcast %bf_expected : bf16 to i16
      %bf_got = arith.bitcast %bf_actual : bf16 to i16
      %bf_wrong = arith.cmpi ne, %bf_want, %bf_got : i16
      %h = memref.load %ha[%i, %j] : memref<5x19xf16>
      %hf = arith.extf %h : f16 to f32
      %hf_product = arith.mulf %hf, %hf_halfway : f32
      %hf_narrow = arith.truncf %hf_product : f32 to f16
      %hf_sum = arith.addf %hf_narrow, %h : f16
      %hf_expected = arith.mulf %hf_sum, %initial : f16
      %hf_actual = memref.load %hc[%i, %j] : memref<5x19xf16>
      %hf_want = arith.bitcast %hf_expected : f16 to i16
      %hf_got = arith.bitcast %hf_actual : f16 to i16
      %hf_wrong = arith.cmpi ne, %hf_want, %hf_got : i16
      %either = arith.ori %bf_wrong, %hf_wrong : i1
      %failed = arith.ori %bad_cols, %either : i1
      scf.yield %failed : i1
    }
    scf.yield %row_bad : i1
  }
  return %bad : i1
}

// NaNs are propagated, minimum(+0,-0) is -0 and maximum(+0,-0) is +0.
memref.global "private" constant @minmax_a : memref<6xf32> =
    dense<[0.0, -0.0, 0x7FC00001, 2.0, 0xFF800000, 0x7F800000]>
memref.global "private" constant @minmax_b : memref<6xf32> =
    dense<[-0.0, 0.0, 1.0, 0x7FC00001, 1.0, -1.0]>

func.func @check_minmax() -> i1 {
  %a = memref.get_global @minmax_a : memref<6xf32>
  %b = memref.get_global @minmax_b : memref<6xf32>
  %min = memref.alloca() : memref<6xf32>
  %max = memref.alloca() : memref<6xf32>
  linalg.generic {indexing_maps = [affine_map<(i) -> (i)>,
                                  affine_map<(i) -> (i)>,
                                  affine_map<(i) -> (i)>],
                  iterator_types = ["parallel"]}
      ins(%a, %b : memref<6xf32>, memref<6xf32>)
      outs(%min : memref<6xf32>) {
  ^bb0(%x: f32, %y: f32, %old: f32):
    %v = arith.minimumf %x, %y : f32
    linalg.yield %v : f32
  }
  linalg.generic {indexing_maps = [affine_map<(i) -> (i)>,
                                  affine_map<(i) -> (i)>,
                                  affine_map<(i) -> (i)>],
                  iterator_types = ["parallel"]}
      ins(%a, %b : memref<6xf32>, memref<6xf32>)
      outs(%max : memref<6xf32>) {
  ^bb0(%x: f32, %y: f32, %old: f32):
    %v = arith.maximumf %x, %y : f32
    linalg.yield %v : f32
  }
  %i0 = arith.constant 0 : index
  %i1 = arith.constant 1 : index
  %i6 = arith.constant 6 : index
  %false = arith.constant false
  %bad = scf.for %i = %i0 to %i6 step %i1
      iter_args(%sofar = %false) -> (i1) {
    %x = memref.load %a[%i] : memref<6xf32>
    %y = memref.load %b[%i] : memref<6xf32>
    %want_min = arith.minimumf %x, %y : f32
    %want_max = arith.maximumf %x, %y : f32
    %got_min = memref.load %min[%i] : memref<6xf32>
    %got_max = memref.load %max[%i] : memref<6xf32>
    %nan_input = arith.cmpf uno, %x, %y : f32
    %wrong = scf.if %nan_input -> (i1) {
      %min_finite = arith.cmpf ord, %got_min, %got_min : f32
      %max_finite = arith.cmpf ord, %got_max, %got_max : f32
      %either = arith.ori %min_finite, %max_finite : i1
      scf.yield %either : i1
    } else {
      %m1 = arith.bitcast %want_min : f32 to i32
      %m2 = arith.bitcast %got_min : f32 to i32
      %x1 = arith.bitcast %want_max : f32 to i32
      %x2 = arith.bitcast %got_max : f32 to i32
      %wm = arith.cmpi ne, %m1, %m2 : i32
      %wx = arith.cmpi ne, %x1, %x2 : i32
      %either = arith.ori %wm, %wx : i1
      scf.yield %either : i1
    }
    %failed = arith.ori %sofar, %wrong : i1
    scf.yield %failed : i1
  }
  return %bad : i1
}
// CHECK-LABEL: check_minmax:
// CHECK: ame.acquire
// CHECK: mmin.ew
// CHECK: ame.release
// CHECK: ame.acquire
// CHECK: mmax.ew
// CHECK: ame.release

// A rank-one mixed-precision generic must advance across both packed squares.
// Use its output as a projected row input to a transposed BF16 generic.
func.func @check_rank_layout() -> i1 {
  %row_in = memref.alloca() : memref<19xbf16>
  %row = memref.alloca() : memref<19xbf16>
  %transposed = memref.alloca() : memref<19x5xbf16>
  %out = memref.alloca() : memref<5x19xbf16>
  %i0 = arith.constant 0 : index
  %i1 = arith.constant 1 : index
  %i5 = arith.constant 5 : index
  %i19 = arith.constant 19 : index
  %five = arith.constant 5 : i32
  %one_bf = arith.constant 16256 : i32
  %two_bf = arith.constant 16384 : i32
  %scale = arith.constant 1.00390625 : f32
  %false = arith.constant false
  scf.for %j = %i0 to %i19 step %i1 {
    %col = arith.index_cast %j : index to i32
    %row_bits = arith.addi %one_bf, %col : i32
    %row_bits16 = arith.trunci %row_bits : i32 to i16
    %row_value = arith.bitcast %row_bits16 : i16 to bf16
    memref.store %row_value, %row_in[%j] : memref<19xbf16>
    %base = arith.muli %col, %five : i32
    scf.for %i = %i0 to %i5 step %i1 {
      %iv = arith.index_cast %i : index to i32
      %linear = arith.addi %base, %iv : i32
      %bits = arith.addi %two_bf, %linear : i32
      %bits16 = arith.trunci %bits : i32 to i16
      %v = arith.bitcast %bits16 : i16 to bf16
      memref.store %v, %transposed[%j, %i] : memref<19x5xbf16>
    }
  }
  linalg.generic {indexing_maps = [affine_map<(i) -> (i)>,
                                  affine_map<(i) -> (i)>],
                  iterator_types = ["parallel"]}
      ins(%row_in : memref<19xbf16>) outs(%row : memref<19xbf16>) {
  ^bb0(%x: bf16, %old: bf16):
    %xf = arith.extf %x : bf16 to f32
    %product = arith.mulf %xf, %scale : f32
    %result = arith.truncf %product : f32 to bf16
    linalg.yield %result : bf16
  }
  linalg.generic {indexing_maps = [affine_map<(i, j) -> (j, i)>,
                                  affine_map<(i, j) -> (j)>, #id],
                  iterator_types = ["parallel", "parallel"]}
      ins(%transposed, %row : memref<19x5xbf16>, memref<19xbf16>)
      outs(%out : memref<5x19xbf16>) {
  ^bb0(%x: bf16, %y: bf16, %old: bf16):
    %sum = arith.addf %x, %y : bf16
    linalg.yield %sum : bf16
  }
  %bad = scf.for %j = %i0 to %i19 step %i1
      iter_args(%sofar = %false) -> (i1) {
    %x = memref.load %row_in[%j] : memref<19xbf16>
    %xf = arith.extf %x : bf16 to f32
    %product = arith.mulf %xf, %scale : f32
    %want_row = arith.truncf %product : f32 to bf16
    %got_row = memref.load %row[%j] : memref<19xbf16>
    %rb1 = arith.bitcast %want_row : bf16 to i16
    %rb2 = arith.bitcast %got_row : bf16 to i16
    %wrong_row = arith.cmpi ne, %rb1, %rb2 : i16
    %bad_row = arith.ori %sofar, %wrong_row : i1
    %bad_col = scf.for %i = %i0 to %i5 step %i1
        iter_args(%bad_cells = %bad_row) -> (i1) {
      %a = memref.load %transposed[%j, %i] : memref<19x5xbf16>
      %want = arith.addf %a, %want_row : bf16
      %got = memref.load %out[%i, %j] : memref<5x19xbf16>
      %want_bits = arith.bitcast %want : bf16 to i16
      %got_bits = arith.bitcast %got : bf16 to i16
      %wrong = arith.cmpi ne, %want_bits, %got_bits : i16
      %failed = arith.ori %bad_cells, %wrong : i1
      scf.yield %failed : i1
    }
    scf.yield %bad_col : i1
  }
  return %bad : i1
}
// CHECK-LABEL: check_rank_layout:
// CHECK: ame.acquire
// CHECK: munpack.ew.x
// CHECK: mmul.ew
// CHECK: mpack.ew.x
// CHECK: ame.release
// CHECK: ame.acquire
// CHECK: madd.ew
// CHECK: ame.release

func.func @main() -> i32 {
  %a_storage = memref.alloca() : memref<12x40xbf16>
  %b_storage = memref.alloca() : memref<12x40xbf16>
  %out_storage = memref.alloca() : memref<12x40xf32>
  %a = memref.subview %a_storage[1, 1] [5, 19] [2, 2] :
      memref<12x40xbf16> to memref<5x19xbf16, strided<[80, 2], offset: 41>>
  %b = memref.subview %b_storage[1, 1] [5, 19] [2, 2] :
      memref<12x40xbf16> to memref<5x19xbf16, strided<[80, 2], offset: 41>>
  %out = memref.subview %out_storage[1, 1] [5, 19] [2, 2] :
      memref<12x40xf32> to memref<5x19xf32, strided<[80, 2], offset: 41>>
  %ad = memref.cast %a : memref<5x19xbf16, strided<[80, 2], offset: 41>>
      to memref<?x?xbf16, strided<[?, ?], offset: ?>>
  %bd = memref.cast %b : memref<5x19xbf16, strided<[80, 2], offset: 41>>
      to memref<?x?xbf16, strided<[?, ?], offset: ?>>
  %od = memref.cast %out : memref<5x19xf32, strided<[80, 2], offset: 41>>
      to memref<?x?xf32, strided<[?, ?], offset: ?>>
  %fa = memref.alloca() : memref<5x19xf32>
  %fb = memref.alloca() : memref<5x19xf32>
  %fc = memref.alloca() : memref<5x19xf32>
  %i0 = arith.constant 0 : index
  %i1 = arith.constant 1 : index
  %i5 = arith.constant 5 : index
  %i10 = arith.constant 10 : index
  %i12 = arith.constant 12 : index
  %i19 = arith.constant 19 : index
  %i38 = arith.constant 38 : index
  %i40 = arith.constant 40 : index
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %two = arith.constant 2 : i32
  %nineteen = arith.constant 19 : i32
  %shift = arith.constant 16 : i32
  %a_base = arith.constant 16256 : i32  // BF16 +1.0
  %b_base = arith.constant 49152 : i32  // BF16 -2.0
  %minus_zero = arith.constant 32768 : i32
  %sentinel = arith.constant 99.0 : f32
  %initial = arith.constant 0.375 : f32
  %false = arith.constant false
  scf.for %i = %i0 to %i12 step %i1 {
    scf.for %j = %i0 to %i40 step %i1 {
      memref.store %sentinel, %out_storage[%i, %j] : memref<12x40xf32>
    }
  }
  scf.for %i = %i0 to %i5 step %i1 {
    %row = arith.index_cast %i : index to i32
    %offset = arith.muli %row, %nineteen : i32
    scf.for %j = %i0 to %i19 step %i1 {
      %col = arith.index_cast %j : index to i32
      %linear = arith.addi %offset, %col : i32
      %delta = arith.muli %linear, %two : i32
      %a_bits = arith.addi %a_base, %linear : i32
      %b_bits = arith.addi %b_base, %delta : i32
      // Special lanes exercise signed zero and gradual underflow.
      %first = arith.cmpi eq, %linear, %zero : i32
      %second = arith.cmpi eq, %linear, %one : i32
      %finite_a = arith.select %second, %one, %a_bits : i32
      %raw_a = arith.select %first, %minus_zero, %finite_a : i32
      %special = arith.ori %first, %second : i1
      %raw_b = arith.select %special, %a_base, %b_bits : i32
      %a16 = arith.trunci %raw_a : i32 to i16
      %b16 = arith.trunci %raw_b : i32 to i16
      %av = arith.bitcast %a16 : i16 to bf16
      %bv = arith.bitcast %b16 : i16 to bf16
      memref.store %av, %a[%i, %j] :
          memref<5x19xbf16, strided<[80, 2], offset: 41>>
      memref.store %bv, %b[%i, %j] :
          memref<5x19xbf16, strided<[80, 2], offset: 41>>
      // Independently construct FP32 inputs from the exact BF16 bit pattern.
      %a32 = arith.shli %raw_a, %shift : i32
      %b32 = arith.shli %raw_b, %shift : i32
      %afv = arith.bitcast %a32 : i32 to f32
      %bfv = arith.bitcast %b32 : i32 to f32
      memref.store %afv, %fa[%i, %j] : memref<5x19xf32>
      memref.store %bfv, %fb[%i, %j] : memref<5x19xf32>
      memref.store %initial, %fc[%i, %j] : memref<5x19xf32>
    }
  }
  func.call @bf16_product(%ad, %bd, %od) :
      (memref<?x?xbf16, strided<[?, ?], offset: ?>>,
       memref<?x?xbf16, strided<[?, ?], offset: ?>>,
       memref<?x?xf32, strided<[?, ?], offset: ?>>) -> ()
  func.call @f32_arithmetic(%fa, %fb, %fc) :
      (memref<5x19xf32>, memref<5x19xf32>, memref<5x19xf32>) -> ()

  %bad = scf.for %i = %i0 to %i5 step %i1
      iter_args(%bad_rows = %false) -> (i1) {
    %row_bad = scf.for %j = %i0 to %i19 step %i1
        iter_args(%bad_cols = %bad_rows) -> (i1) {
      %x = memref.load %fa[%i, %j] : memref<5x19xf32>
      %y = memref.load %fb[%i, %j] : memref<5x19xf32>
      %expected = arith.mulf %x, %y : f32
      %actual = memref.load %out[%i, %j] :
          memref<5x19xf32, strided<[80, 2], offset: 41>>
      %expected_bits = arith.bitcast %expected : f32 to i32
      %actual_bits = arith.bitcast %actual : f32 to i32
      %wrong = arith.cmpi ne, %expected_bits, %actual_bits : i32
      %sum = arith.addf %x, %y : f32
      %difference = arith.subf %sum, %initial : f32
      %expected_f32 = arith.mulf %difference, %x : f32
      %actual_f32 = memref.load %fc[%i, %j] : memref<5x19xf32>
      %want = arith.bitcast %expected_f32 : f32 to i32
      %got = arith.bitcast %actual_f32 : f32 to i32
      %wrong_f32 = arith.cmpi ne, %want, %got : i32
      %either = arith.ori %wrong, %wrong_f32 : i1
      %failed = arith.ori %bad_cols, %either : i1
      scf.yield %failed : i1
    }
    scf.yield %row_bad : i1
  }

  // A padded tile must never overwrite the holes or the guard rows/columns of
  // the output subview.
  %guard_bad = scf.for %i = %i0 to %i12 step %i1
      iter_args(%bad_rows = %bad) -> (i1) {
    %iv = arith.index_cast %i : index to i32
    %row_parity = arith.andi %iv, %one : i32
    %odd_row = arith.cmpi eq, %row_parity, %one : i32
    %row_in_bounds = arith.cmpi ult, %i, %i10 : index
    %used_row = arith.andi %odd_row, %row_in_bounds : i1
    %row_bad = scf.for %j = %i0 to %i40 step %i1
        iter_args(%bad_cols = %bad_rows) -> (i1) {
      %jv = arith.index_cast %j : index to i32
      %col_parity = arith.andi %jv, %one : i32
      %odd_col = arith.cmpi eq, %col_parity, %one : i32
      %col_in_bounds = arith.cmpi ult, %j, %i38 : index
      %used_col = arith.andi %odd_col, %col_in_bounds : i1
      %used = arith.andi %used_row, %used_col : i1
      %bad_guard = scf.if %used -> (i1) {
        scf.yield %false : i1
      } else {
        %v = memref.load %out_storage[%i, %j] : memref<12x40xf32>
        %wrong = arith.cmpf une, %v, %sentinel : f32
        scf.yield %wrong : i1
      }
      %failed = arith.ori %bad_cols, %bad_guard : i1
      scf.yield %failed : i1
    }
    scf.yield %row_bad : i1
  }
  %narrow_bad = func.call @check_narrow() : () -> i1
  %minmax_bad = func.call @check_minmax() : () -> i1
  %layout_bad = func.call @check_rank_layout() : () -> i1
  %numerics_bad = arith.ori %narrow_bad, %minmax_bad : i1
  %other_bad = arith.ori %guard_bad, %layout_bad : i1
  %failed = arith.ori %numerics_bad, %other_bad : i1
  %code = arith.extui %failed : i1 to i32
  return %code : i32
}

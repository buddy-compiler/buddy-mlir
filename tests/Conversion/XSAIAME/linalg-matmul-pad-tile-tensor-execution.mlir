// RUN: buddy-opt %s -linalg-tensor-matmul-pad-tile -canonicalize -cse -one-shot-bufferize="bufferize-function-boundaries" -canonicalize -cse -convert-linalg-to-loops -buffer-deallocation-pipeline -expand-strided-metadata -lower-affine -convert-scf-to-cf -convert-cf-to-llvm -convert-func-to-llvm -finalize-memref-to-llvm -convert-arith-to-llvm -reconcile-unrealized-casts | mlir-runner -O2 -e main -entry-point-result=i64 -shared-libs=%mlir_runner_utils_dir/libmlir_c_runner_utils%shlibext | FileCheck %s

// Execute the tensor route, including buffer ownership/deallocation. Inputs
// contain negative i8 values to distinguish signed from unsigned widening.
// Compare every output against an independent scalar formula and also consume
// the original C after matmul, so an accidental in-place tensor mutation fails.
// CHECK: {{^0$}}
func.func @check(%m: index, %n: index, %k: index, %unsigned: i1) -> i64 {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %five = arith.constant 5 : index
  %seven = arith.constant 7 : index
  %eleven = arith.constant 11 : index
  %thirteen = arith.constant 13 : index
  %zero64 = arith.constant 0 : i64
  %a = tensor.generate %m, %k {
  ^bb0(%i: index, %kk: index):
    %ai = arith.remui %i, %thirteen : index
    %ak = arith.remui %kk, %seven : index
    %av = arith.subi %ai, %ak : index
    %a8 = arith.index_cast %av : index to i8
    tensor.yield %a8 : i8
  } : tensor<?x?xi8>
  %b = tensor.generate %k, %n {
  ^bb0(%kk: index, %j: index):
    %bk = arith.remui %kk, %eleven : index
    %bj = arith.remui %j, %five : index
    %bv = arith.subi %bk, %bj : index
    %b8 = arith.index_cast %bv : index to i8
    tensor.yield %b8 : i8
  } : tensor<?x?xi8>
  %c = tensor.generate %m, %n {
  ^bb0(%i: index, %j: index):
    %initial = arith.subi %i, %j : index
    %initial32 = arith.index_cast %initial : index to i32
    tensor.yield %initial32 : i32
  } : tensor<?x?xi32>
  %result = scf.if %unsigned -> tensor<?x?xi32> {
    %r = linalg.matmul {cast = #linalg.type_fn<cast_unsigned>}
        ins(%a, %b : tensor<?x?xi8>, tensor<?x?xi8>)
        outs(%c : tensor<?x?xi32>) -> tensor<?x?xi32>
    scf.yield %r : tensor<?x?xi32>
  } else {
    %r = linalg.matmul ins(%a, %b : tensor<?x?xi8>, tensor<?x?xi8>)
                       outs(%c : tensor<?x?xi32>) -> tensor<?x?xi32>
    scf.yield %r : tensor<?x?xi32>
  }
  %errors = scf.for %i = %zero to %m step %one
      iter_args(%ei = %zero64) -> i64 {
    %rowerrors = scf.for %j = %zero to %n step %one
        iter_args(%ej = %ei) -> i64 {
      %initial = arith.subi %i, %j : index
      %initial32 = arith.index_cast %initial : index to i32
      %expected = scf.for %kk = %zero to %k step %one
          iter_args(%acc = %initial32) -> i32 {
        %ai = arith.remui %i, %thirteen : index
        %ak = arith.remui %kk, %seven : index
        %av = arith.subi %ai, %ak : index
        %a8 = arith.index_cast %av : index to i8
        %bk = arith.remui %kk, %eleven : index
        %bj = arith.remui %j, %five : index
        %bv = arith.subi %bk, %bj : index
        %b8 = arith.index_cast %bv : index to i8
        %as = arith.extsi %a8 : i8 to i32
        %au = arith.extui %a8 : i8 to i32
        %bs = arith.extsi %b8 : i8 to i32
        %bu = arith.extui %b8 : i8 to i32
        %a32 = arith.select %unsigned, %au, %as : i32
        %b32 = arith.select %unsigned, %bu, %bs : i32
        %product = arith.muli %a32, %b32 : i32
        %next = arith.addi %acc, %product : i32
        scf.yield %next : i32
      }
      %actual = tensor.extract %result[%i, %j] : tensor<?x?xi32>
      %original = tensor.extract %c[%i, %j] : tensor<?x?xi32>
      %bad_result = arith.cmpi ne, %actual, %expected : i32
      %bad_original = arith.cmpi ne, %original, %initial32 : i32
      %bad = arith.ori %bad_result, %bad_original : i1
      %bad64 = arith.extui %bad : i1 to i64
      %sum = arith.addi %ej, %bad64 : i64
      scf.yield %sum : i64
    }
    scf.yield %rowerrors : i64
  }
  return %errors : i64
}

func.func @main() -> i64 {
  %false = arith.constant false
  %true = arith.constant true
  %c0 = arith.constant 0 : index
  %c3 = arith.constant 3 : index
  %c5 = arith.constant 5 : index
  %c7 = arith.constant 7 : index
  %c64 = arith.constant 64 : index
  %c65 = arith.constant 65 : index
  %c128 = arith.constant 128 : index
  %c129 = arith.constant 129 : index
  %c257 = arith.constant 257 : index
  %small = func.call @check(%c3, %c7, %c5, %false)
      : (index, index, index, i1) -> i64
  %exact = func.call @check(%c128, %c128, %c64, %false)
      : (index, index, index, i1) -> i64
  %tails = func.call @check(%c129, %c257, %c65, %false)
      : (index, index, index, i1) -> i64
  %empty_m = func.call @check(%c0, %c7, %c5, %false)
      : (index, index, index, i1) -> i64
  %empty_n = func.call @check(%c3, %c0, %c5, %false)
      : (index, index, index, i1) -> i64
  %empty_k = func.call @check(%c3, %c7, %c0, %false)
      : (index, index, index, i1) -> i64
  %unsigned = func.call @check(%c3, %c7, %c5, %true)
      : (index, index, index, i1) -> i64

  // mma has no F32 inputs, so F32 K17 stays whole Linalg. Each +1 at 2^24
  // rounds away; the last +2 survives. Resetting C or summing products
  // separately before adding C changes the answer.
  %c16 = arith.constant 16 : index
  %two = arith.constant 2.0 : f32
  %fa_ones = arith.constant dense<1.0> : tensor<1x17xf32>
  %fa = tensor.insert %two into %fa_ones[%c0, %c16] : tensor<1x17xf32>
  %fb = arith.constant dense<1.0> : tensor<17x1xf32>
  %fc = arith.constant dense<16777216.0> : tensor<1x1xf32>
  %fs = linalg.matmul ins(%fa, %fb : tensor<1x17xf32>, tensor<17x1xf32>)
      outs(%fc : tensor<1x1xf32>) -> tensor<1x1xf32>
  %fad = tensor.cast %fa : tensor<1x17xf32> to tensor<?x?xf32>
  %fbd = tensor.cast %fb : tensor<17x1xf32> to tensor<?x?xf32>
  %fcd = tensor.cast %fc : tensor<1x1xf32> to tensor<?x?xf32>
  %fd = linalg.matmul ins(%fad, %fbd : tensor<?x?xf32>, tensor<?x?xf32>)
      outs(%fcd : tensor<?x?xf32>) -> tensor<?x?xf32>
  %static_value = tensor.extract %fs[%c0, %c0] : tensor<1x1xf32>
  %dynamic_value = tensor.extract %fd[%c0, %c0] : tensor<?x?xf32>
  %expected_float = arith.constant 16777218.0 : f32
  %static_bad = arith.cmpf une, %static_value, %expected_float : f32
  %dynamic_bad = arith.cmpf une, %dynamic_value, %expected_float : f32
  %static_errors = arith.extui %static_bad : i1 to i64
  %dynamic_errors = arith.extui %dynamic_bad : i1 to i64
  %e0 = arith.addi %small, %exact : i64
  %e1 = arith.addi %e0, %tails : i64
  %e2 = arith.addi %e1, %empty_m : i64
  %e3 = arith.addi %e2, %empty_n : i64
  %e4 = arith.addi %e3, %empty_k : i64
  %e5 = arith.addi %e4, %unsigned : i64
  %e6 = arith.addi %e5, %static_errors : i64
  %e7 = arith.addi %e6, %dynamic_errors : i64

  // Static FP16 K33 executes a complete K32 tile and its K1 tail zero-padded
  // to a complete tile. Distinct last operands and C=5 catch a dropped tail or
  // a reset accumulator: 32 * 1 * 2 + 4 * 3 + 5 = 81.
  %c32 = arith.constant 32 : index
  %h3 = arith.constant 3.0 : f16
  %h4 = arith.constant 4.0 : f16
  %ha_ones = arith.constant dense<1.0> : tensor<1x33xf16>
  %ha = tensor.insert %h4 into %ha_ones[%c0, %c32] : tensor<1x33xf16>
  %hb_twos = arith.constant dense<2.0> : tensor<33x1xf16>
  %hb = tensor.insert %h3 into %hb_twos[%c32, %c0] : tensor<33x1xf16>
  %hc = arith.constant dense<5.0> : tensor<1x1xf32>
  %hs = linalg.matmul ins(%ha, %hb : tensor<1x33xf16>, tensor<33x1xf16>)
      outs(%hc : tensor<1x1xf32>) -> tensor<1x1xf32>
  %half_value = tensor.extract %hs[%c0, %c0] : tensor<1x1xf32>
  %expected_half = arith.constant 81.0 : f32
  %half_bad = arith.cmpf une, %half_value, %expected_half : f32
  %half_errors = arith.extui %half_bad : i1 to i64
  %e8 = arith.addi %e7, %half_errors : i64
  return %e8 : i64
}

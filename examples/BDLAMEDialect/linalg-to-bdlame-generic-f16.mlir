// RUN: buddy-opt %s --lower-linalg-to-bdlame='allow-fp-reassoc=true' | \
// RUN:   FileCheck %s --implicit-check-not=linalg.generic
// RUN: buddy-opt %s --lower-linalg-to-bdlame='allow-fp-reassoc=true' \
// RUN:   --lower-bdlame \
// RUN:   --convert-linalg-to-loops --convert-scf-to-cf --convert-to-llvm \
// RUN:   | buddy-translate --buddy-to-llvmir -o %t.ll
// RUN: buddy-llc %t.ll -mtriple=riscv64 -mattr=+m,+f,+xbdlame \
// RUN:   -target-abi=lp64 -verify-machineinstrs -filetype=obj -o %t.o
// RUN: llvm-objdump -d --mattr=+xbdlame %t.o | FileCheck %s --check-prefix=OBJ

// FP16 matrix multiplication expressed as a generic contraction.
memref.global "private" constant @input_a : memref<2x3xf16> = dense<1.0>
memref.global "private" constant @input_b : memref<3x2xf16> =
    dense<[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]>

llvm.mlir.global private constant @row_format("%d %d\0A\00")
llvm.func @printf(!llvm.ptr, ...) -> i32

func.func @main() -> i32 {
  %input_a = memref.get_global @input_a : memref<2x3xf16>
  %input_b = memref.get_global @input_b : memref<3x2xf16>
  %output = memref.alloca() : memref<2x2xf32>
  %a, %b, %c = memref.distinct_objects %input_a, %input_b, %output :
      memref<2x3xf16>, memref<3x2xf16>, memref<2x2xf32>
  %zero = arith.constant 0.0 : f32
  %i0 = arith.constant 0 : index
  %i1 = arith.constant 1 : index
  %i2 = arith.constant 2 : index

  linalg.fill ins(%zero : f32) outs(%c : memref<2x2xf32>)
  linalg.generic {
    indexing_maps = [affine_map<(m, n, k) -> (m, k)>,
                     affine_map<(m, n, k) -> (k, n)>,
                     affine_map<(m, n, k) -> (m, n)>],
    iterator_types = ["parallel", "parallel", "reduction"]
  } ins(%a, %b : memref<2x3xf16>, memref<3x2xf16>)
    outs(%c : memref<2x2xf32>) {
  ^bb0(%av: f16, %bv: f16, %cv: f32):
    %lhs = arith.extf %av : f16 to f32
    %rhs = arith.extf %bv : f16 to f32
    %product = arith.mulf %lhs, %rhs : f32
    %sum = arith.addf %cv, %product : f32
    linalg.yield %sum : f32
  }

  // This demo has integral results. Check each row can be printed exactly
  // using the integer-only UART runtime.
  %min = arith.constant -2147483648.0 : f32
  %max = arith.constant 2147483648.0 : f32
  %false = arith.constant false
  %true = arith.constant true
  %format = llvm.mlir.addressof @row_format : !llvm.ptr
  %failed = scf.for %row = %i0 to %i2 step %i1
      iter_args(%error = %false) -> (i1) {
    %c0 = memref.load %c[%row, %i0] : memref<2x2xf32>
    %c1 = memref.load %c[%row, %i1] : memref<2x2xf32>
    %lo0 = arith.cmpf oge, %c0, %min : f32
    %hi0 = arith.cmpf olt, %c0, %max : f32
    %lo1 = arith.cmpf oge, %c1, %min : f32
    %hi1 = arith.cmpf olt, %c1, %max : f32
    %range0 = arith.andi %lo0, %hi0 : i1
    %range1 = arith.andi %lo1, %hi1 : i1
    %in_range = arith.andi %range0, %range1 : i1
    %bad_row = scf.if %in_range -> (i1) {
      %v0 = arith.fptosi %c0 : f32 to i32
      %v1 = arith.fptosi %c1 : f32 to i32
      %f0 = arith.sitofp %v0 : i32 to f32
      %f1 = arith.sitofp %v1 : i32 to f32
      %exact0 = arith.cmpf oeq, %f0, %c0 : f32
      %exact1 = arith.cmpf oeq, %f1, %c1 : f32
      %exact = arith.andi %exact0, %exact1 : i1
      scf.if %exact {
        %printed = llvm.call @printf(%format, %v0, %v1)
            vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32, i32) -> i32
      }
      %inexact = arith.xori %exact, %true : i1
      scf.yield %inexact : i1
    } else {
      scf.yield %true : i1
    }
    %next = arith.ori %error, %bad_row : i1
    scf.yield %next : i1
  }
  %status = arith.extui %failed : i1 to i32
  func.return %status : i32
}

// Expected output:
// 9 12
// 9 12

// CHECK-LABEL: func.func @main()
// CHECK: arith.constant 339214608 : i32
// CHECK: arith.constant 540541216 : i32
// CHECK: bdlame.mls.st.c
// CHECK: bdlame.mmulacc.2d
// CHECK: bdlame.mss.st.c
// OBJ-LABEL: <main>:
// OBJ: mls.st
// OBJ: mmulacc.2d
// OBJ: mss.st

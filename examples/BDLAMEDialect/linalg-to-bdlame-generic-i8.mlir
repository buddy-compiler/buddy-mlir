// RUN: buddy-opt %s --lower-linalg-to-bdlame | FileCheck %s \
// RUN:   --implicit-check-not=linalg.generic
// RUN: buddy-opt %s --lower-linalg-to-bdlame --lower-bdlame \
// RUN:   --convert-linalg-to-loops --convert-scf-to-cf --convert-to-llvm \
// RUN:   | buddy-translate --buddy-to-llvmir -o %t.ll
// RUN: buddy-llc %t.ll -mtriple=riscv64 -mattr=+m,+xbdlame \
// RUN:   -verify-machineinstrs -filetype=obj -o %t.o
// RUN: llvm-objdump -d --mattr=+xbdlame %t.o | FileCheck %s --check-prefix=OBJ

// Signed i8 matrix multiplication expressed as a generic contraction.
memref.global "private" constant @input_a : memref<2x3xi8> = dense<1>
memref.global "private" constant @input_b : memref<3x2xi8> =
    dense<[[1, 2], [3, 4], [5, 6]]>

llvm.mlir.global private constant @row_format("%d %d\0A\00")
llvm.func @printf(!llvm.ptr, ...) -> i32

func.func @main() -> i32 {
  %input_a = memref.get_global @input_a : memref<2x3xi8>
  %input_b = memref.get_global @input_b : memref<3x2xi8>
  %output = memref.alloca() : memref<2x2xi32>
  %a, %b, %c = memref.distinct_objects %input_a, %input_b, %output :
      memref<2x3xi8>, memref<3x2xi8>, memref<2x2xi32>
  %zero = arith.constant 0 : i32
  %i0 = arith.constant 0 : index
  %i1 = arith.constant 1 : index
  %i2 = arith.constant 2 : index

  linalg.fill ins(%zero : i32) outs(%c : memref<2x2xi32>)
  linalg.generic {
    indexing_maps = [affine_map<(m, n, k) -> (m, k)>,
                     affine_map<(m, n, k) -> (k, n)>,
                     affine_map<(m, n, k) -> (m, n)>],
    iterator_types = ["parallel", "parallel", "reduction"]
  } ins(%a, %b : memref<2x3xi8>, memref<3x2xi8>)
    outs(%c : memref<2x2xi32>) {
  ^bb0(%av: i8, %bv: i8, %cv: i32):
    %lhs = arith.extsi %av : i8 to i32
    %rhs = arith.extsi %bv : i8 to i32
    %product = arith.muli %lhs, %rhs : i32
    %sum = arith.addi %cv, %product : i32
    linalg.yield %sum : i32
  }

  %format = llvm.mlir.addressof @row_format : !llvm.ptr
  scf.for %row = %i0 to %i2 step %i1 {
    %c0 = memref.load %c[%row, %i0] : memref<2x2xi32>
    %c1 = memref.load %c[%row, %i1] : memref<2x2xi32>
    %printed = llvm.call @printf(%format, %c0, %c1)
        vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32, i32) -> i32
  }
  func.return %zero : i32
}

// Expected output:
// 9 12
// 9 12

// CHECK-LABEL: func.func @main()
// CHECK: bdlame.mls.st.c
// CHECK: bdlame.mmulacc.2d
// CHECK: bdlame.mss.st.c
// OBJ-LABEL: <main>:
// OBJ: mls.st
// OBJ: mmulacc.2d
// OBJ: mss.st

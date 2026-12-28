// RUN: buddy-opt %s --lower-linalg-to-ame='target=gem5' | FileCheck %s
// RUN: buddy-opt %s --lower-linalg-to-ame='target=gem5' --lower-ame \
// RUN:   --convert-linalg-to-loops --lower-affine --convert-scf-to-cf \
// RUN:   --expand-strided-metadata --lower-affine --convert-cf-to-llvm \
// RUN:   --convert-arith-to-llvm --convert-func-to-llvm \
// RUN:   --finalize-memref-to-llvm --reconcile-unrealized-casts | \
// RUN:   buddy-translate --buddy-to-llvmir | \
// RUN:   buddy-llc -mtriple=riscv64 -target-abi=lp64 \
// RUN:   -mattr=+m,+f,+zfhmin,+xame,+xame-gem5 -verify-machineinstrs -o - | \
// RUN:   FileCheck %s --check-prefix=ASM

// CHECK-LABEL: func.func @main()
// CHECK: ame.acquire
// CHECK: ame.asettyp
// CHECK: ame.mmulacc.2d
// CHECK: ame.mss.rm
// CHECK: ame.release
// CHECK: call @print_C_f32

// ASM-LABEL: main:
// ASM: ame.acquire
// ASM: mmulacc.2d
// ASM: ame.release

// FP16 matrix multiplication with FP32 accumulation on the 4x4 gem5 profile.
// The eight K elements per output cover a complete packed reduction block.
// A contains 1 through 32 in row-major order. B is filled with 0.5 and C
// starts at 0.25. All intermediate and expected values are exact in FP32.
// Exit codes are 0 for a match, 1 for a mismatch, and 4 for a print failure.

module {
  memref.global "private" constant @input_a : memref<4x8xf16> = dense<[
    [ 1.0,  2.0,  3.0,  4.0,  5.0,  6.0,  7.0,  8.0],
    [ 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
    [17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0],
    [25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0]]>
  memref.global "private" constant @expected : memref<4xf32> =
      dense<[18.25, 50.25, 82.25, 114.25]>

  func.func private @print_C_f32(!llvm.ptr, i64, i64) -> i32

  func.func @main() -> i32 {
    %a = memref.alloca() alignment = 64 : memref<4x8xf16>
    %b = memref.alloca() alignment = 64 : memref<8x4xf16>
    %c = memref.alloca() alignment = 64 : memref<4x4xf32>
    %input_a = memref.get_global @input_a : memref<4x8xf16>
    %expected = memref.get_global @expected : memref<4xf32>
    %i0 = arith.constant 0 : index
    %i1 = arith.constant 1 : index
    %i4 = arith.constant 4 : index
    %i8 = arith.constant 8 : index
    %size = arith.constant 4 : i64
    %half = arith.constant 0.5 : f16
    %initial = arith.constant 0.25 : f32
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %print_failure = arith.constant 4 : i32
    %false = arith.constant false

    scf.for %row = %i0 to %i4 step %i1 {
      scf.for %k = %i0 to %i8 step %i1 {
        %value = memref.load %input_a[%row, %k] : memref<4x8xf16>
        memref.store %value, %a[%row, %k] : memref<4x8xf16>
      }
      scf.for %col = %i0 to %i4 step %i1 {
        memref.store %initial, %c[%row, %col] : memref<4x4xf32>
      }
    }
    scf.for %k = %i0 to %i8 step %i1 {
      scf.for %col = %i0 to %i4 step %i1 {
        memref.store %half, %b[%k, %col] : memref<8x4xf16>
      }
    }

    linalg.matmul ins(%a, %b : memref<4x8xf16>, memref<8x4xf16>)
                  outs(%c : memref<4x4xf32>)

    %address = memref.extract_aligned_pointer_as_index %c :
        memref<4x4xf32> -> index
    %address_i64 = arith.index_cast %address : index to i64
    %ptr = llvm.inttoptr %address_i64 : i64 to !llvm.ptr
    %print_status = func.call @print_C_f32(%ptr, %size, %size) :
        (!llvm.ptr, i64, i64) -> i32

    %bad = scf.for %row = %i0 to %i4 step %i1
        iter_args(%bad_rows = %false) -> (i1) {
      %row_expected = memref.load %expected[%row] : memref<4xf32>
      %bad_row = scf.for %col = %i0 to %i4 step %i1
          iter_args(%bad_elements = %bad_rows) -> (i1) {
        %actual = memref.load %c[%row, %col] : memref<4x4xf32>
        %different = arith.cmpf une, %actual, %row_expected : f32
        %next_bad = arith.ori %bad_elements, %different : i1
        scf.yield %next_bad : i1
      }
      scf.yield %bad_row : i1
    }
    %numerical_status = arith.select %bad, %one, %zero : i32
    %print_failed = arith.cmpi ne, %print_status, %zero : i32
    %exit_code = arith.select %print_failed, %print_failure,
        %numerical_status : i32
    func.return %exit_code : i32
  }
}

// Expected C, printed one row per line.
//  18.25  18.25  18.25  18.25
//  50.25  50.25  50.25  50.25
//  82.25  82.25  82.25  82.25
// 114.25 114.25 114.25 114.25

// RUN: buddy-opt %s --lower-linalg-to-ame='target=gem5' | FileCheck %s
// RUN: buddy-opt %s --lower-linalg-to-ame='target=gem5' --lower-ame \
// RUN:   --convert-linalg-to-loops --lower-affine --convert-scf-to-cf \
// RUN:   --expand-strided-metadata --lower-affine --convert-cf-to-llvm \
// RUN:   --convert-arith-to-llvm --convert-func-to-llvm \
// RUN:   --finalize-memref-to-llvm --reconcile-unrealized-casts | \
// RUN:   buddy-translate --buddy-to-llvmir | \
// RUN:   buddy-llc -mtriple=riscv64 -target-abi=lp64 \
// RUN:   -mattr=+m,+f,+xame,+xame-gem5 -verify-machineinstrs -o - | \
// RUN:   FileCheck %s --check-prefix=ASM

// Multiply two BF16 buffers in FP32, as in Issue #1123. A contains 1
// through 32 in row-major order, B contains -0.25, and C starts at zero.
// Each 4x8 input covers both 4x4 squares in a packed AME matrix register.
// Exit: 0 = exact match; 1 = mismatch; 4 = print failure.

#id = affine_map<(i, j) -> (i, j)>

// CHECK-LABEL: func.func @main()
// CHECK-NOT: linalg.generic
// CHECK: ame.acquire
// CHECK-COUNT-4: ame.munpack.ew.x
// CHECK-COUNT-2: ame.mmul.ew
// CHECK-COUNT-2: ame.mss.rm
// CHECK: ame.release
// CHECK-NOT: linalg.generic
// CHECK: call @print_C_f32

// ASM-LABEL: main:
// ASM: ame.acquire
// ASM-COUNT-4: munpack.ew.x
// ASM-COUNT-2: mmul.ew
// ASM: ame.release

module {
  memref.global "private" constant @input_a : memref<4x8xbf16> = dense<[
      [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
      [9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
      [17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0],
      [25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0]]>
  memref.global "private" constant @input_b : memref<4x8xbf16> = dense<-0.25>

  func.func private @print_C_f32(!llvm.ptr, i64, i64) -> i32

  func.func @main() -> i32 {
    %a = memref.get_global @input_a : memref<4x8xbf16>
    %b = memref.get_global @input_b : memref<4x8xbf16>
    %c = memref.alloca() alignment = 64 : memref<4x8xf32>
    %i0 = arith.constant 0 : index
    %i1 = arith.constant 1 : index
    %i4 = arith.constant 4 : index
    %i8 = arith.constant 8 : index
    %rows = arith.constant 4 : i64
    %cols = arith.constant 8 : i64
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %print_failure = arith.constant 4 : i32
    %zero_f = arith.constant 0.0 : f32
    %scale = arith.constant -0.25 : f32
    %false = arith.constant false

    scf.for %i = %i0 to %i4 step %i1 {
      scf.for %j = %i0 to %i8 step %i1 {
        memref.store %zero_f, %c[%i, %j] : memref<4x8xf32>
      }
    }

    linalg.generic {indexing_maps = [#id, #id, #id],
                    iterator_types = ["parallel", "parallel"]}
        ins(%a, %b : memref<4x8xbf16>, memref<4x8xbf16>)
        outs(%c : memref<4x8xf32>) {
    ^bb0(%x: bf16, %y: bf16, %old: f32):
      %xf = arith.extf %x : bf16 to f32
      %yf = arith.extf %y : bf16 to f32
      %product = arith.mulf %xf, %yf : f32
      linalg.yield %product : f32
    }

    %address = memref.extract_aligned_pointer_as_index %c
        : memref<4x8xf32> -> index
    %integer = arith.index_cast %address : index to i64
    %ptr = llvm.inttoptr %integer : i64 to !llvm.ptr
    %printed = func.call @print_C_f32(%ptr, %rows, %cols)
        : (!llvm.ptr, i64, i64) -> i32

    // Reconstruct A from its indices and check every FP32 result.
    %bad = scf.for %i = %i0 to %i4 step %i1
        iter_args(%bad_rows = %false) -> (i1) {
      %row_base = arith.muli %i, %i8 : index
      %bad_row = scf.for %j = %i0 to %i8 step %i1
          iter_args(%bad_elements = %bad_rows) -> (i1) {
        %index = arith.addi %row_base, %j : index
        %value = arith.addi %index, %i1 : index
        %iv = arith.index_cast %value : index to i32
        %fv = arith.sitofp %iv : i32 to f32
        %expected = arith.mulf %fv, %scale : f32
        %actual = memref.load %c[%i, %j] : memref<4x8xf32>
        %mismatch = arith.cmpf une, %actual, %expected : f32
        %next = arith.ori %bad_elements, %mismatch : i1
        scf.yield %next : i1
      }
      scf.yield %bad_row : i1
    }
    %numerical_status = arith.select %bad, %one, %zero : i32
    %print_failed = arith.cmpi ne, %printed, %zero : i32
    %exit_code = arith.select %print_failed, %print_failure,
        %numerical_status : i32
    return %exit_code : i32
  }
}

// Expected C:
// -0.25 -0.50 -0.75 -1.00 -1.25 -1.50 -1.75 -2.00
// -2.25 -2.50 -2.75 -3.00 -3.25 -3.50 -3.75 -4.00
// -4.25 -4.50 -4.75 -5.00 -5.25 -5.50 -5.75 -6.00
// -6.25 -6.50 -6.75 -7.00 -7.25 -7.50 -7.75 -8.00

// RUN: buddy-opt %s --lower-bdlame --convert-scf-to-cf --convert-to-llvm \
// RUN:   | buddy-translate --buddy-to-llvmir -o %t.ll
// RUN: FileCheck %s --check-prefix=LLVM < %t.ll
// RUN: buddy-llc %t.ll -mtriple=riscv64 -mattr=+xbdlame \
// RUN:   -verify-machineinstrs -filetype=obj -o %t.o
// RUN: llvm-objdump -d --mattr=+xbdlame %t.o | FileCheck %s --check-prefix=OBJ
// RUN: buddy-llc %t.ll -mtriple=riscv32 -mattr=+xbdlame \
// RUN:   -verify-machineinstrs -filetype=obj -o %t.rv32.o
// RUN: llvm-objdump -d --mattr=+xbdlame %t.rv32.o \
// RUN:   | FileCheck %s --check-prefix=OBJ

// Ztt v0.7 §3.4.2: 2x3 times 3x2, signed i8 to i32, in normal group mode.
// Pad each physical row to 32 bytes for RA-mini, and pack B as B^T.

!m = !llvm.target<"riscv.bdlame.matrix">
!acc = !llvm.target<"riscv.bdlame.acc">
!md = !llvm.target<"riscv.bdlame.md">
!ad = !llvm.target<"riscv.bdlame.ad">

memref.global "private" constant @input_a : memref<2x3xi8> =
    dense<1>
memref.global "private" constant @input_b : memref<3x2xi8> =
    dense<[[1, 2], [3, 4], [5, 6]]>

llvm.mlir.global private constant @row_format("%d %d\0A\00")
llvm.func @printf(!llvm.ptr, ...) -> i32

func.func @bdlame_matmul(%a: !llvm.ptr, %bt: !llvm.ptr, %c: !llvm.ptr) {
  %two = arith.constant 2 : i64
  %three = arith.constant 3 : i64
  %row_stride_bytes = arith.constant 32 : i64
  %sint8 = arith.constant 0x40000008 : i32
  %sint32_mba = arith.constant 0x40080020 : i32

  llvm.fence seq_cst
  %m_size = bdlame.msettilem %two : (i64) -> i64
  %k_size = bdlame.msettilek %three : (i64) -> i64
  %n_size = bdlame.msettilen %two : (i64) -> i64
  %a_desc = bdlame.msettyp %sint8 : (i32) -> !md
  %b_desc = bdlame.msettyp %sint8 : (i32) -> !md
  %c_desc = bdlame.asettyp %sint32_mba : (i32) -> !ad

  %lhs = bdlame.mls.st.a %a, %row_stride_bytes : (!llvm.ptr, i64) -> !m
  %rhs = bdlame.mls.st.b %bt, %row_stride_bytes : (!llvm.ptr, i64) -> !m
  %result = bdlame.mmul.2d %lhs, %rhs : (!m, !m) -> !acc
  bdlame.mss.st.c %result, %c, %row_stride_bytes : (!acc, !llvm.ptr, i64) -> ()
  llvm.fence seq_cst

  // Keep both Md values live through the calculation so the compiler assigns
  // distinct descriptors. Check their pairing with M in the emitted object.
  %a_bits = bdlame.mgettyp %a_desc : (!md) -> i32
  %b_bits = bdlame.mgettyp %b_desc : (!md) -> i32
  func.return
}

func.func @main() -> i32 {
  // The runtime places the stack in SPM. Each buffer holds two 32-byte rows.
  %a = memref.alloca() alignment = 64 : memref<64xi8>
  %bt = memref.alloca() alignment = 64 : memref<64xi8>
  %c = memref.alloca() alignment = 64 : memref<16xi32>
  %input_a = memref.get_global @input_a : memref<2x3xi8>
  %input_b = memref.get_global @input_b : memref<3x2xi8>
  %i0 = arith.constant 0 : index
  %i1 = arith.constant 1 : index
  %i2 = arith.constant 2 : index
  %i3 = arith.constant 3 : index
  %input_row_stride = arith.constant 32 : index
  %output_row_stride = arith.constant 8 : index
  %i16 = arith.constant 16 : index
  %i64 = arith.constant 64 : index
  %zero_i8 = arith.constant 0 : i8
  %zero = arith.constant 0 : i32

  // Clear the input padding and initialize C to zero.
  scf.for %i = %i0 to %i64 step %i1 {
    memref.store %zero_i8, %a[%i] : memref<64xi8>
    memref.store %zero_i8, %bt[%i] : memref<64xi8>
  }
  scf.for %i = %i0 to %i16 step %i1 {
    memref.store %zero, %c[%i] : memref<16xi32>
  }

  // Pack A by row and B by column for the hardware's A and B load roles.
  scf.for %row = %i0 to %i2 step %i1 {
    %offset = arith.muli %row, %input_row_stride : index
    scf.for %k = %i0 to %i3 step %i1 {
      %i = arith.addi %offset, %k : index
      %av = memref.load %input_a[%row, %k] : memref<2x3xi8>
      %bv = memref.load %input_b[%k, %row] : memref<3x2xi8>
      memref.store %av, %a[%i] : memref<64xi8>
      memref.store %bv, %bt[%i] : memref<64xi8>
    }
  }

  %a_address = memref.extract_aligned_pointer_as_index %a
      : memref<64xi8> -> index
  %bt_address = memref.extract_aligned_pointer_as_index %bt
      : memref<64xi8> -> index
  %c_address = memref.extract_aligned_pointer_as_index %c
      : memref<16xi32> -> index
  %a_integer = arith.index_cast %a_address : index to i64
  %bt_integer = arith.index_cast %bt_address : index to i64
  %c_integer = arith.index_cast %c_address : index to i64
  %a_ptr = llvm.inttoptr %a_integer : i64 to !llvm.ptr
  %bt_ptr = llvm.inttoptr %bt_integer : i64 to !llvm.ptr
  %c_ptr = llvm.inttoptr %c_integer : i64 to !llvm.ptr
  func.call @bdlame_matmul(%a_ptr, %bt_ptr, %c_ptr)
      : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()

  %format = llvm.mlir.addressof @row_format : !llvm.ptr
  scf.for %row = %i0 to %i2 step %i1 {
    %left = arith.muli %row, %output_row_stride : index
    %right = arith.addi %left, %i1 : index
    %c0 = memref.load %c[%left] : memref<16xi32>
    %c1 = memref.load %c[%right] : memref<16xi32>
    %printed = llvm.call @printf(%format, %c0, %c1)
        vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32, i32) -> i32
  }
  func.return %zero : i32
}

// LLVM-LABEL: define i32 @main()
// LLVM-COUNT-3: alloca {{.*}}, align 64
// LLVM: store i8
// LLVM: store i32 0,
// LLVM: call void @bdlame_matmul(
// LLVM: %[[C0:[0-9]+]] = load i32
// LLVM: %[[C1:[0-9]+]] = load i32
// LLVM: call i32 (ptr, ...) @printf(ptr @row_format, i32 %[[C0]], i32 %[[C1]])
// LLVM: ret i32 0

// OBJ-LABEL: <bdlame_matmul>:
// OBJ: fence rw, rw
// OBJ: msettilem
// OBJ: msettilek
// OBJ: msettilen
// OBJ: msettyp m[[L:[0-7]]],
// OBJ: msettyp m[[R:[0-7]]],
// OBJ: asettyp ad[[D:[0-7]]],
// OBJ: mls.st m[[L]], (a0), {{[a-z0-9]+}}, A
// OBJ: mls.st m[[R]], (a1), {{[a-z0-9]+}}, B
// OBJ: mmul.2d acc[[D]], m[[L]], m[[R]]
// OBJ: mss.st acc[[D]], (a2), {{[a-z0-9]+}}, C
// OBJ: fence rw, rw

// RUN: buddy-opt %s --lower-ame --split-input-file --verify-diagnostics

// A missing or wrong datatype descriptor is found through control flow, calls
// and arithmetic. 0x40000020 (1073741856) describes signed 32-bit integers.
!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>

func.func @loop_without_descriptor(%ptr: !llvm.ptr, %lb: index, %ub: index,
                                   %step: index) {
  %undef = llvm.mlir.undef : !m
  %result = scf.for %i = %lb to %ub step %step iter_args(%m = %undef) -> !m {
    // expected-error @+1 {{operand #0 has no datatype descriptor}}
    %loaded = ame.mls.rm %m, %ptr : (!m, !llvm.ptr) -> !m
    scf.yield %loaded : !m
  }
  return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>

llvm.func @branch_without_descriptor(%ptr: !llvm.ptr, %cond: i1) {
  %undef = llvm.mlir.undef : !m
  %poison = llvm.mlir.poison : !m
  llvm.cond_br %cond, ^bb1(%undef : !m), ^bb1(%poison : !m)
^bb1(%m: !m):
  // expected-error @+1 {{operand #0 has no datatype descriptor}}
  ame.mss.rm %m, %ptr : (!m, !llvm.ptr) -> ()
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>

func.func @descriptor_on_one_path(%ptr: !llvm.ptr, %cond: i1) {
  %type = arith.constant 1073741856 : i64
  %undef = llvm.mlir.undef : !m
  %m = scf.if %cond -> !m {
    %typed = ame.msettyp %undef, %type : (!m, i64) -> !m
    scf.yield %typed : !m
  } else {
    scf.yield %undef : !m
  }
  // expected-warning @+1 {{may be wrong on some paths: operand #0 has no datatype descriptor}}
  %loaded = ame.mls.rm %m, %ptr : (!m, !llvm.ptr) -> !m
  return
}

// -----

// Functions are followed even when they can also be called from elsewhere.
!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>

llvm.func @load(%m: !m, %ptr: !llvm.ptr) -> !m {
  // expected-error @+1 {{operand #0 has no datatype descriptor}}
  %loaded = ame.mls.rm %m, %ptr : (!m, !llvm.ptr) -> !m
  llvm.return %loaded : !m
}

llvm.func @call_without_descriptor(%ptr: !llvm.ptr) {
  %undef = llvm.mlir.undef : !m
  %loaded = llvm.call @load(%undef, %ptr) : (!m, !llvm.ptr) -> !m
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>
!pair = !llvm.struct<(!m, !m)>

llvm.func @make_pair() -> !pair {
  %type = llvm.mlir.constant(1073741856 : i64) : i64
  %undef = llvm.mlir.undef : !m
  %typed = ame.msettyp %undef, %type : (!m, i64) -> !m
  %empty = llvm.mlir.undef : !pair
  %first = llvm.insertvalue %typed, %empty[0] : !pair
  %both = llvm.insertvalue %undef, %first[1] : !pair
  llvm.return %both : !pair
}

llvm.func @returned_without_descriptor(%ptr: !llvm.ptr) {
  %pair = llvm.call @make_pair() : () -> !pair
  %first = llvm.extractvalue %pair[0] : !pair
  %second = llvm.extractvalue %pair[1] : !pair
  ame.mss.rm %first, %ptr : (!m, !llvm.ptr) -> ()
  // expected-error @+1 {{operand #0 has no datatype descriptor}}
  ame.mss.rm %second, %ptr : (!m, !llvm.ptr) -> ()
  llvm.return
}

// -----

// Raw register transfers do not set a descriptor. mzero and mmov read one.
!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>

llvm.func @raw_load_keeps_no_descriptor(%ptr: !llvm.ptr) {
  %undef = llvm.mlir.undef : !m
  %raw = ame.mls.1r %undef, %ptr : (!m, !llvm.ptr) -> !m
  // expected-error @+1 {{operand #0 has no datatype descriptor}}
  %zeroed = ame.mzero.2d.m %raw : (!m) -> !m
  llvm.return
}

llvm.func @move_without_descriptor(%dst: !m) {
  %undef = llvm.mlir.undef : !m
  // expected-error @+1 {{operand #1 has no datatype descriptor}}
  %moved = ame.mmov.m.m %dst, %undef : (!m, !m) -> !m
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i64, 4, 4>

llvm.func @computed_descriptor(%matrix: !m) {
  %one = llvm.mlir.constant(1 : i64) : i64
  %shift = llvm.mlir.constant(30 : i64) : i64
  %size = llvm.mlir.constant(32 : i64) : i64
  %sign = llvm.shl %one, %shift : i64
  %type = llvm.or %sign, %size : i64
  // expected-error @+1 {{sets a 32-bit datatype descriptor for a type with 64-bit elements}}
  %typed = ame.msettyp %matrix, %type : (!m, i64) -> !m
  llvm.return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>

func.func private @configure(%matrix: !m, %type: i64) -> !m {
  // expected-error @+1 {{sets a zero datatype descriptor}}
  %typed = ame.msettyp %matrix, %type : (!m, i64) -> !m
  return %typed : !m
}

func.func @descriptor_argument(%matrix: !m) {
  %zero = arith.constant 0 : i64
  %typed = call @configure(%matrix, %zero) : (!m, i64) -> !m
  return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>

func.func @selected_descriptor(%matrix: !m, %cond: i1) {
  %zero = arith.constant 0 : i64
  %signed_i32 = arith.constant 1073741856 : i64
  %signed_i64 = arith.constant 1073741888 : i64
  %maybe = arith.select %cond, %signed_i32, %zero : i64
  // expected-warning @+1 {{may be wrong on some paths: sets a zero datatype descriptor}}
  %a = ame.msettyp %matrix, %maybe : (!m, i64) -> !m
  %never = arith.select %cond, %signed_i64, %zero : i64
  // expected-error @+1 {{sets a zero datatype descriptor}}
  %b = ame.msettyp %matrix, %never : (!m, i64) -> !m
  return
}

// -----

// An argument from an unknown caller may be valid, so only some paths are wrong.
!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>
!pair = !llvm.struct<(!m, !m)>

func.func @selected_external_descriptor(%matrix: !m, %type: i64, %cond: i1) {
  %zero = arith.constant 0 : i64
  %maybe = arith.select %cond, %type, %zero : i64
  // expected-warning @+1 {{may be wrong on some paths: sets a zero datatype descriptor}}
  %typed = ame.msettyp %matrix, %maybe : (!m, i64) -> !m
  return
}

func.func @selected_external_matrix(%matrix: !m, %ptr: !llvm.ptr, %cond: i1) {
  %undef = llvm.mlir.undef : !m
  %maybe = arith.select %cond, %matrix, %undef : !m
  // expected-warning @+1 {{may be wrong on some paths: operand #0 has no datatype descriptor}}
  ame.mss.rm %maybe, %ptr : (!m, !llvm.ptr) -> ()
  return
}

llvm.func @branched_external_field(%pair: !pair, %ptr: !llvm.ptr, %cond: i1) {
  %undef = llvm.mlir.undef : !m
  %second = llvm.extractvalue %pair[1] : !pair
  llvm.cond_br %cond, ^bb1(%second : !m), ^bb1(%undef : !m)
^bb1(%m: !m):
  // expected-warning @+1 {{may be wrong on some paths: operand #0 has no datatype descriptor}}
  ame.mss.rm %m, %ptr : (!m, !llvm.ptr) -> ()
  llvm.return
}

// -----

// The argument of a public caller is also unknown one call further down.
!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>

func.func private @configure(%matrix: !m, %type: i64) {
  // expected-warning @+1 {{may be wrong on some paths: sets a zero datatype descriptor}}
  %typed = ame.msettyp %matrix, %type : (!m, i64) -> !m
  return
}

func.func @forwards_argument(%matrix: !m, %type: i64) {
  call @configure(%matrix, %type) : (!m, i64) -> ()
  return
}

func.func @passes_zero(%matrix: !m) {
  %zero = arith.constant 0 : i64
  call @configure(%matrix, %zero) : (!m, i64) -> ()
  return
}

// -----

// Every visible call is wrong, whatever callers outside the module pass.
!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>

func.func @public_configure(%matrix: !m, %type: i64, %cond: i1) {
  %zero = arith.constant 0 : i64
  // expected-error @+1 {{sets a zero datatype descriptor}}
  %direct = ame.msettyp %matrix, %type : (!m, i64) -> !m
  %same = arith.select %cond, %type, %zero : i64
  // expected-error @+1 {{sets a zero datatype descriptor}}
  %selected = ame.msettyp %matrix, %same : (!m, i64) -> !m
  return
}

func.func @call_public_with_zero(%matrix: !m, %cond: i1) {
  %zero = arith.constant 0 : i64
  call @public_configure(%matrix, %zero, %cond) : (!m, i64, i1) -> ()
  return
}

// -----

!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>
!f = !llvm.target<"riscv.ztt.matrix", f32, 4, 4>
!bf = !llvm.target<"riscv.ztt.matrix", bf16, 4, 4>

func.func @descriptor_class(%m: !m, %f: !f, %bf: !bf) {
  // FP32 is 0x20300120 and FP16 is 0x14300110.
  %fp32 = arith.constant 540016928 : i64
  %fp16 = arith.constant 338690320 : i64
  %signed_i32 = arith.constant 1073741856 : i64
  %reserved = arith.constant 1073742368 : i64
  %undef = llvm.mlir.undef : i64
  // expected-error @+1 {{sets a floating-point datatype descriptor for a type with 'i32' elements}}
  %0 = ame.msettyp %m, %fp32 : (!m, i64) -> !m
  // expected-error @+1 {{sets an integer datatype descriptor for a type with 'f32' elements}}
  %1 = ame.msettyp %f, %signed_i32 : (!f, i64) -> !f
  // expected-error @+1 {{sets a datatype descriptor with a 5-bit exponent for a type with 'bf16' elements}}
  %2 = ame.msettyp %bf, %fp16 : (!bf, i64) -> !bf
  // expected-error @+1 {{sets a datatype descriptor with reserved bits}}
  %3 = ame.msettyp %m, %reserved : (!m, i64) -> !m
  // expected-error @+1 {{sets an undefined datatype descriptor}}
  %4 = ame.msettyp %m, %undef : (!m, i64) -> !m
  return
}

// -----

// The intrinsic forms get the same checks.
!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>
!m64 = !llvm.target<"riscv.ztt.matrix", i64, 4, 4>

llvm.func @intrinsic_forms(%m: !m, %m64: !m64, %ptr: !llvm.ptr) {
  %undef = llvm.mlir.undef : !m
  // expected-error @+1 {{operand #0 has no datatype descriptor}}
  %0 = "ame.intr.mls.rm"(%undef, %ptr) : (!m, !llvm.ptr) -> !m
  // expected-error @+1 {{requires the data source and destination to have the same type}}
  %1 = "ame.intr.mcolgather.ew"(%m, %m64, %m) : (!m, !m64, !m) -> !m
  // expected-error @+1 {{requires the result and destination to have the same type}}
  %2 = "ame.intr.mcolgather.ew"(%m, %m, %m) : (!m, !m, !m) -> !m64
  // expected-error @+1 {{requires the result and destination to have the same type}}
  %3 = "ame.intr.mrowgather.ew"(%m, %m, %m) : (!m, !m, !m) -> !m64
  llvm.return
}

// -----

// These inputs are valid and must not be reported.
!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>
!m8 = !llvm.target<"riscv.ztt.matrix", i8, 4, 4>
!f = !llvm.target<"riscv.ztt.matrix", f32, 4, 4>
!a = !llvm.target<"riscv.ztt.acc", i32, 4, 4>

func.func private @use(%m: !m, %ptr: !llvm.ptr) {
  ame.mss.rm %m, %ptr : (!m, !llvm.ptr) -> ()
  return
}

func.func @valid(%ptr: !llvm.ptr, %arg: !m, %type: i64, %cond: i1, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %false = arith.constant false
  %signed_i32 = arith.constant 1073741856 : i64
  %unsigned_i32 = arith.constant 32 : i64
  %undef = llvm.mlir.undef : !m
  %either = arith.select %cond, %signed_i32, %unsigned_i32 : i64
  %typed = ame.msettyp %undef, %either : (!m, i64) -> !m
  %dynamic = ame.msettyp %undef, %type : (!m, i64) -> !m
  func.call @use(%typed, %ptr) : (!m, !llvm.ptr) -> ()
  func.call @use(%dynamic, %ptr) : (!m, !llvm.ptr) -> ()
  func.call @use(%arg, %ptr) : (!m, !llvm.ptr) -> ()

  // Only the configured value can be selected.
  %known = arith.select %false, %undef, %typed : !m
  func.call @use(%known, %ptr) : (!m, !llvm.ptr) -> ()

  %last = scf.for %i = %c0 to %n step %c1 iter_args(%m = %typed) -> !m {
    %loaded = ame.mls.rm %m, %ptr : (!m, !llvm.ptr) -> !m
    scf.yield %loaded : !m
  }
  ame.mss.rm %last, %ptr : (!m, !llvm.ptr) -> ()

  // OCP E4M3 has no LLVM element type, and custom encodings are not known.
  %e4m3 = arith.constant 269484296 : i64
  %custom = arith.constant 2147483680 : i64
  %fp32 = arith.constant 540016928 : i64
  %undef8 = llvm.mlir.undef : !m8
  %undef_f = llvm.mlir.undef : !f
  %undef_a = llvm.mlir.undef : !a
  %0 = ame.msettyp %undef8, %e4m3 : (!m8, i64) -> !m8
  %1 = ame.msettyp %undef, %custom : (!m, i64) -> !m
  %2 = ame.msettyp %undef_f, %fp32 : (!f, i64) -> !f
  %3 = ame.asettyp %undef_a, %signed_i32 : (!a, i64) -> !a
  return
}

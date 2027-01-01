// RUN: buddy-opt %s --split-input-file --verify-diagnostics

!ad = !llvm.target<"riscv.bdlame.ad">

llvm.func @wrong_descriptor_bank(%desc: !ad) {
  // expected-error @+1 {{operand #0 must be}}
  %bits = bdlame.mgettyp %desc : (!ad) -> i32
  llvm.return
}

// -----

!md = !llvm.target<"riscv.bdlame.md">

llvm.func @descriptor_payload_must_be_i32(%bits: i64) {
  // expected-error @+1 {{operand #0 must be}}
  %desc = bdlame.msettyp %bits : (i64) -> !md
  llvm.return
}

// -----

!m = !llvm.target<"riscv.bdlame.matrix">

llvm.func @c_load_requires_accumulator(%base: !llvm.ptr, %stride: i64) {
  // expected-error @+1 {{result #0 must be}}
  %data = bdlame.mls.st.c %base, %stride : (!llvm.ptr, i64) -> !m
  llvm.return
}

// -----

!m = !llvm.target<"riscv.bdlame.matrix">
!acc = !llvm.target<"riscv.bdlame.acc">

llvm.func @accumulate_requires_accumulator(%lhs: !m, %rhs: !m) {
  // expected-error @+1 {{operand #0 must be}}
  %data = bdlame.mmulacc.2d %lhs, %lhs, %rhs : (!m, !m, !m) -> !acc
  llvm.return
}

// -----

!unsupported = !llvm.target<"riscv.bdlame.matrix", i8>
!m = !llvm.target<"riscv.bdlame.matrix">

llvm.func @matrix_type_takes_no_parameters(%data: !unsupported) {
  // expected-error @+1 {{operand #0 must be}}
  %converted = bdlame.mconv.ew %data : (!unsupported) -> !m
  llvm.return
}

// -----

!m = !llvm.target<"riscv.bdlame.matrix">

llvm.func @load_requires_default_address_space(%base: !llvm.ptr<1>,
                                               %stride: i64) {
  // expected-error @+1 {{operand #0 must be}}
  %data = bdlame.mls.st.a %base, %stride : (!llvm.ptr<1>, i64) -> !m
  llvm.return
}

// -----

!m = !llvm.target<"riscv.bdlame.matrix">

llvm.func @unsupported_stride_width(%base: !llvm.ptr, %stride: i128) {
  // expected-error @+1 {{operand #1 must be}}
  %data = bdlame.mls.st.a %base, %stride : (!llvm.ptr, i128) -> !m
  llvm.return
}

// -----

llvm.func @tile_width_mismatch(%size: i16) {
  // expected-error @+1 {{failed to verify that all of}}
  %actual = bdlame.msettilem %size : (i16) -> i32
  llvm.return
}

// -----

llvm.func @invalid_group_mode() {
  // expected-error @+1 {{whose value is one of}}
  %mode = bdlame.msetgroupmodei 1 : i32
  llvm.return
}

// -----

llvm.func @negative_event_id() {
  // expected-error @+1 {{whose minimum value is 0}}
  bdlame.m.inquire.eventid -1
  llvm.return
}

// -----

llvm.func @oversized_event_id() {
  // expected-error @+1 {{whose maximum value is 63}}
  bdlame.m.clear.eventid 64
  llvm.return
}

// -----

llvm.func @wfe_count_must_be_i16(%count: i32) {
  // expected-error @+1 {{operand #0 must be}}
  "bdlame.m.wfe.eventid"(%count) <{eventId = 0 : i32}> : (i32) -> ()
  llvm.return
}

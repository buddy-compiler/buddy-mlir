// RUN: buddy-opt %s | buddy-opt | FileCheck %s --implicit-check-not='"bdlame.'
// RUN: buddy-opt %s --mlir-print-op-generic | buddy-opt | FileCheck %s
// RUN: buddy-opt %s --canonicalize --cse | FileCheck %s
// RUN: buddy-opt %s --lower-bdlame -o %t.mlir
// RUN: FileCheck %s --check-prefix=LOWER --implicit-check-not='"bdlame.' \
// RUN:   --implicit-check-not=' = bdlame.' --implicit-check-not='  bdlame.' \
// RUN:   < %t.mlir
// RUN: buddy-translate %t.mlir --buddy-to-llvmir -o %t.ll
// RUN: FileCheck %s --check-prefix=LLVM -DBD=riscv.bdlame. < %t.ll
// RUN: buddy-llc %t.ll -mtriple=riscv32 -mattr=+xbdlame -verify-machineinstrs \
// RUN:   -o - | FileCheck %s --check-prefix=ASM
// RUN: buddy-llc %t.ll -mtriple=riscv64 -mattr=+xbdlame -verify-machineinstrs \
// RUN:   -o - | FileCheck %s --check-prefix=ASM
// RUN: buddy-llc %t.ll -mtriple=riscv64 -mattr=+xbdlame -verify-machineinstrs \
// RUN:   -filetype=obj -o %t.o
// RUN: llvm-objdump -d --mattr=+xbdlame %t.o | FileCheck %s --check-prefix=OBJ

!m = !llvm.target<"riscv.bdlame.matrix">
!acc = !llvm.target<"riscv.bdlame.acc">
!md = !llvm.target<"riscv.bdlame.md">
!ad = !llvm.target<"riscv.bdlame.ad">

// Most results are unused. BDLAME operations can still have effects on
// architectural state or memory, and must survive canonicalization and CSE.
// CHECK-LABEL: llvm.func @instructions(
llvm.func @instructions(%base: !llvm.ptr, %stride: i64, %bits: i32,
                        %count: i16) {
  // CHECK: bdlame.msettyp {{.*}} : (i32) -> !llvm.target<"riscv.bdlame.md">
  %md = bdlame.msettyp %bits : (i32) -> !md
  // CHECK: bdlame.mgettyp {{.*}} : (!llvm.target<"riscv.bdlame.md">) -> i32
  %mdBits = bdlame.mgettyp %md : (!md) -> i32
  // CHECK-NEXT: {{.*}}bdlame.mgettyp
  %mdBitsAgain = bdlame.mgettyp %md : (!md) -> i32
  // CHECK: bdlame.asettyp {{.*}} : (i32) -> !llvm.target<"riscv.bdlame.ad">
  %ad = bdlame.asettyp %bits : (i32) -> !ad
  // CHECK: bdlame.agettyp {{.*}} : (!llvm.target<"riscv.bdlame.ad">) -> i32
  %adBits = bdlame.agettyp %ad : (!ad) -> i32
  // CHECK: bdlame.msettilem
  %tileM = bdlame.msettilem %bits : (i32) -> i32
  // CHECK: bdlame.msettilek
  %tileK = bdlame.msettilek %count : (i16) -> i16
  // CHECK: bdlame.msettilen
  %tileN = bdlame.msettilen %stride : (i64) -> i64
  // CHECK: bdlame.msetgroupmode {{%[^ ]+}} : (i32) -> i32
  %mode = bdlame.msetgroupmode %bits : (i32) -> i32
  // CHECK: bdlame.msetgroupmodei 0 : i32
  %mode0 = bdlame.msetgroupmodei 0 : i32
  // CHECK: bdlame.msetgroupmodei 2 : i64
  %mode2 = bdlame.msetgroupmodei 2 : i64

  // CHECK: bdlame.mls.st.a {{.*}} : (!llvm.ptr, i64) ->
  // CHECK-SAME: !llvm.target<"riscv.bdlame.matrix">
  %a = bdlame.mls.st.a %base, %stride : (!llvm.ptr, i64) -> !m
  // CHECK: bdlame.mls.st.b
  %b = bdlame.mls.st.b %base, %stride : (!llvm.ptr, i64) -> !m
  // CHECK: bdlame.mls.st.c {{.*}} : (!llvm.ptr, i64) ->
  // CHECK-SAME: !llvm.target<"riscv.bdlame.acc">
  %c = bdlame.mls.st.c %base, %stride : (!llvm.ptr, i64) -> !acc
  // CHECK: bdlame.mlfactor.mx.a
  bdlame.mlfactor.mx.a %a, %base, %stride : (!m, !llvm.ptr, i64) -> ()
  // CHECK: bdlame.mlfactor.mx.b
  bdlame.mlfactor.mx.b %b, %base, %stride : (!m, !llvm.ptr, i64) -> ()
  // CHECK: bdlame.mlfactor.nv.a
  bdlame.mlfactor.nv.a %a, %base, %stride : (!m, !llvm.ptr, i64) -> ()
  // CHECK: bdlame.mlfactor.nv.b
  bdlame.mlfactor.nv.b %b, %base, %stride : (!m, !llvm.ptr, i64) -> ()
  // CHECK: bdlame.mlsparse
  bdlame.mlsparse %b, %base, %stride : (!m, !llvm.ptr, i64) -> ()

  // CHECK: bdlame.mconv.ew
  %converted = bdlame.mconv.ew %a : (!m) -> !m
  // CHECK: bdlame.mmul.2d
  %product = bdlame.mmul.2d %converted, %b : (!m, !m) -> !acc
  // CHECK: bdlame.mmulacc.2d
  %accum = bdlame.mmulacc.2d %c, %a, %b : (!acc, !m, !m) -> !acc
  // CHECK: bdlame.mmulsp.2d
  %sparse = bdlame.mmulsp.2d %a, %b : (!m, !m) -> !acc
  // CHECK: bdlame.mmulspacc.2d
  %sparseAccum = bdlame.mmulspacc.2d %product, %a, %b : (!acc, !m, !m) -> !acc

  // CHECK: bdlame.mss.st.a
  bdlame.mss.st.a %a, %base, %stride : (!m, !llvm.ptr, i64) -> ()
  // CHECK: bdlame.mss.st.b
  bdlame.mss.st.b %b, %base, %stride : (!m, !llvm.ptr, i64) -> ()
  // CHECK: bdlame.mss.st.c
  bdlame.mss.st.c %accum, %base, %stride : (!acc, !llvm.ptr, i64) -> ()
  // CHECK: bdlame.mss.tst
  bdlame.mss.tst %sparseAccum, %base, %stride : (!acc, !llvm.ptr, i64) -> ()

  // CHECK: bdlame.m.inquire.eventid 0
  bdlame.m.inquire.eventid 0
  // CHECK: bdlame.m.arrive.eventid 63
  bdlame.m.arrive.eventid 63
  // CHECK: bdlame.m.wfe.eventid 63, {{%[^ ]+}} : i16
  bdlame.m.wfe.eventid 63, %count : i16
  // CHECK: bdlame.m.clear.eventid 0
  bdlame.m.clear.eventid 0
  llvm.return
}

// LOWER-LABEL: llvm.func @instructions(
// LOWER: llvm.call_intrinsic "llvm.riscv.bdlame.msettyp"
// LOWER: llvm.call_intrinsic "llvm.riscv.bdlame.msettilek"
// LOWER-SAME: ({{.*}}) : (i16) -> i16
// LOWER: %[[MODE:.*]] = llvm.mlir.constant(2 : i32) : i32
// LOWER-NEXT: {{.*}}llvm.call_intrinsic "llvm.riscv.bdlame.msetgroupmodei"
// LOWER-SAME: (%[[MODE]]) : (i32) -> i64
// LOWER: llvm.call_intrinsic "llvm.riscv.bdlame.m.arrive.eventid"
// LOWER: %[[EVENT:.*]] = llvm.mlir.constant(63 : i32) : i32
// LOWER-NEXT: {{.*}}llvm.call_intrinsic "llvm.riscv.bdlame.m.wfe.eventid"
// LOWER-SAME: (%[[EVENT]], {{%[^ )]+}}) : (i32, i16) -> ()
// LOWER: llvm.return

// LLVM-LABEL: define void @instructions(
// LLVM-SAME: ptr %[[BASE:[^,]+]], i64 %[[STRIDE:[^,]+]], i32 %{{[^,]+}},
// LLVM-SAME: i16 %[[COUNT:[^)]+]])
// LLVM: call target("[[BD]]md") @llvm.[[BD]]msettyp.t[[BD]]mdt(i32
// LLVM: call i32 @llvm.[[BD]]mgettyp.t[[BD]]mdt(target("[[BD]]md")
// LLVM: call i32 @llvm.[[BD]]mgettyp.t[[BD]]mdt(target("[[BD]]md")
// LLVM: call target("[[BD]]ad") @llvm.[[BD]]asettyp.t[[BD]]adt(i32
// LLVM: call i32 @llvm.[[BD]]agettyp.t[[BD]]adt(target("[[BD]]ad")
// LLVM: call i32 @llvm.riscv.bdlame.msettilem.i32(i32
// LLVM: call i16 @llvm.riscv.bdlame.msettilek.i16(i16 %[[COUNT]])
// LLVM: call i64 @llvm.riscv.bdlame.msettilen.i64(i64 %[[STRIDE]])
// LLVM: call i32 @llvm.riscv.bdlame.msetgroupmode.i32(i32
// LLVM: call i32 @llvm.riscv.bdlame.msetgroupmodei.i32(i32 0)
// LLVM: call i64 @llvm.riscv.bdlame.msetgroupmodei.i64(i32 2)
// LLVM: %[[A:[^ ]+]] = call target("[[BD]]matrix")
// LLVM-SAME: @llvm.[[BD]]mls.st.a.t[[BD]]matrixt.i64
// LLVM-SAME: (ptr %[[BASE]], i64 %[[STRIDE]])
// LLVM: %[[B:[^ ]+]] = call target("[[BD]]matrix")
// LLVM-SAME: @llvm.[[BD]]mls.st.b.t[[BD]]matrixt.i64
// LLVM-SAME: (ptr %[[BASE]], i64 %[[STRIDE]])
// LLVM: %[[C:[^ ]+]] = call target("[[BD]]acc")
// LLVM-SAME: @llvm.[[BD]]mls.st.c.t[[BD]]acct.i64
// LLVM-SAME: (ptr %[[BASE]], i64 %[[STRIDE]])
// LLVM: call void @llvm.[[BD]]mlfactor.mx.a.t[[BD]]matrixt.i64
// LLVM-SAME: (target("[[BD]]matrix") %[[A]], ptr %[[BASE]], i64 %[[STRIDE]])
// LLVM: call void @llvm.[[BD]]mlfactor.mx.b.t[[BD]]matrixt.i64
// LLVM-SAME: (target("[[BD]]matrix") %[[B]], ptr %[[BASE]], i64 %[[STRIDE]])
// LLVM: call void @llvm.[[BD]]mlfactor.nv.a.t[[BD]]matrixt.i64
// LLVM-SAME: (target("[[BD]]matrix") %[[A]], ptr %[[BASE]], i64 %[[STRIDE]])
// LLVM: call void @llvm.[[BD]]mlfactor.nv.b.t[[BD]]matrixt.i64
// LLVM-SAME: (target("[[BD]]matrix") %[[B]], ptr %[[BASE]], i64 %[[STRIDE]])
// LLVM: call void @llvm.[[BD]]mlsparse.t[[BD]]matrixt.i64
// LLVM-SAME: (target("[[BD]]matrix") %[[B]], ptr %[[BASE]], i64 %[[STRIDE]])
// LLVM: %[[WIDE:[^ ]+]] = call target("[[BD]]matrix")
// LLVM-SAME: @llvm.[[BD]]mconv.ew.t[[BD]]matrixt.t[[BD]]matrixt
// LLVM-SAME: (target("[[BD]]matrix") %[[A]])
// LLVM: %[[PROD:[^ ]+]] = call target("[[BD]]acc")
// LLVM-SAME: @llvm.[[BD]]mmul.2d.t[[BD]]acct.t[[BD]]matrixt
// LLVM-SAME: (target("[[BD]]matrix") %[[WIDE]], target("[[BD]]matrix") %[[B]])
// LLVM: %[[ACC:[^ ]+]] = call target("[[BD]]acc")
// LLVM-SAME: @llvm.[[BD]]mmulacc.2d.t[[BD]]acct.t[[BD]]matrixt
// LLVM-SAME: (target("[[BD]]acc") %[[C]], target("[[BD]]matrix") %[[A]],
// LLVM-SAME: target("[[BD]]matrix") %[[B]])
// LLVM: call target("[[BD]]acc")
// LLVM-SAME: @llvm.[[BD]]mmulsp.2d.t[[BD]]acct.t[[BD]]matrixt
// LLVM-SAME: (target("[[BD]]matrix")
// LLVM: %[[SPACC:[^ ]+]] = call target("[[BD]]acc")
// LLVM-SAME: @llvm.[[BD]]mmulspacc.2d.t[[BD]]acct.t[[BD]]matrixt
// LLVM-SAME: (target("[[BD]]acc") %[[PROD]], target("[[BD]]matrix") %[[A]],
// LLVM-SAME: target("[[BD]]matrix") %[[B]])
// LLVM: call void @llvm.[[BD]]mss.st.a.t[[BD]]matrixt.i64
// LLVM-SAME: (target("[[BD]]matrix") %[[A]], ptr %[[BASE]], i64 %[[STRIDE]])
// LLVM: call void @llvm.[[BD]]mss.st.b.t[[BD]]matrixt.i64
// LLVM-SAME: (target("[[BD]]matrix") %[[B]], ptr %[[BASE]], i64 %[[STRIDE]])
// LLVM: call void @llvm.[[BD]]mss.st.c.t[[BD]]acct.i64
// LLVM-SAME: (target("[[BD]]acc") %[[ACC]], ptr %[[BASE]], i64 %[[STRIDE]])
// LLVM: call void @llvm.[[BD]]mss.tst.t[[BD]]acct.i64
// LLVM-SAME: (target("[[BD]]acc") %[[SPACC]], ptr %[[BASE]], i64 %[[STRIDE]])
// LLVM: call void @llvm.riscv.bdlame.m.inquire.eventid(i32 0)
// LLVM: call void @llvm.riscv.bdlame.m.arrive.eventid(i32 63)
// LLVM: call void @llvm.riscv.bdlame.m.wfe.eventid(i32 63, i16 %[[COUNT]])
// LLVM: call void @llvm.riscv.bdlame.m.clear.eventid(i32 0)
// LLVM: ret void

// ASM-LABEL: instructions:
// ASM: msettyp m{{[0-7]}},
// ASM: mgettyp {{[a-z0-9]+}}, m{{[0-7]}}
// ASM: mgettyp {{[a-z0-9]+}}, m{{[0-7]}}
// ASM: asettyp ad{{[0-7]}},
// ASM: agettyp {{[a-z0-9]+}}, ad{{[0-7]}}
// ASM: msettilem
// ASM: msettilek
// ASM: msettilen
// ASM: msetgroupmode {{[a-z0-9]+}},
// ASM: msetgroupmodei {{[a-z0-9]+}}, 0
// ASM: msetgroupmodei {{[a-z0-9]+}}, 2
// ASM: mls.st m{{[0-7]}}, ({{[a-z0-9]+}}), {{[a-z0-9]+}}, A
// ASM: mls.st m{{[0-7]}}, ({{[a-z0-9]+}}), {{[a-z0-9]+}}, B
// ASM: mls.st [[CREG:acc[0-7]]], ({{[a-z0-9]+}}), {{[a-z0-9]+}}, C
// ASM: mlfactor.mx {{.*}}, A
// ASM: mlfactor.mx {{.*}}, B
// ASM: mlfactor.nv {{.*}}, A
// ASM: mlfactor.nv {{.*}}, B
// ASM: mlsparse {{.*}}, B
// ASM: mconv.ew
// ASM: mmul.2d [[PREG:acc[0-7]]], m{{[0-7]}}, m{{[0-7]}}
// ASM: mmulacc.2d [[CREG]], m{{[0-7]}}, m{{[0-7]}}
// ASM: mmulsp.2d
// ASM: mmulspacc.2d [[PREG]], m{{[0-7]}}, m{{[0-7]}}
// ASM: mss.st {{.*}}, A
// ASM: mss.st {{.*}}, B
// ASM: mss.st [[CREG]], {{.*}}, C
// ASM: mss.tst [[PREG]], {{.*}}, C
// ASM: m.inquire.0 zero
// ASM: m.arrive.63 zero
// ASM: m.wfe.63 {{[ast][0-9]+}}
// ASM: m.clear.0 zero

// Check the emitted instruction words as well as the assembly mnemonics.
// OBJ-LABEL: <instructions>:
// OBJ: 0000300b {{.*}}m.inquire.0 zero
// OBJ: 0fd0300b {{.*}}m.arrive.63 zero
// OBJ: 0fe{{[0-9a-f][3b]}}00b {{.*}}m.wfe.63
// OBJ: 0030300b {{.*}}m.clear.0 zero

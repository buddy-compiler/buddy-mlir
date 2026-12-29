// RUN: buddy-opt %s -linalg-to-xsai-ame -convert-linalg-to-loops -lower-xsai-ame -expand-strided-metadata -lower-affine -convert-scf-to-cf -convert-cf-to-llvm -convert-func-to-llvm -finalize-memref-to-llvm -convert-arith-to-llvm -reconcile-unrealized-casts | buddy-translate --buddy-to-llvmir > %t.ll
// RUN: FileCheck %s --check-prefix=IR --implicit-check-not=llvm.riscv.buddy --implicit-check-not=llvm.riscv.xsai.zames.mzero --implicit-check-not=llvm.riscv.xsai.zmasync < %t.ll
// RUN: llvm-as %t.ll -o %t.bc
// RUN: llc -mtriple=riscv64 -mattr=+m,+zames -verify-machineinstrs -O2 -filetype=obj %t.bc -o %t.o
// RUN: llvm-objdump --mattr=+zames -d %t.o | FileCheck %s --check-prefix=OBJ

// Subviews retain their offsets and physical row strides through Linalg,
// XSAIAME, LLVM IR, and native codegen. C is an existing accumulator, not zero.
// IR-LABEL: define void @native_linalg_tile
// IR: call target("riscv.xsai.zames.tile.int8") @llvm.riscv.xsai.zames.mla.{{.*}}, i64 80)
// IR: call target("riscv.xsai.zames.tile.int8") @llvm.riscv.xsai.zames.mlbt.{{.*}}, i64 136)
// IR: call target("riscv.xsai.zames.tile.int32") @llvm.riscv.xsai.zames.mlc.{{.*}}, i64 512)
// IR: call target("riscv.xsai.zames.tile.int32") @llvm.riscv.xsai.zames.mmacc.
// IR: call void @llvm.riscv.xsai.zames.msc.
// OBJ-LABEL: <native_linalg_tile>:
// OBJ-DAG: mla
// OBJ-DAG: mlbt
// OBJ-DAG: mlc
// OBJ: mmacc
// OBJ: msc
func.func @native_linalg_tile(%c: memref<128x128xi32>) {
  %a_base = memref.alloca() : memref<136x80xi8>
  %b_base = memref.alloca() : memref<80x136xi8>
  %a = memref.subview %a_base[1, 2] [128, 64] [1, 1]
      : memref<136x80xi8> to memref<128x64xi8, strided<[80, 1], offset: 82>>
  %b = memref.subview %b_base[2, 3] [64, 128] [1, 1]
      : memref<80x136xi8> to memref<64x128xi8, strided<[136, 1], offset: 275>>
  linalg.matmul
      ins(%a, %b : memref<128x64xi8, strided<[80, 1], offset: 82>>,
                   memref<64x128xi8, strided<[136, 1], offset: 275>>)
      outs(%c : memref<128x128xi32>)
  return
}

// Dynamic buffer matmuls are never tiled; they stay on the scalar path rather
// than reaching the matrix unit with partial tiles.
// IR-LABEL: define void @native_dynamic_linalg_matmul
// IR-NOT: @llvm.riscv.xsai.zames.
// IR: {{^}}}
// OBJ-LABEL: <native_dynamic_linalg_matmul>:
// OBJ-NOT: mmacc
func.func @native_dynamic_linalg_matmul(%c: memref<?x?xi32>, %k: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %m = memref.dim %c, %c0 : memref<?x?xi32>
  %n = memref.dim %c, %c1 : memref<?x?xi32>
  %a = memref.alloca(%m, %k) : memref<?x?xi8>
  %b = memref.alloca(%k, %n) : memref<?x?xi8>
  linalg.matmul ins(%a, %b : memref<?x?xi8>, memref<?x?xi8>)
               outs(%c : memref<?x?xi32>)
  return
}

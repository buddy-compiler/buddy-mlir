// RUN: buddy-opt %s -linalg-tensor-matmul-pad-tile -canonicalize -cse -one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" -buffer-deallocation-pipeline -convert-bufferization-to-memref -canonicalize -cse -linalg-to-xsai-ame -convert-linalg-to-loops -lower-xsai-ame -expand-strided-metadata -lower-affine -convert-scf-to-cf -convert-cf-to-llvm -convert-func-to-llvm -finalize-memref-to-llvm -convert-arith-to-llvm -reconcile-unrealized-casts | buddy-translate --buddy-to-llvmir > %t.ll
// RUN: FileCheck %s --check-prefix=IR --implicit-check-not=llvm.riscv.buddy --implicit-check-not=llvm.riscv.xsai.zames.mzero --implicit-check-not=llvm.riscv.xsai.zmasync < %t.ll
// RUN: llvm-as %t.ll -o %t.bc
// RUN: llc -mtriple=riscv64 -mattr=+m,+zames -verify-machineinstrs -O2 -filetype=obj %t.bc -o %t.o
// RUN: llvm-objdump --mattr=+zames -d %t.o | FileCheck %s --check-prefix=OBJ

// Tensor SSA accumulation must become a native loop-carried ACC value after
// bufferization. Ownership handling belongs before introducing tile values.
// Identity boundary layouts give the complete-tile views a provable unit
// inner stride, which -linalg-to-xsai-ame requires.
// IR-LABEL: define {{.*}} @native_tensor_f16
// IR: call void @llvm.riscv.xsai.zames.msettilemi(i64 128)
// IR: call void @llvm.riscv.xsai.zames.msettileni(i64 128)
// IR: call target("riscv.xsai.zames.tile.fp32") @llvm.riscv.xsai.zames.mlc.
// IR: phi target("riscv.xsai.zames.tile.fp32")
// IR: call void @llvm.riscv.xsai.zames.msettileki(i64 32)
// IR: call target("riscv.xsai.zames.tile.fp16") @llvm.riscv.xsai.zames.mla.
// IR: call target("riscv.xsai.zames.tile.fp16") @llvm.riscv.xsai.zames.mlbt.
// IR: call target("riscv.xsai.zames.tile.fp32") @llvm.riscv.xsai.zames.mmacc.
// IR: call void @llvm.riscv.xsai.zames.msc.
// OBJ-LABEL: <native_tensor_f16>:
// OBJ-DAG: mla
// OBJ-DAG: mlbt
// OBJ-DAG: mlc
// OBJ-DAG: mmacc
// OBJ-DAG: msc
func.func @native_tensor_f16(%a: tensor<?x?xf16>, %b: tensor<?x?xf16>,
                             %c: tensor<?x?xf32>) -> tensor<?x?xf32> {
  %r = linalg.matmul ins(%a, %b : tensor<?x?xf16>, tensor<?x?xf16>)
                     outs(%c : tensor<?x?xf32>) -> tensor<?x?xf32>
  return %r : tensor<?x?xf32>
}

// Integer tensor accumulation uses the same tiling/SSA route without casts
// between memory element formats or a host-only conversion implementation.
// IR-LABEL: define {{.*}} @native_tensor_i8
// IR: call target("riscv.xsai.zames.tile.int32") @llvm.riscv.xsai.zames.mlc.
// IR: phi target("riscv.xsai.zames.tile.int32")
// IR: call void @llvm.riscv.xsai.zames.msettileki(i64 64)
// IR: call target("riscv.xsai.zames.tile.int8") @llvm.riscv.xsai.zames.mla.
// IR: call target("riscv.xsai.zames.tile.int8") @llvm.riscv.xsai.zames.mlbt.
// IR: call target("riscv.xsai.zames.tile.int32") @llvm.riscv.xsai.zames.mmacc.
// IR: call void @llvm.riscv.xsai.zames.msc.
// OBJ-LABEL: <native_tensor_i8>:
// OBJ-DAG: mla
// OBJ-DAG: mlbt
// OBJ-DAG: mlc
// OBJ-DAG: mmacc
// OBJ-DAG: msc
func.func @native_tensor_i8(%a: tensor<?x?xi8>, %b: tensor<?x?xi8>,
                            %c: tensor<?x?xi32>) -> tensor<?x?xi32> {
  %r = linalg.matmul ins(%a, %b : tensor<?x?xi8>, tensor<?x?xi8>)
                     outs(%c : tensor<?x?xi32>) -> tensor<?x?xi32>
  return %r : tensor<?x?xi32>
}

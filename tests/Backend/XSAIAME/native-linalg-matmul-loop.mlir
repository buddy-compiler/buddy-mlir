// RUN: buddy-opt %s -linalg-to-xsai-ame -lower-xsai-ame -expand-strided-metadata -lower-affine -convert-scf-to-cf -convert-cf-to-llvm -convert-func-to-llvm -finalize-memref-to-llvm -convert-arith-to-llvm -reconcile-unrealized-casts | buddy-translate --buddy-to-llvmir > %t.ll
// RUN: FileCheck %s --check-prefix=IR < %t.ll
// RUN: llc -mtriple=riscv64 -mattr=+m,+zames -verify-machineinstrs -O2 %t.ll -o %t.s
// RUN: FileCheck %s --check-prefix=ASM < %t.s

// A guarded reduction retains one physical accumulator across the loop rather
// than spilling a tile or reloading C on every iteration.
// IR-LABEL: define void @guarded_accumulator
// IR: br i1
// IR: call target("riscv.xsai.zames.tile.int32") @llvm.riscv.xsai.zames.mlc.
// IR: phi target("riscv.xsai.zames.tile.int32")
// IR: call target("riscv.xsai.zames.tile.int32") @llvm.riscv.xsai.zames.mmacc.
// IR: call void @llvm.riscv.xsai.zames.msc.
// ASM-LABEL: guarded_accumulator:
// ASM: mlc [[ACC:acc[0-3]]],
// ASM-NOT: mlc
// ASM: mmacc [[ACC]],
// ASM-NOT: mlc
// ASM: msc [[ACC]],
func.func @guarded_accumulator(%count: index, %c: memref<128x128xi32>) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %a = memref.alloc() : memref<128x64xi8>
  %b = memref.alloc() : memref<64x128xi8>
  scf.for %i = %zero to %count step %one {
    linalg.matmul ins(%a, %b : memref<128x64xi8>, memref<64x128xi8>)
                 outs(%c : memref<128x128xi32>)
  }
  return
}

// The zero-trip case must not introduce any matrix reads or writes.
// ASM-LABEL: zero_trip:
// ASM-NOT: mla
// ASM-NOT: mlbt
// ASM-NOT: mlc
// ASM-NOT: mmacc
// ASM-NOT: msc
// ASM: ret
func.func @zero_trip(%c: memref<128x128xi32>) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %a = memref.alloc() : memref<128x64xi8>
  %b = memref.alloc() : memref<64x128xi8>
  scf.for %i = %zero to %zero step %one {
    linalg.matmul ins(%a, %b : memref<128x64xi8>, memref<64x128xi8>)
                 outs(%c : memref<128x128xi32>)
  }
  return
}

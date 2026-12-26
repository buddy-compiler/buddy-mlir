// RUN: buddy-opt %s --lower-linalg-to-bdlame | \
// RUN:   FileCheck %s --check-prefixes=CHECK,STRICT
// RUN: buddy-opt %s \
// RUN:   --lower-linalg-to-bdlame='allow-fp-reassoc=true' | \
// RUN:   FileCheck %s --check-prefixes=CHECK,REASSOC
// RUN: buddy-opt %s \
// RUN:   --lower-linalg-to-bdlame='allow-fp-reassoc=true \
// RUN:     allow-fp-contract=true' | \
// RUN:   FileCheck %s --check-prefixes=CHECK,CONTRACT
// RUN: buddy-opt %s \
// RUN:   --lower-linalg-to-bdlame='allow-fp-reassoc=true \
// RUN:     allow-fp-contract=true' \
// RUN:   --lower-bdlame --convert-linalg-to-loops --convert-scf-to-cf \
// RUN:   --expand-strided-metadata --lower-affine --convert-cf-to-llvm \
// RUN:   --convert-arith-to-llvm --convert-func-to-llvm \
// RUN:   --finalize-memref-to-llvm --reconcile-unrealized-casts | \
// RUN:   buddy-translate --buddy-to-llvmir -o %t.ll
// RUN: FileCheck %s --check-prefix=LLVM < %t.ll
// RUN: buddy-llc %t.ll -mtriple=riscv32 -mattr=+m,+f,+xbdlame \
// RUN:   -verify-machineinstrs -o - | FileCheck %s --check-prefix=ASM
// RUN: buddy-llc %t.ll -mtriple=riscv64 -mattr=+m,+f,+xbdlame \
// RUN:   -verify-machineinstrs -o - | FileCheck %s --check-prefix=ASM

// M, N and K all have tails. Check the original C is copied to the
// accumulator tile and that each K chunk updates that tile in memory.
// CHECK-LABEL: func.func @matmul_i8(
// CHECK: %[[BUFFERS:[0-9]+]]:3 = memref.distinct_objects
// CHECK: %[[KSTEP:[^ ]+]] = arith.constant 32 : index
// CHECK: %[[AB_STRIDE:[^ ]+]] = arith.constant 32 : i64
// CHECK: %[[C_STRIDE:[^ ]+]] = arith.constant 64 : i64
// CHECK: arith.constant 1074266120 : i32
// CHECK: arith.constant 1074266144 : i32
// CHECK: %[[OLD:[^ ]+]] = memref.load %[[BUFFERS]]#2[
// CHECK: memref.store %[[OLD]], %[[CT:[a-zA-Z0-9_]+]][
// CHECK: scf.for {{.*}} step %[[KSTEP]]
// CHECK: arith.minui {{.*}}, %[[KSTEP]] : index
// CHECK: %[[MA:[^ ]+]] = bdlame.mls.st.a {{.*}}, %[[AB_STRIDE]]
// CHECK: %[[MB:[^ ]+]] = bdlame.mls.st.b {{.*}}, %[[AB_STRIDE]]
// CHECK: %[[ACC:[^ ]+]] = bdlame.mls.st.c %[[CP:[^,]+]], %[[C_STRIDE]]
// CHECK: %[[SUM:[^ ]+]] = bdlame.mmulacc.2d %[[ACC]], %[[MA]], %[[MB]]
// CHECK: bdlame.mss.st.c %[[SUM]], %[[CP]], %[[C_STRIDE]]
// CHECK: %[[NEW:[^ ]+]] = memref.load %[[CT]][
// CHECK: memref.store %[[NEW]], %[[BUFFERS]]#2[
// CHECK-NOT: linalg.matmul
// CHECK: return
// LLVM-LABEL: define void @matmul_i8(
// LLVM: %[[IN:[^ ]+]] = call target("riscv.bdlame.acc")
// LLVM-SAME: @llvm.riscv.bdlame.mls.st.c.
// LLVM: %[[OUT:[^ ]+]] = call target("riscv.bdlame.acc")
// LLVM-SAME: @llvm.riscv.bdlame.mmulacc.2d.
// LLVM-SAME: (target("riscv.bdlame.acc") %[[IN]],
// LLVM: call void @llvm.riscv.bdlame.mss.st.c.
// LLVM-SAME: (target("riscv.bdlame.acc") %[[OUT]],
// ASM-LABEL: matmul_i8:
// ASM: mls.st [[REG:acc[0-7]]], {{.*}}, C
// ASM: mmulacc.2d [[REG]], m{{[0-7]}}, m{{[0-7]}}
// ASM: mss.st [[REG]], {{.*}}, C
func.func @matmul_i8(%lhs: memref<17x35xi8>, %rhs: memref<35x18xi8>,
                     %out: memref<17x18xi32>) {
  %a, %b, %c = memref.distinct_objects %lhs, %rhs, %out :
      memref<17x35xi8>, memref<35x18xi8>, memref<17x18xi32>
  linalg.matmul ins(%a, %b : memref<17x35xi8>, memref<35x18xi8>)
                outs(%c : memref<17x18xi32>)
  return
}

// CHECK-LABEL: func.func @batch_matmul_ui16(
// CHECK: arith.constant 524304 : i32
// CHECK: arith.constant 524320 : i32
// CHECK: scf.for
// CHECK: memref.load {{.*}} : memref<2x2x2xi32>
// CHECK: bdlame.mmulacc.2d
// CHECK-NOT: linalg.batch_matmul
// CHECK: return
func.func @batch_matmul_ui16(%lhs: memref<2x2x3xi16>,
                             %rhs: memref<2x3x2xi16>,
                             %out: memref<2x2x2xi32>) {
  %a, %b, %c = memref.distinct_objects %lhs, %rhs, %out :
      memref<2x2x3xi16>, memref<2x3x2xi16>, memref<2x2x2xi32>
  linalg.batch_matmul {cast = #linalg.type_fn<cast_unsigned>}
      ins(%a, %b : memref<2x2x3xi16>, memref<2x3x2xi16>)
      outs(%c : memref<2x2x2xi32>)
  return
}

// CHECK-LABEL: func.func @matmul_f16(
// STRICT-NOT: bdlame.
// STRICT: linalg.matmul
// REASSOC: arith.constant 339214608 : i32
// REASSOC: bdlame.mmulacc.2d
// CONTRACT: arith.constant 339214608 : i32
// CONTRACT: bdlame.mmulacc.2d
// CHECK: return
// ASM-LABEL: matmul_f16:
// ASM: mmulacc.2d
func.func @matmul_f16(%lhs: memref<2x3xf16>, %rhs: memref<3x2xf16>,
                      %out: memref<2x2xf32>) {
  %a, %b, %c = memref.distinct_objects %lhs, %rhs, %out :
      memref<2x3xf16>, memref<3x2xf16>, memref<2x2xf32>
  linalg.matmul ins(%a, %b : memref<2x3xf16>, memref<3x2xf16>)
                outs(%c : memref<2x2xf32>)
  return
}

// BF16 products may round before addition. Conversion needs both permissions.
// CHECK-LABEL: func.func @matmul_bf16(
// STRICT-NOT: bdlame.
// STRICT: linalg.matmul
// STRICT-NOT: bdlame.
// REASSOC-NOT: bdlame.
// REASSOC: linalg.matmul
// REASSOC-NOT: bdlame.
// CONTRACT: arith.constant 540541200 : i32
// CONTRACT: bdlame.mmulacc.2d
// CONTRACT-NOT: linalg.matmul
// CHECK: return
func.func @matmul_bf16(%lhs: memref<2x3xbf16>, %rhs: memref<3x2xbf16>,
                       %out: memref<2x2xf32>) {
  %a, %b, %c = memref.distinct_objects %lhs, %rhs, %out :
      memref<2x3xbf16>, memref<3x2xbf16>, memref<2x2xf32>
  linalg.matmul ins(%a, %b : memref<2x3xbf16>, memref<3x2xbf16>)
                outs(%c : memref<2x2xf32>)
  return
}

// CHECK-LABEL: func.func @generic_bf16_contract(
// CHECK: arith.constant 540541200 : i32
// CHECK: bdlame.mmulacc.2d
// CHECK-NOT: linalg.generic
// CHECK: return
func.func @generic_bf16_contract(%lhs: memref<2x3xbf16>,
                                 %rhs: memref<3x2xbf16>,
                                 %out: memref<2x2xf32>) {
  %a, %b, %c = memref.distinct_objects %lhs, %rhs, %out :
      memref<2x3xbf16>, memref<3x2xbf16>, memref<2x2xf32>
  linalg.generic {
    indexing_maps = [affine_map<(m, n, k) -> (m, k)>,
                     affine_map<(m, n, k) -> (k, n)>,
                     affine_map<(m, n, k) -> (m, n)>],
    iterator_types = ["parallel", "parallel", "reduction"]
  } ins(%a, %b : memref<2x3xbf16>, memref<3x2xbf16>)
    outs(%c : memref<2x2xf32>) {
  ^bb0(%x: bf16, %y: bf16, %z: f32):
    %xf = arith.extf %x : bf16 to f32
    %yf = arith.extf %y : bf16 to f32
    %product = arith.mulf %xf, %yf fastmath<contract> : f32
    %sum = arith.addf %product, %z fastmath<reassoc,contract> : f32
    linalg.yield %sum : f32
  }
  return
}

// LLVM carries FP8 payloads as i8; the Md bits select the floating format.
// CHECK-LABEL: func.func @matmul_e4m3(
// STRICT: linalg.matmul
// REASSOC: arith.constant 270008584 : i32
// REASSOC: bdlame.mmulacc.2d
// CONTRACT: arith.constant 270008584 : i32
// CONTRACT: bdlame.mmulacc.2d
// CHECK: return
// LLVM-LABEL: define void @matmul_e4m3(
// LLVM: load i8, ptr
// LLVM: store i8
// LLVM: @llvm.riscv.bdlame.mmulacc.2d.
// ASM-LABEL: matmul_e4m3:
// ASM: mmulacc.2d
func.func @matmul_e4m3(%lhs: memref<2x3xf8E4M3FN>,
                       %rhs: memref<3x2xf8E4M3FN>, %out: memref<2x2xf32>) {
  %a, %b, %c = memref.distinct_objects %lhs, %rhs, %out :
      memref<2x3xf8E4M3FN>, memref<3x2xf8E4M3FN>, memref<2x2xf32>
  linalg.matmul ins(%a, %b : memref<2x3xf8E4M3FN>, memref<3x2xf8E4M3FN>)
                outs(%c : memref<2x2xf32>)
  return
}

// CHECK-LABEL: func.func @matmul_e5m2(
// STRICT: linalg.matmul
// REASSOC: arith.constant 339214600 : i32
// REASSOC: bdlame.mmulacc.2d
// CONTRACT: arith.constant 339214600 : i32
// CONTRACT: bdlame.mmulacc.2d
// CHECK: return
// ASM-LABEL: matmul_e5m2:
// ASM: mmulacc.2d
func.func @matmul_e5m2(%lhs: memref<2x3xf8E5M2>, %rhs: memref<3x2xf8E5M2>,
                       %out: memref<2x2xf32>) {
  %a, %b, %c = memref.distinct_objects %lhs, %rhs, %out :
      memref<2x3xf8E5M2>, memref<3x2xf8E5M2>, memref<2x2xf32>
  linalg.matmul ins(%a, %b : memref<2x3xf8E5M2>, memref<3x2xf8E5M2>)
                outs(%c : memref<2x2xf32>)
  return
}

// CHECK-LABEL: func.func @unsupported_f32(
// CHECK-NOT: bdlame.
// CHECK: linalg.matmul
// CHECK-NOT: bdlame.
// CHECK: return
func.func @unsupported_f32(%lhs: memref<2x3xf32>, %rhs: memref<3x2xf32>,
                           %out: memref<2x2xf32>) {
  %a, %b, %c = memref.distinct_objects %lhs, %rhs, %out :
      memref<2x3xf32>, memref<3x2xf32>, memref<2x2xf32>
  linalg.matmul ins(%a, %b : memref<2x3xf32>, memref<3x2xf32>)
                outs(%c : memref<2x2xf32>)
  return
}

// CHECK-LABEL: func.func @potential_alias(
// CHECK-NOT: bdlame.
// CHECK: linalg.matmul
// CHECK-NOT: bdlame.
// CHECK: return
func.func @potential_alias(%a: memref<2x3xi8>, %b: memref<3x2xi8>,
                           %c: memref<2x2xi32>) {
  linalg.matmul ins(%a, %b : memref<2x3xi8>, memref<3x2xi8>)
                outs(%c : memref<2x2xi32>)
  return
}

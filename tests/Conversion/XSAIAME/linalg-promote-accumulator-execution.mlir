// RUN: buddy-opt %s -linalg-promote-xsai-ame-accumulator -one-shot-bufferize="bufferize-function-boundaries" -convert-linalg-to-loops -buffer-deallocation-pipeline -expand-strided-metadata -lower-affine -convert-scf-to-cf -convert-cf-to-llvm -convert-func-to-llvm -finalize-memref-to-llvm -convert-arith-to-llvm -reconcile-unrealized-casts | mlir-runner -O2 -e main -entry-point-result=i64 | FileCheck %s --check-prefix=F32
// RUN: buddy-opt %s -one-shot-bufferize="bufferize-function-boundaries" -convert-linalg-to-loops -buffer-deallocation-pipeline -expand-strided-metadata -lower-affine -convert-scf-to-cf -convert-cf-to-llvm -convert-func-to-llvm -finalize-memref-to-llvm -convert-arith-to-llvm -reconcile-unrealized-casts | mlir-runner -O2 -e main -entry-point-result=i64 | FileCheck %s --check-prefix=HALF

// The sum of 4096 ones. Accumulated in f16, it stops at 2048, where the
// spacing of f16 is 2 and 2048 + 1 rounds back to 2048. Accumulated in f32
// and truncated once, as mma computes it, it is exactly 4096.
// F32: {{^4096$}}
// HALF: {{^2048$}}
func.func @main() -> i64 {
  %one = arith.constant 1.0 : f16
  %zero = arith.constant dense<0.0> : tensor<1x1xf16>
  %ea = tensor.empty() : tensor<1x4096xf16>
  %a = linalg.fill ins(%one : f16) outs(%ea : tensor<1x4096xf16>) -> tensor<1x4096xf16>
  %eb = tensor.empty() : tensor<4096x1xf16>
  %b = linalg.fill ins(%one : f16) outs(%eb : tensor<4096x1xf16>) -> tensor<4096x1xf16>
  %r = linalg.matmul ins(%a, %b : tensor<1x4096xf16>, tensor<4096x1xf16>) outs(%zero : tensor<1x1xf16>) -> tensor<1x1xf16>
  %c0 = arith.constant 0 : index
  %sum = tensor.extract %r[%c0, %c0] : tensor<1x1xf16>
  %wide = arith.extf %sum : f16 to f32
  %result = arith.fptosi %wide : f32 to i64
  return %result : i64
}

#!/usr/bin/env bash
# Lower the remaining elementwise/attention graph normally after GEMM dispatch.
set -euo pipefail
buddy_opt=$1
llvm_bin=$2
input=$3
object=$4
shift 5 # The host BLAS and OpenMP runtimes control their thread counts.
"$llvm_bin/mlir-opt" "$input" \
  -pass-pipeline='builtin.module(func.func(tosa-to-linalg-named,tosa-to-linalg,tosa-to-tensor,tosa-to-arith))' |
  "$llvm_bin/mlir-opt" \
  -test-linalg-transform-patterns=test-decompose-pad-tensor |
  "$buddy_opt" -canonicalize -cse -arith-expand -eliminate-empty-tensors \
    -convert-elementwise-to-linalg -empty-tensor-to-alloc-tensor \
    -one-shot-bufferize=bufferize-function-boundaries \
    -ownership-based-buffer-deallocation -buffer-deallocation-simplification \
    -bufferization-lower-deallocations -matmul-to-cblas \
    -convert-linalg-to-affine-loops -canonicalize -lower-affine \
    -convert-scf-to-openmp -convert-linalg-to-loops -convert-vector-to-scf \
    -expand-strided-metadata -lower-affine -cse -convert-vector-to-llvm \
    -memref-expand -convert-arith-to-llvm -finalize-memref-to-llvm \
    -convert-scf-to-cf -convert-cf-to-llvm -llvm-request-c-wrappers \
    -convert-openmp-to-llvm -convert-arith-to-llvm -convert-math-to-llvm \
    -convert-math-to-libm -convert-func-to-llvm -reconcile-unrealized-casts |
  "$llvm_bin/mlir-translate" -mlir-to-llvmir |
  "$llvm_bin/opt" "-passes=function(sroa,early-cse,instcombine<no-verify-fixpoint>,simplifycfg,loop-simplify,loop-vectorize),globaldce" |
  "$llvm_bin/llc" -filetype=obj -relocation-model=pic "$@" -O3 -o "$object"

#!/usr/bin/env bash
# Licensed under the Apache License, Version 2.0.
set -euo pipefail

buddy_opt=$1
llvm=$2
input=$3
output=$4
threads=$5
shift 5

"$llvm/mlir-opt" "$input" -pass-pipeline='builtin.module(func.func(tosa-to-linalg-named,tosa-to-linalg,tosa-to-tensor,tosa-to-arith))' \
  | "$llvm/mlir-opt" -transform-preload-library="transform-library-paths=$(dirname "$0")/schedule.mlir" \
      -transform-interpreter \
  | "$buddy_opt" \
      -arith-expand -eliminate-empty-tensors -convert-elementwise-to-linalg \
      -empty-tensor-to-alloc-tensor -one-shot-bufferize=bufferize-function-boundaries \
      -ownership-based-buffer-deallocation -buffer-deallocation-simplification \
      -bufferization-lower-deallocations -convert-bufferization-to-memref \
      -canonicalize -cse -optimize-allocation-liveness \
      -convert-linalg-to-affine-loops -affine-parallelize -lower-affine \
      -convert-scf-to-openmp=num-threads="$threads" -convert-linalg-to-loops \
      -expand-strided-metadata -lower-affine -cse -memref-expand \
      -convert-arith-to-llvm -finalize-memref-to-llvm -convert-scf-to-cf \
      -convert-cf-to-llvm -llvm-request-c-wrappers -convert-openmp-to-llvm \
      -convert-arith-to-llvm -convert-math-to-llvm -convert-math-to-libm \
      -convert-func-to-llvm -reconcile-unrealized-casts \
  | "$llvm/mlir-translate" -mlir-to-llvmir \
  | "$llvm/opt" "$@" -O3 \
  | "$llvm/llc" "$@" -filetype=obj -relocation-model=pic -O3 -o "$output"

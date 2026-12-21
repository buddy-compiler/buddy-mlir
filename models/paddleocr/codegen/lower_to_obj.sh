#!/usr/bin/env bash
# Lower PaddleOCR-VL subgraph0.mlir to a relocatable object file.
# Invoked by buddy_add_model (LOWER_SCRIPT) from models/paddleocr/CMakeLists.txt.
#
# K3 IME is selected explicitly by the model's CMake lowering environment.
#
# Usage: lower_to_obj.sh <buddy-opt> <llvm-bin-dir> <in.mlir> <out.o> [threads] [llc-attrs...]
set -euo pipefail

BUDDY_OPT="$1"
LLVM_BIN="$2"
IN="$3"
OUT="$4"
shift 4 || true

THREADS=1
if [[ $# -gt 0 ]]; then
  THREADS="$1"
  shift
fi
LLC_ATTRS=("$@")

USE_IME="${BUDDY_PADDLEOCR_IME:-OFF}"
if [[ "$IN" == *_forward.mlir ]]; then
  "$BUDDY_OPT" "$IN" -llvm-request-c-wrappers -expand-strided-metadata \
    -lower-affine -convert-arith-to-llvm -finalize-memref-to-llvm \
    -convert-func-to-llvm -reconcile-unrealized-casts \
    | "$LLVM_BIN/mlir-translate" -mlir-to-llvmir \
    | "$LLVM_BIN/llc" "${LLC_ATTRS[@]}" -filetype=obj -relocation-model=pic -O0 -o "$OUT"
  exit
fi

TOSA_PIPELINE="builtin.module(func.func(tosa-to-linalg-named, tosa-to-linalg, tosa-to-tensor, tosa-to-arith))"

if [[ "$USE_IME" == ON ]]; then
  CODEGEN="$(dirname "$0")/../../../tools/buddy-codegen"
  A100="$("${PYTHON:-python3}" -c '
import sys
sys.path.insert(0, sys.argv[1])
from compile_pipeline import a100_llc_args
try:
    print("\n".join(a100_llc_args(sys.argv[2:])))
except ValueError as e:
    sys.exit(f"lower_to_obj.sh: {e}")
' "$CODEGEN" "${LLC_ATTRS[@]}")"
  mapfile -t A100_LLC_ATTRS <<< "$A100"

  # Decode graphs keep small M=1 softmax reductions where affine-parallelize
  # can race on reduction accumulators, and pass per-layer KV-cache subviews
  # whose strided offsets must not be dropped by staticize-memref-layout;
  # packed weights and cache rows have unit inner stride in the wrapper ABI.
  # Preserve descriptor offsets while enabling transpose-B vectorization.
  AFFINE_PASSES=(-convert-linalg-to-affine-loops -affine-parallelize -lower-affine)
  STATICIZE_PASSES=(-staticize-memref-layout)
  if [[ "${BUDDY_PADDLEOCR_NO_AFFINE:-OFF}" == ON ]] || [[ "${IN##*/}" == decode_subgraph.mlir ]]; then
    AFFINE_PASSES=(-convert-linalg-to-loops)
    STATICIZE_PASSES=(-assume-tight-memref-layout)
  fi

  "$BUDDY_OPT" "$IN" -simplify-tosa-reshape -silu-fusion \
    | "$LLVM_BIN/mlir-opt" -pass-pipeline "$TOSA_PIPELINE" \
    | "$LLVM_BIN/mlir-opt" -test-linalg-transform-patterns=test-decompose-pad-tensor \
    | "$BUDDY_OPT" \
        -fuse-attention-softmax -fuse-prefill-elementwise=same-shape-only=true \
        -arith-expand \
        -eliminate-empty-tensors \
        -convert-elementwise-to-linalg \
        -fuse-prefill-elementwise=same-shape-only=true \
        -eliminate-large-zero-constants -fuse-matmul-transpose-b \
        -empty-tensor-to-alloc-tensor \
        -one-shot-bufferize=bufferize-function-boundaries \
        -expand-strided-metadata \
        -ownership-based-buffer-deallocation \
        -buffer-deallocation-simplification \
        -bufferization-lower-deallocations \
        "${STATICIZE_PASSES[@]}" \
        '-lower-linalg-to-ime=target=k3 a100-fp16=true a100-gemm=true verify-fp16=true fuse-attention=true patch-embedding=true' \
        -lower-ime=target=k3 \
        -lower-vector-softmax-erf=approximate-erf=true \
        '-matmul-transpose-b-vectorization-decode=vector-size=32 unroll=2 n-tile=4' \
        -expand-strided-metadata \
        -matmul-vectorization-decode=vector-size=64 \
        '-matmul-vectorization-blis=vector-size=64 target-vlen-bits=1024' \
        -batchmatmul-optimize=vector-size=64 \
        '-batchmatmul-transpose-b-vectorization=vector-size=64 parallel=true' \
        -approximate-vector-exp \
        "${AFFINE_PASSES[@]}" \
        "-convert-scf-to-openmp=num-threads=${THREADS}" \
        -convert-linalg-to-loops \
        -convert-vector-to-scf \
        -expand-strided-metadata \
        -lower-affine \
        -cse \
        -convert-vector-to-llvm \
        -memref-expand \
        -convert-arith-to-llvm \
        -finalize-memref-to-llvm \
        -convert-scf-to-cf \
        -convert-cf-to-llvm \
        -llvm-request-c-wrappers \
        -convert-openmp-to-llvm \
        -convert-arith-to-llvm \
        -convert-math-to-llvm \
        -convert-math-to-libm \
        -convert-func-to-llvm \
        -reconcile-unrealized-casts \
    | "$LLVM_BIN/mlir-translate" -mlir-to-llvmir \
    | "$LLVM_BIN/llvm-as" \
    | "$LLVM_BIN/llc" "${LLC_ATTRS[@]}" "${A100_LLC_ATTRS[@]}" \
        -filetype=obj -relocation-model=pic -O3 -o "$OUT"
else
  "$LLVM_BIN/mlir-opt" "$IN" -pass-pipeline "$TOSA_PIPELINE" \
    | "$LLVM_BIN/mlir-opt" -test-linalg-transform-patterns=test-decompose-pad-tensor \
    | "$BUDDY_OPT" \
        -arith-expand \
        -eliminate-empty-tensors \
        -convert-elementwise-to-linalg \
        -empty-tensor-to-alloc-tensor \
        -one-shot-bufferize=bufferize-function-boundaries \
        -ownership-based-buffer-deallocation \
        -buffer-deallocation-simplification \
        -bufferization-lower-deallocations \
        -matmul-parallel-vectorization-optimize \
        -convert-linalg-to-affine-loops \
        -affine-loop-fusion \
        -affine-parallelize \
        -lower-affine \
        -convert-scf-to-openmp \
        -convert-linalg-to-loops \
        -convert-vector-to-scf \
        -expand-strided-metadata \
        -lower-affine \
        -cse \
        -convert-vector-to-llvm \
        -memref-expand \
        -convert-arith-to-llvm \
        -finalize-memref-to-llvm \
        -convert-scf-to-cf \
        -convert-cf-to-llvm \
        -llvm-request-c-wrappers \
        -convert-openmp-to-llvm \
        -convert-arith-to-llvm \
        -convert-math-to-llvm \
        -convert-math-to-libm \
        -convert-func-to-llvm \
        -reconcile-unrealized-casts \
    | "$LLVM_BIN/mlir-translate" -mlir-to-llvmir \
    | "$LLVM_BIN/llvm-as" \
    | "$LLVM_BIN/llc" "${LLC_ATTRS[@]}" \
        -filetype=obj -relocation-model=pic -O3 -o "$OUT"
fi

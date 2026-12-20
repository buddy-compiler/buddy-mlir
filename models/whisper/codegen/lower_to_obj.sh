#!/usr/bin/env bash
# Lower one Whisper MLIR module to a relocatable object.
#
# Usage: lower_to_obj.sh <buddy-opt> <llvm-bin-dir> <in.mlir> <out.o> [threads] [llc-attrs...]
#
# By default, runs the standard BLIS/batch-matmul pipeline used by
# TEMPLATE_PARTITION_CAPABLE. When BUDDY_WHISPER_PIPELINE=single_forward is
# set (used by K3 split/KV builds), runs the checked Whisper single-forward
# pipeline with opt-in A100 FP16 IME, fused softmax/GELU, and decode passes.
set -euo pipefail

BUDDY_OPT="$1"
LLVM_BIN="$2"
IN="$3"
OUT="$4"
THREADS="${5:-1}"
shift 4 || true
if [[ $# -gt 0 ]]; then
  shift
fi
LLC_ATTRS=("$@")

if [[ "${BUDDY_WHISPER_PIPELINE:-default}" != "single_forward" ]]; then
  TOSA="builtin.module(func.func(tosa-to-linalg-named),func.func(tosa-to-linalg),func.func(tosa-to-tensor),func.func(tosa-to-arith))"

  "$BUDDY_OPT" "$IN" -simplify-tosa-reshape \
    | "$LLVM_BIN/mlir-opt" -pass-pipeline "$TOSA" \
    | "$BUDDY_OPT" \
        -eliminate-empty-tensors -empty-tensor-to-alloc-tensor \
        -convert-elementwise-to-linalg \
        -one-shot-bufferize=bufferize-function-boundaries \
        -expand-strided-metadata -ownership-based-buffer-deallocation -canonicalize \
        -buffer-deallocation-simplification -bufferization-lower-deallocations -convert-bufferization-to-memref -cse \
        -canonicalize -optimize-allocation-liveness \
        -matmul-vectorization-blis -batchmatmul-optimize \
        -convert-linalg-to-affine-loops -affine-parallelize -convert-vector-to-scf \
        -lower-affine -convert-scf-to-openmp=num-threads="${THREADS}" -cse -memref-expand \
        -arith-expand -convert-vector-to-llvm -convert-arith-to-llvm \
        -finalize-memref-to-llvm -convert-scf-to-cf -convert-cf-to-llvm \
        -llvm-request-c-wrappers -convert-openmp-to-llvm -convert-arith-to-llvm \
        -convert-math-to-llvm -convert-math-to-libm -convert-func-to-llvm \
        -reconcile-unrealized-casts \
    | "$LLVM_BIN/mlir-translate" -mlir-to-llvmir \
    | "$LLVM_BIN/llvm-as" \
    | "$LLVM_BIN/llc" "${LLC_ATTRS[@]}" -filetype=obj -relocation-model=pic -O3 -o "$OUT"
  exit 0
fi

# Only Whisper knows which stages need IME GEMMs and which use decode GEMVs.
stage="${IN##*/}"
pre_buf_opts=()
fusion_opts=()
post_buf_opts=()
compute_opts=()
decode_tb_opts=()
batch_opts=(-batchmatmul-optimize)
affine_fusion_opts=(-affine-loop-fusion)
a100_llc_attrs=()
if [[ "$stage" == kv_step_subgraph.mlir ]]; then
  # Static cache views can have a non-unit inner stride.
  batch_opts=()
fi
if [[ "${BUDDY_WHISPER_IME:-OFF}" == ON && "$stage" != *_forward.mlir &&
      "$stage" != decoder_subgraph.mlir ]]; then
  codegen_dir="$(dirname "$0")/../../../tools/buddy-codegen"
  a100_out="$("${PYTHON:-python3}" -c '
import sys
sys.path.insert(0, sys.argv[1])
from compile_pipeline import a100_llc_args
try:
    print("\n".join(a100_llc_args(sys.argv[2:])))
except ValueError as e:
    sys.exit(f"lower_to_obj.sh: {e}")
' "$codegen_dir" "${LLC_ATTRS[@]}")"
  mapfile -t a100_llc_attrs <<< "$a100_out"
  if [[ "${BUDDY_WHISPER_KV:-OFF}" == ON ]]; then
    # Affine loop fusion can change values in the cached encoder and decoder.
    affine_fusion_opts=()
    pre_buf_opts=(-fuse-attention-softmax -eliminate-large-zero-constants
                  -fuse-matmul-transpose-b)
    fusion_opts=(-fuse-prefill-elementwise)
  fi
  compute_opts=(-expand-strided-metadata -assume-tight-memref-layout
            -lower-vector-softmax-erf=approximate-erf=true -approximate-vector-exp)
  if [[ "$stage" != kv_step_subgraph.mlir ]]; then
    compute_opts+=("-lower-linalg-to-ime=target=k3 a100-fp16=true a100-gemm=true verify-fp16=true"
               -lower-ime=target=k3 -expand-strided-metadata)
  fi
  # Only this pipeline opts into FP32 accumulation for FP16 batch matmuls.
  compute_opts+=("-vectorize-fp16-batch-matmul=vector-size=32")
  if [[ "$stage" == kv_*_subgraph.mlir ]]; then
    post_buf_opts=(-eliminate-memref-copy)
    decode_tb_opts+=("-matmul-transpose-b-vectorization-decode=vector-size=32 unroll=4 n-tile=4")
  fi
fi

"$LLVM_BIN/mlir-opt" "$IN" \
  -pass-pipeline 'builtin.module(func.func(tosa-to-linalg-named,tosa-to-linalg,tosa-to-tensor,tosa-to-arith))' \
  | "$LLVM_BIN/mlir-opt" -test-linalg-transform-patterns=test-decompose-pad-tensor \
  | "$BUDDY_OPT" \
      "${pre_buf_opts[@]}" \
      -arith-expand \
      -eliminate-empty-tensors \
      -convert-elementwise-to-linalg \
      "${fusion_opts[@]}" \
      -empty-tensor-to-alloc-tensor \
      -one-shot-bufferize=bufferize-function-boundaries \
      -ownership-based-buffer-deallocation \
      -buffer-deallocation-simplification \
      -bufferization-lower-deallocations \
      "${post_buf_opts[@]}" \
      "${compute_opts[@]}" \
      "${decode_tb_opts[@]}" \
      -matmul-parallel-vectorization-optimize \
      "${batch_opts[@]}" \
      -convert-linalg-to-affine-loops \
      "${affine_fusion_opts[@]}" \
      -affine-parallelize \
      -lower-affine \
      -canonicalize \
      -convert-scf-to-openmp=num-threads="$THREADS" \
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
  | "$LLVM_BIN/llc" -filetype=obj -relocation-model=pic \
      "${LLC_ATTRS[@]}" "${a100_llc_attrs[@]}" -O3 -o "$OUT"

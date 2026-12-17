#!/usr/bin/env bash
# Lower Kimi-Audio subgraph0.mlir / decode_subgraph0.mlir to an object file.
# Invoked by buddy_add_model (LOWER_SCRIPT) from models/kimi_audio/CMakeLists.txt.
#
# Usage: lower_to_obj.sh <buddy-opt> <llvm-bin-dir> <in.mlir> <out.o> [threads] [llc-attrs...]
set -euo pipefail

BUDDY_OPT="$1"
LLVM_BIN="$2"
IN="$3"
OUT="$4"
shift 4 || true

THREADS=8
if [[ $# -gt 0 ]]; then
  THREADS="$1"
  shift
fi
LLC_ATTRS=("$@")

packed_gemm=()
packed_gemm_ime=()
if grep -q 'buddy.packed_panel' "$IN"; then
  packed_gemm=(-assume-tight-memref-layout "-dequant-matmul-vectorization-packed=rows=4 vector-size=16")
  # Preserve K3 FP32 IME accumulation and the FP16 single-row prefill heads.
  packed_gemm_ime=(-assume-tight-memref-layout
    "-dequant-matmul-vectorization-packed=a100-ime=true vector-size=64")
fi

USE_IME="${BUDDY_KIMI_AUDIO_IME:-OFF}"
if [[ "$USE_IME" != ON && -f "$(dirname "$OUT")/.kimi_audio_ime_enabled" ]]; then
  USE_IME=ON
fi

IS_DECODE=0
if grep -q '@subgraph_decode' "$IN"; then
  IS_DECODE=1
fi

# Lower fused attention's affine.parallel before OpenMP conversion.
gqa_parallel=()
if [[ "$IS_DECODE" == 1 ]] && grep -q 'affine.parallel' "$IN"; then
  gqa_parallel=(-lower-affine)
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

  if [[ "$IS_DECODE" == 1 ]]; then
    "$BUDDY_OPT" "$IN" -simplify-tosa-reshape -silu-fusion \
      | "$LLVM_BIN/mlir-opt" -pass-pipeline "$TOSA_PIPELINE" \
      | "$LLVM_BIN/mlir-opt" -test-linalg-transform-patterns=test-decompose-pad-tensor \
      | "$BUDDY_OPT" \
          -arith-expand \
          -eliminate-empty-tensors \
          -convert-elementwise-to-linalg \
          -empty-tensor-to-alloc-tensor \
          -one-shot-bufferize=bufferize-function-boundaries \
          -expand-strided-metadata \
          -ownership-based-buffer-deallocation \
          -buffer-deallocation-simplification \
          -bufferization-lower-deallocations \
          -eliminate-memref-copy \
          -assume-tight-memref-layout \
          "-dequant-matmul-vectorization-decode=vector-size=64 widen-packed-fma=true max-block-columns=64 k-block=${BUDDY_KIMI_AUDIO_DECODE_K_BLOCK:-0}" \
          -matmul-vectorization-decode=vector-size=64 \
          -batch-matmul-vectorization-decode=vector-size=64 \
          -batchmatmul-transpose-b-vectorization=vector-size=64 \
          -lower-linalg-to-vir=exp-only=true \
          -lower-vir-to-vector \
          -approximate-vector-exp \
          -convert-linalg-to-loops \
          "${gqa_parallel[@]}" \
          "-convert-scf-to-openmp=num-threads=${THREADS}" \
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
    "$BUDDY_OPT" "$IN" -simplify-tosa-reshape -silu-fusion \
      | "$LLVM_BIN/mlir-opt" -pass-pipeline "$TOSA_PIPELINE" \
      | "$LLVM_BIN/mlir-opt" -test-linalg-transform-patterns=test-decompose-pad-tensor \
      | "$BUDDY_OPT" \
          -fuse-prefill-elementwise \
          -arith-expand \
          -eliminate-empty-tensors \
          -convert-elementwise-to-linalg \
          -fuse-prefill-elementwise \
          -empty-tensor-to-alloc-tensor \
          -one-shot-bufferize=bufferize-function-boundaries \
          -expand-strided-metadata \
          -ownership-based-buffer-deallocation \
          -buffer-deallocation-simplification \
          -bufferization-lower-deallocations \
          "${packed_gemm_ime[@]}" \
          -staticize-memref-layout \
          '-lower-linalg-to-ime=target=k3 a100-fp16=true a100-gemm=true gemm-panel-width=32' \
          '-lower-ime=target=k3' \
          -expand-strided-metadata \
          -assume-tight-memref-layout \
          -dequant-matmul-vectorization-decode=vector-size=64 \
          -matmul-vectorization-decode=vector-size=64 \
          '-matmul-vectorization-blis=vector-size=64 target-vlen-bits=1024' \
          -batchmatmul-optimize \
          -batchmatmul-transpose-b-vectorization=vector-size=64 \
          -lower-linalg-to-vir=exp-only=true \
          -lower-vir-to-vector \
          -approximate-vector-exp \
          -convert-linalg-to-affine-loops \
          -affine-parallelize \
          -lower-affine \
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
  fi
else
  # On native x86, process adjacent INT8 columns over short groups of K rows.
  # Keep RVV blocking opt-in until it has been benchmarked on the board.
  dequant_width=32
  decode_k_block=0
  decode_max_block_columns=2048
  bitcode=("$LLVM_BIN/llvm-as")
  if [[ "$(uname -m)" == x86_64 && "${LLC_ATTRS[*]}" == "-mcpu=native" ]] &&
      grep -qE 'func.func .*tensor<[0-9]+x[0-9]+xi8>' "$IN"; then
    dequant_width=64
    # The 18944-column FFN projections need 2368 columns per eight-way tile.
    decode_max_block_columns=4096
    decode_k_block=4
    bitcode=("$LLVM_BIN/opt" -O2)
  fi
  if [[ "$IS_DECODE" == 1 ]]; then
    "$BUDDY_OPT" "$IN" -simplify-tosa-reshape \
      | "$LLVM_BIN/mlir-opt" -pass-pipeline "$TOSA_PIPELINE" \
      | "$LLVM_BIN/mlir-opt" -test-linalg-transform-patterns=test-decompose-pad-tensor \
      | "$BUDDY_OPT" \
          -arith-expand \
          -eliminate-empty-tensors \
          -convert-elementwise-to-linalg \
          -empty-tensor-to-alloc-tensor \
          -one-shot-bufferize=bufferize-function-boundaries \
          -expand-strided-metadata \
          -ownership-based-buffer-deallocation \
          -buffer-deallocation-simplification \
          -bufferization-lower-deallocations \
          -eliminate-memref-copy \
          -assume-tight-memref-layout \
          "-dequant-matmul-vectorization-decode=vector-size=${dequant_width} max-block-columns=${decode_max_block_columns} k-block=${BUDDY_KIMI_AUDIO_DECODE_K_BLOCK:-$decode_k_block}" \
          -matmul-vectorization-decode=vector-size=32 \
          -batch-matmul-vectorization-decode=vector-size=32 \
          -convert-linalg-to-loops \
          "${gqa_parallel[@]}" \
          "-convert-scf-to-openmp=num-threads=${THREADS}" \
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
      | "${bitcode[@]}" \
      | "$LLVM_BIN/llc" "${LLC_ATTRS[@]}" \
          -filetype=obj -relocation-model=pic -O3 -o "$OUT"
  else
    "$BUDDY_OPT" "$IN" -simplify-tosa-reshape \
      | "$LLVM_BIN/mlir-opt" -pass-pipeline "$TOSA_PIPELINE" \
      | "$LLVM_BIN/mlir-opt" -test-linalg-transform-patterns=test-decompose-pad-tensor \
      | "$BUDDY_OPT" \
          -arith-expand \
          -eliminate-empty-tensors \
          -convert-elementwise-to-linalg \
          -empty-tensor-to-alloc-tensor \
          -one-shot-bufferize=bufferize-function-boundaries \
          -expand-strided-metadata \
          -ownership-based-buffer-deallocation \
          -buffer-deallocation-simplification \
          -bufferization-lower-deallocations \
          "${packed_gemm[@]}" \
          -matmul-vectorization-blis=vector-size=32 \
          -batchmatmul-optimize \
          -convert-linalg-to-affine-loops \
          -affine-parallelize \
          -lower-affine \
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
      | "${bitcode[@]}" \
      | "$LLVM_BIN/llc" "${LLC_ATTRS[@]}" \
          -filetype=obj -relocation-model=pic -O3 -o "$OUT"
  fi
fi

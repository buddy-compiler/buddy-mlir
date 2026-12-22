#!/usr/bin/env bash
# Lower a PaddleOCR-VL graph to a relocatable object file.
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
if [[ "${BUDDY_GRAPH_KIND:-subgraph}" == forward ]]; then
  "$BUDDY_OPT" "$IN" -llvm-request-c-wrappers -expand-strided-metadata \
    -lower-affine -convert-arith-to-llvm -finalize-memref-to-llvm \
    -convert-func-to-llvm -reconcile-unrealized-casts \
    | "$LLVM_BIN/mlir-translate" -mlir-to-llvmir \
    | "$LLVM_BIN/llc" "${LLC_ATTRS[@]}" -filetype=obj -relocation-model=pic -O0 -o "$OUT"
  exit
fi

# Match the single-forward pipeline unless the spec selects K3 FP16.
tosa="builtin.module(func.func(tosa-to-linalg-named,tosa-to-linalg,tosa-to-tensor,tosa-to-arith))"
fusion=()
before_buffer=()
metadata=()
compute=(-matmul-parallel-vectorization-optimize -convert-linalg-to-affine-loops
         -affine-loop-fusion -affine-parallelize -lower-affine -convert-scf-to-openmp)

if [[ "$USE_IME" == ON ]]; then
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
  LLC_ATTRS+=("${a100_llc_attrs[@]}")
  tosa="builtin.module(func.func(tosa-to-linalg-named),func.func(tosa-to-linalg),func.func(tosa-to-tensor),func.func(tosa-to-arith))"
  fusion=(-fuse-attention-softmax -fuse-prefill-elementwise=same-shape-only=true)
  before_buffer=(-fuse-prefill-elementwise=same-shape-only=true
                 -eliminate-large-zero-constants -fuse-matmul-transpose-b)
  metadata=(-expand-strided-metadata)
  ime="-lower-linalg-to-ime=target=k3 a100-fp16=true a100-gemm=true verify-fp16=true"
  case "${BUDDY_STAGE:?missing graph stage}" in
    prefill)
      layout=-staticize-memref-layout
      ime+=" fuse-attention=true patch-embedding=true"
      loops=(-convert-linalg-to-affine-loops -affine-parallelize -lower-affine)
      ;;
    decode)
      # Preserve per-layer cache offsets and keep reductions serial.
      layout=-assume-tight-memref-layout
      loops=(-convert-linalg-to-loops)
      ;;
    *) echo "Unknown PaddleOCR stage: $BUDDY_STAGE" >&2; exit 1 ;;
  esac
  compute=("$layout" "$ime" -lower-ime=target=k3
           -lower-vector-softmax-erf=approximate-erf=true
           "-matmul-transpose-b-vectorization-decode=vector-size=32 unroll=2 n-tile=4"
           -expand-strided-metadata -matmul-vectorization-decode=vector-size=64
           "-matmul-vectorization-blis=vector-size=64 target-vlen-bits=1024"
           -batchmatmul-optimize=vector-size=64
           "-batchmatmul-transpose-b-vectorization=vector-size=64 parallel=true"
           -approximate-vector-exp "${loops[@]}" "-convert-scf-to-openmp=num-threads=$THREADS")
fi

if [[ "$USE_IME" == ON ]]; then
  "$BUDDY_OPT" "$IN" -simplify-tosa-reshape -silu-fusion |
    "$LLVM_BIN/mlir-opt" -pass-pipeline "$tosa"
else
  "$LLVM_BIN/mlir-opt" "$IN" -pass-pipeline "$tosa"
fi | "$LLVM_BIN/mlir-opt" -test-linalg-transform-patterns=test-decompose-pad-tensor \
  | "$BUDDY_OPT" "${fusion[@]}" \
      -arith-expand -eliminate-empty-tensors -convert-elementwise-to-linalg \
      "${before_buffer[@]}" -empty-tensor-to-alloc-tensor \
      -one-shot-bufferize=bufferize-function-boundaries "${metadata[@]}" \
      -ownership-based-buffer-deallocation -buffer-deallocation-simplification \
      -bufferization-lower-deallocations "${compute[@]}" \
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

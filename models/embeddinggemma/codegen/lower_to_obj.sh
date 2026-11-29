#!/usr/bin/env bash
# single_forward lowering with BLIS-style matmul and pre-OpenMP canonicalization.
# Remove one-trip parallel loops and combine directly nested parallel loops
# so a unit batch dimension does not hide the useful work from OpenMP.
# CMake passes the spec's num_threads to both graph and IME lowering.
# As in the other BLIS model pipelines, omit affine-loop-fusion: combining it
# with the BLIS rewrite produces non-finite embeddings for this graph.
# Usage: lower_to_obj.sh <buddy-opt> <llvm-bin-dir> <in.mlir> <out.o> [threads] [llc-attrs...]
# Environment: PYTHON and BUDDY_MODEL_SPEC are supplied by buddy_add_model.
set -euo pipefail
BUDDY_OPT="$1"; LLVM_BIN="$2"; IN="$3"; OUT="$4"
THREADS="${5:-1}"
shift 4
if [[ $# -gt 0 ]]; then
  shift
fi
LLC_ATTRS=("$@")
CODEGEN="$(dirname "$0")/../../../tools/buddy-codegen"
: "${BUDDY_MODEL_SPEC:?buddy_add_model must supply BUDDY_MODEL_SPEC}"
VARIANT="$("${PYTHON:-python3}" -c 'import json, sys; print(json.load(open(sys.argv[1])).get("variant", "f32"))' "$BUDDY_MODEL_SPEC")"
KERNELS="$(dirname "$IN")/embeddinggemma_ime.mlir"
K3_TENSOR_PASSES=()
K3_BUFFER_PASSES=()
A100_LLC_ATTRS=()
if [[ "$VARIANT" == fp16_comp3 ]]; then
  if [[ ! -s "$KERNELS" ]]; then
    echo "lower_to_obj.sh: fp16_comp3 requires $KERNELS" >&2
    exit 1
  fi
  MATH_TRANSFORMS="$(dirname "$0")/tanh-approx.mlir"
  K3_TENSOR_PASSES=(
    "-transform-preload-library=transform-library-paths=$MATH_TRANSFORMS"
    -linalg-inline-scalar-operands
    -transform-interpreter=entry-point=__flatten_scalar_muls
  )
  K3_OPTION_LINES="$("${PYTHON:-python3}" -c '
import sys
sys.path.insert(0, sys.argv[1])
from compile_pipeline import a100_llc_args, kernels_lower_vir
try:
    llc_args = sys.argv[2:]
    print(kernels_lower_vir(llc_args), *a100_llc_args(llc_args), sep="\n")
except ValueError as e:
    sys.exit(f"lower_to_obj.sh: {e}")
' "$CODEGEN" "${LLC_ATTRS[@]}")"
  # The first option lowers VIR. The remaining options target the A100 in llc.
  mapfile -t K3_OPTIONS <<< "$K3_OPTION_LINES"
  A100_LLC_ATTRS=("${K3_OPTIONS[@]:1}")
  K3_BUFFER_PASSES=(
    -transform-interpreter
    -lower-linalg-to-vir=elementwise-ops=math.exp,math.tanh
    "${K3_OPTIONS[0]}"
    -polynomial-approximate-math=ops=tanh
    -approximate-vector-exp
  )
elif [[ "$VARIANT" != f32 ]]; then
  echo "lower_to_obj.sh: unsupported variant $VARIANT" >&2
  exit 1
fi
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

TOSA="builtin.module(func.func(tosa-to-linalg-named, tosa-to-linalg, tosa-to-tensor, tosa-to-arith))"

"$LLVM_BIN/mlir-opt" "$IN" -pass-pipeline "$TOSA" \
  | "$LLVM_BIN/mlir-opt" -test-linalg-transform-patterns=test-decompose-pad-tensor \
  | "$BUDDY_OPT" \
      -arith-expand -eliminate-empty-tensors -convert-elementwise-to-linalg \
      -linalg-fold-into-elementwise \
      "${K3_TENSOR_PASSES[@]}" \
      -empty-tensor-to-alloc-tensor \
      -one-shot-bufferize=bufferize-function-boundaries \
      -ownership-based-buffer-deallocation \
      -buffer-deallocation-simplification -bufferization-lower-deallocations \
      -matmul-vectorization-blis -batchmatmul-optimize \
      "${K3_BUFFER_PASSES[@]}" -cse \
      -convert-linalg-to-affine-loops \
      -affine-parallelize -lower-affine -canonicalize \
      -optimize-allocation-liveness \
      "-convert-scf-to-openmp=num-threads=${THREADS}" -convert-linalg-to-loops -convert-vector-to-scf \
      -expand-strided-metadata -lower-affine -cse -convert-vector-to-llvm \
      -memref-expand -convert-arith-to-llvm -finalize-memref-to-llvm \
      -convert-scf-to-cf -convert-cf-to-llvm -llvm-request-c-wrappers \
      -convert-openmp-to-llvm -convert-arith-to-llvm -convert-math-to-llvm \
      -convert-math-to-libm -convert-ub-to-llvm -convert-func-to-llvm \
      -reconcile-unrealized-casts \
  | "$LLVM_BIN/mlir-translate" -mlir-to-llvmir -o "$TMP/subgraph.ll"

if [[ "$VARIANT" == f32 ]]; then
  "$LLVM_BIN/llvm-as" "$TMP/subgraph.ll" -o - \
    | "$LLVM_BIN/llc" "${LLC_ATTRS[@]}" \
        -filetype=obj -relocation-model=pic -O3 -o "$OUT"
  exit 0
fi

# Reuse the shared IME pipeline up to LLVM IR, then compile one linked module.
"${PYTHON:-python3}" -c '
import shlex, sys
sys.path.insert(0, sys.argv[1])
from compile_pipeline import build_stages, run_pipeline
stages = build_stages("kernels_ime", int(sys.argv[6]), shlex.join(sys.argv[7:]))
stop = next(i for i, (tool, _) in enumerate(stages) if tool == "llvm-as")
run_pipeline(stages[:stop], sys.argv[4], sys.argv[5], sys.argv[2], sys.argv[3])
' "$CODEGEN" "$BUDDY_OPT" "$LLVM_BIN" "$KERNELS" "$TMP/kernels.ll" "$THREADS" "${LLC_ATTRS[@]}"
"$LLVM_BIN/llvm-link" "$TMP/subgraph.ll" "$TMP/kernels.ll" -o "$TMP/all.bc"
"$LLVM_BIN/llc" "${LLC_ATTRS[@]}" "${A100_LLC_ATTRS[@]}" \
    -filetype=obj -relocation-model=pic -O3 -o "$OUT" "$TMP/all.bc"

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

TOSA_PIPELINE="builtin.module(func.func(tosa-to-linalg-named, tosa-to-linalg, tosa-to-tensor, tosa-to-arith))"

if [[ "$USE_IME" == ON ]]; then
  CODEGEN="$(dirname "$0")/../../../tools/buddy-codegen"
  exec "${PYTHON:-python3}" - "$CODEGEN" "$BUDDY_OPT" "$LLVM_BIN" "$IN" "$OUT" \
    "$THREADS" "${LLC_ATTRS[@]}" <<'PYTHON'
import json
import os
import sys

_, codegen, opt, llvm, source, output, threads, *attrs = sys.argv
sys.path.insert(0, codegen)
from compile_pipeline import build_ime_graph_stages, run_pipeline

with open(os.environ["BUDDY_MODEL_SPEC"]) as f:
    spec = json.load(f)
stage = os.environ["BUDDY_STAGE"]
options = spec["ime_stages"][stage]
if stage == "decode" and (
    options.get("layout") != "tight" or options.get("affine_parallel") is not False
):
    sys.exit("KV decode requires descriptor offsets and serial reductions")
if os.environ.get("BUDDY_PADDLEOCR_NO_AFFINE") == "ON":
    options = dict(options, layout="tight", affine_parallel=False)
run_pipeline(build_ime_graph_stages(options, int(threads), attrs), source, output, opt, llvm)
PYTHON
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

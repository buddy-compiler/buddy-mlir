#!/usr/bin/env bash
# Lower one MLIR file of LTX-Video to a relocatable object. Invoked by
# buddy_add_model (LOWER_SCRIPT) for the forward and the subgraph of a stage.
#
# The ops of a subgraph go through VIR as in models/yolov8:
# - the reductions are generalized, so that they are fused with the elementwise
#   ops of their operand (the squares of a norm);
# - empty tensors are eliminated after the fusion: the parts of a concatenation
#   are written in place;
# - exp and tanh are vector polynomials, not calls of libm for each element;
# - sums may be reordered, as those of PyTorch.
# The kernels of all stages (ltx_kernels.mlir, next to the input) are linked
# into the object of the subgraph of LTX_KERNELS_STAGE.
#
# Usage: lower_to_obj.sh <buddy-opt> <llvm-bin-dir> <in.mlir> <out.o> [threads] [llc-attrs...]
set -euo pipefail
BUDDY_OPT="$1"; LLVM_BIN="$2"; IN="$3"; OUT="$4"
THREADS="${5:-8}"
shift 4
[[ $# -gt 0 ]] && shift
LLC_ATTRS=("$@")
HERE="$(cd "$(dirname "$0")" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

VIR="$("${PYTHON:-python3}" -c 'import sys; sys.path.insert(0, sys.argv[1]); from compile_pipeline import kernels_vir_passes; print("\n".join(kernels_vir_passes(sys.argv[2:])))' "$HERE/../../../tools/buddy-codegen" "${LLC_ATTRS[@]}")"
VIR_PASSES=()
while IFS= read -r pass; do
  VIR_PASSES+=("$pass")
done <<< "$VIR"

TOSA="builtin.module(func.func(tosa-to-linalg-named, tosa-to-linalg, tosa-to-tensor, tosa-to-arith))"
BUFFERIZE="bufferize-function-boundaries"
if [[ "${BUDDY_GRAPH_KIND:-}" == "subgraph" ]]; then
  # The import declares the layouts of the arguments that are not contiguous.
  BUFFERIZE+=" function-boundary-type-conversion=identity-layout-map"
fi
# Each buffer is freed after its last use, not at the end of the function: the
# VAE decoder would hold all its activations at once.
DEALLOCATE=(-ownership-based-buffer-deallocation -canonicalize
  -buffer-deallocation-simplification -bufferization-lower-deallocations
  -cse -canonicalize -optimize-allocation-liveness)
COPIES="builtin.module(func.func(convert-strided-memref-copy-to-linalg))"
"$LLVM_BIN/mlir-opt" "$IN" -pass-pipeline "$TOSA" \
  | "$BUDDY_OPT" \
      -linalg-fold-unit-extent-dims -canonicalize \
      -arith-expand -convert-elementwise-to-linalg -linalg-generalize-named-ops \
      -linalg-fuse-elementwise-ops -linalg-fold-unit-extent-dims \
      -eliminate-empty-tensors \
      -empty-tensor-to-alloc-tensor \
      "-one-shot-bufferize=$BUFFERIZE" \
      -canonicalize -cse -canonicalize \
  | "$BUDDY_OPT" "${DEALLOCATE[@]}" \
  | "$BUDDY_OPT" -pass-pipeline "$COPIES" \
  | "$BUDDY_OPT" \
      -lower-linalg-to-vir "${VIR_PASSES[@]}" \
      -polynomial-approximate-math=ops=exp,tanh \
      -scf-forall-to-parallel \
      -convert-linalg-to-affine-loops -affine-parallelize -lower-affine \
      "-convert-scf-to-openmp=num-threads=$THREADS" \
      -convert-linalg-to-loops -convert-vector-to-scf \
      -expand-strided-metadata -lower-affine -cse \
      -convert-vector-to-llvm=reassociate-fp-reductions \
      -memref-expand -convert-arith-to-llvm -finalize-memref-to-llvm \
      -convert-scf-to-cf -convert-cf-to-llvm -llvm-request-c-wrappers \
      -convert-openmp-to-llvm -convert-arith-to-llvm -convert-math-to-llvm \
      -convert-math-to-libm -convert-func-to-llvm -reconcile-unrealized-casts \
  | "$LLVM_BIN/mlir-translate" -mlir-to-llvmir -o "$TMP/graph.ll"

KERNELS="$(dirname "$IN")/ltx_kernels.mlir"
if [[ "${BUDDY_GRAPH_KIND:-}" == "subgraph" \
      && "${BUDDY_STAGE:-}" == "${LTX_KERNELS_STAGE:-dit_block}" ]]; then
  bash "$HERE/lower_kernels.sh" "$BUDDY_OPT" "$LLVM_BIN" "$KERNELS" \
    "$TMP/kernels.ll" "$THREADS"
  if grep -q '"ime\.intr' "$KERNELS"; then
    # The matrix engine of the A100 cores: their llc options on top of the
    # build's, which must be of their VLEN (BUDDY_RISCV_VLEN=1024).
    A100="$("${PYTHON:-python3}" -c 'import sys; sys.path.insert(0, sys.argv[1]); from compile_pipeline import a100_llc_args; print("\n".join(a100_llc_args(sys.argv[2:])))' "$HERE/../../../tools/buddy-codegen" "${LLC_ATTRS[@]}")"
    while IFS= read -r attr; do
      LLC_ATTRS+=("$attr")
    done <<< "$A100"
  fi
  "$LLVM_BIN/llvm-link" "$TMP/graph.ll" "$TMP/kernels.ll" -o "$TMP/graph.bc"
else
  "$LLVM_BIN/llvm-as" "$TMP/graph.ll" -o "$TMP/graph.bc"
fi
"$LLVM_BIN/llc" "${LLC_ATTRS[@]}" -filetype=obj -relocation-model=pic -O3 \
  -o "$OUT" "$TMP/graph.bc"

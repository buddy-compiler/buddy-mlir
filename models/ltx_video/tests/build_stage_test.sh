#!/usr/bin/env bash
# Cross-compile the stage of a stage_test.py directory: <dir>/stage_test
# (static). Usage: build_stage_test.sh <buddy build dir> <llvm bin dir>
#   <riscv gnu toolchain> <stage> <dir> [threads]
set -euo pipefail
B="$1"; L="$2"; TC="$3"; STAGE="$4"; D="$5"; N="${6:-8}"
H="$(cd "$(dirname "$0")" && pwd)"
X=(--target=riscv64-unknown-linux-gnu "--sysroot=$TC/sysroot" "--gcc-toolchain=$TC")
A=(-mtriple=riscv64 -target-abi=lp64d -mattr=+m,+a,+f,+d,+c,+v)
if grep -q '"ime\.intr' "$D/ltx_kernels.mlir"; then # the K3 A100 cores
  A+=(-mattr=+zfh,+zvfh,+zvl1024b -riscv-v-vector-bits-max=1024)
fi
rm -f "$D"/*.o "$D/stage_test"
pids=()
for k in forward subgraph; do
  BUDDY_STAGE="$STAGE" BUDDY_GRAPH_KIND=$k LTX_KERNELS_STAGE="$STAGE" \
    bash "$H/../codegen/lower_to_obj.sh" "$B/bin/buddy-opt" "$L" \
    "$D/${STAGE}_$k.mlir" "$D/$k.o" "$N" "${A[@]}" &
  pids+=($!)
done
"$L/clang" "${X[@]}" -O2 -fPIC -c "$H/../../../runtime/threadpool/BuddyThreadPool.c" -o "$D/tp.o" &
pids+=($!)
"$L/clang" "${X[@]}" -O2 -fPIC -c "$H/../../../runtime/spacemit/BuddySpacemitTcm.c" -o "$D/tcm.o" &
pids+=($!)
"$L/clang++" "${X[@]}" -O2 -march=rv64gc "-DSTAGE=$STAGE" -c "$H/stage_test.cpp" -o "$D/t.o" &
pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done
"$L/clang++" "${X[@]}" -static "$D"/{t,forward,subgraph,tp,tcm}.o -o "$D/stage_test" -lpthread -lm

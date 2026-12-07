#!/bin/bash
# Experiment B (compiler half) for buddy-mlir issue #1036:
# pass-level profiling of two real MLIR compilation pipelines,
#   (1) Buddy Compiler model build (Qwen3-1.7B w4g32 RAX for SpacemiT K3),
#   (2) Triton-RISCV kernel compilation (matmul, softmax),
# with MLIR pass timing / action profiling, LLVM -time-passes / --time-trace,
# Triton's compilation listener, py-spy / cProfile, and Perfetto SQL.
#
# Reproduces every measurement from the *existing* builds; nothing in the
# build trees is modified (inputs are copied, outputs go to $W/out).
# Usage (on the x86 host that holds the builds):
#   W=<work dir> bash run_all.sh
#   SKIP_FRONTEND=1 ...   skip the 2 x ~80 s Python frontend runs
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
S=$HERE/scripts
export W=${W:-$HERE}
export BS=${BS:-$HOME/buddy/buddy-mlir}         # Buddy source + build/
export TR=${TR:-$HOME/triton-riscv}             # Triton-RISCV checkout
export PV=${PV:-$HOME/profiling/venv}           # venv: perfetto, py-spy
BPY=${BPY:-$HOME/buddy/.venv/bin/python}
TPY=$TR/.venv/bin/python
MODEL_DIR=$BS/build/models/deepseek_r1               # ninja target dir
LLC_ATTRS="-march=riscv64 -mattr=+m,+d,+v,+zfh,+zvfh -mtriple=riscv64-unknown-linux-gnu -mattr=+v,+zvl1024b -riscv-v-vector-bits-max=1024"
OUT=$W/out; ART=$W/artifacts
mkdir -p "$OUT" "$ART"/{buddy,triton,perfetto} "$W/inputs/buddy"
# shared machine: cap thread pools, never touch the GPU
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=
log() { echo "[run_all $(date +%T)] $* | loadavg $(cut -d' ' -f1-3 /proc/loadavg)"; }

# 0. tools venv -------------------------------------------------------------
if [ ! -x "$PV/bin/py-spy" ]; then
  python3 -m venv "$PV" && "$PV/bin/pip" install -q perfetto py-spy
fi
bash "$S/env_info.sh" > "$ART/env.txt" 2>&1

# 1. Buddy: copy inputs (read-only use of the build tree) ---------------------
log "copy Buddy inputs"
cp -p "$MODEL_DIR"/*-w4g32.mlir "$MODEL_DIR/generated/config.json" \
      "$MODEL_DIR/generated/deepseek_r1.mlir" "$W/inputs/buddy/"
cp -p "$BS/build/.ninja_log" "$W/inputs/buddy/ninja_log.txt"

# 2. Buddy: whole-build stage breakdown from the ninja log ------------------
log "ninja log -> trace"
$BPY "$S/ninja_log_to_trace.py" "$W/inputs/buddy/ninja_log.txt" \
  --trace "$OUT/ninja_trace.json" --table "$ART/buddy/ninja_stage_table.md"

# 3. Buddy Stage 2 (MLIR -> .o): every tool invocation separately, 3 repeats
log "Buddy stage-2 per-tool timing"
rm -rf "$OUT/buddy_stages"
$BPY "$S/buddy_stages.py" --buddy-src "$BS" --config "$W/inputs/buddy/config.json" \
  --mlir-dir "$W/inputs/buddy" --out-dir "$OUT/buddy_stages" \
  --buddy-opt "$BS/build/bin/buddy-opt" --llvm-tools-dir "$BS/llvm/build/bin" \
  --llc-attrs "$LLC_ATTRS" --repeat 3 > "$OUT/buddy_stages.log"
# identical objects to the build? (compare .text sizes; .o embed no paths)
for o in "$OUT"/buddy_stages/*/s*_llc.o; do
  e=$(basename "$(dirname "$o")"); b=$e.o
  [ -f "$MODEL_DIR/$b" ] && echo "$e: rerun $(stat -c%s "$o") B, build $(stat -c%s "$MODEL_DIR/$b") B, cmp: $(cmp -s "$o" "$MODEL_DIR/$b" && echo identical || echo differs)"
done > "$ART/buddy/objects_vs_build.txt"

# 4. Buddy pass-level profiling (MLIR timing / actions, llc time-passes/trace)
log "Buddy pass-level profiling"
rm -rf "$OUT/buddy_pass"
$BPY "$S/buddy_pass_profile.py" --stages-dir "$OUT/buddy_stages" \
  --out-dir "$OUT/buddy_pass" --repeat 3 > "$OUT/buddy_pass.log"

# 5. Buddy Stage 1 (Python frontend): py-spy + cProfile ----------------------
if [ -z "${SKIP_FRONTEND:-}" ]; then
  log "Buddy frontend (import_model.py) profiling"
  bash "$S/buddy_frontend_profile.sh" > "$OUT/frontend_job.log" 2>&1
fi

# 6. Triton-RISCV: cold vs cache hit, stage + tool timing, env-var checks ----
log "Triton-RISCV compile profiling"
T=$OUT/triton; rm -rf "$T"; mkdir -p "$T"
# cold = fresh cache dir (3 repeats, the first also captures tool inputs);
# warm = new process on the cache filled by cold1 (3 repeats)
for i in 1 2 3; do
  cap=(); [ $i = 1 ] && cap=(--capture-dir "$T/capture")
  (cd "$W" && TRITON_CACHE_DIR=$T/cache$i $TPY "$S/triton_compile_profile.py" \
     --run cold$i --out-dir "$T" "${cap[@]}") > "$T/cold$i.log" 2>&1
done
for i in 1 2 3; do
  (cd "$W" && TRITON_CACHE_DIR=$T/cache1 $TPY "$S/triton_compile_profile.py" \
     --run warm$i --out-dir "$T") > "$T/warm$i.log" 2>&1
done
$TPY "$S/triton_summary.py" "$T/summary.md" "$T"/cold?.json "$T"/warm?.json > /dev/null
(cd "$W" && TRITON_CACHE_DIR=$T/cache1 $TPY "$S/triton_compile_profile.py" \
   --run warm_cprofile --out-dir "$T" --targets riscv \
   --cprofile "$T/warm.prof") > "$T/warm_cprofile.log" 2>&1
$TPY - "$T/warm.prof" > "$T/warm_cprofile_top.txt" <<'EOF'
import pstats, sys
pstats.Stats(sys.argv[1]).sort_stats("cumulative").print_stats(15)
EOF
# Which upstream Triton debug env vars reach this backend? (fresh caches)
for v in MLIR_ENABLE_TIMING LLVM_ENABLE_TIMING MLIR_ENABLE_DUMP; do
  (cd "$W" && env $v=1 TRITON_CACHE_DIR=$T/cache_$v $TPY "$S/triton_compile_profile.py" \
     --run env_$v --out-dir "$T" --targets riscv) > "$T/env_$v.log" 2>&1
done
(cd "$W" && TRITON_KERNEL_DUMP=1 TRITON_DUMP_DIR=$T/kernel_dump \
   TRITON_SHARED_DUMP_PATH=$T/shared_dump TRITON_CACHE_DIR=$T/cache_dump \
   $TPY "$S/triton_compile_profile.py" --run env_dump --out-dir "$T" \
   --targets riscv) > "$T/env_dump.log" 2>&1
{
  echo "MLIR_ENABLE_TIMING=1: 'Execution time report' blocks in stderr: $(grep -c 'Execution time report' "$T/env_MLIR_ENABLE_TIMING.log")"
  echo "LLVM_ENABLE_TIMING=1: 'timing report' blocks in stderr: $(grep -c 'timing report' "$T/env_LLVM_ENABLE_TIMING.log")"
  echo "MLIR_ENABLE_DUMP=1: 'IR Dump' headers in stderr: $(grep -c 'IR Dump' "$T/env_MLIR_ENABLE_DUMP.log"); distinct passes dumped: $(sed -n 's/.*IR Dump \(Before\|After\) \([A-Za-z]*\).*/\2/p' "$T/env_MLIR_ENABLE_DUMP.log" | sort -u | tr '\n' ',')"
  echo "TRITON_KERNEL_DUMP=1: files: $(find "$T/kernel_dump" -type f | sed 's/.*\.//' | sort | uniq -c | tr -s ' ' | tr '\n' ',')"
  echo "TRITON_SHARED_DUMP_PATH: files: $(ls "$T/shared_dump" | tr '\n' ' ')"
} > "$T/env_checks.txt"
sed -n '/Execution time report/,/Total$/p' "$T/env_MLIR_ENABLE_TIMING.log" | head -40 \
  > "$T/env_MLIR_ENABLE_TIMING.excerpt.txt"
# replay the recorded tool invocations with timing flags
$TPY "$S/triton_replay.py" --run-json "$T/cold1.json" --out-dir "$T/replay" \
  --repeat 5 > "$T/replay.log"

# 7. Perfetto trace_processor SQL --------------------------------------------
log "Perfetto SQL"
"$PV/bin/python" "$S/perfetto_sql.py" --out-dir "$OUT/perfetto" \
  --llc "$OUT/buddy_pass/llc_all.trace.json.gz" \
  --mlir "$OUT/buddy_pass/mlir_actions_all.trace.json.gz" \
  --ninja "$OUT/ninja_trace.json" \
  --triton "$T/cold1.trace.json" \
  --tritonllvm "$T/replay/triton_llvm_all.trace.json.gz" \
  --frontend "$OUT/frontend/frontend_pyspy.trace.json.gz" > "$OUT/perfetto.log" 2>&1

# 8. collect small artifacts ---------------------------------------------------
log "collect artifacts"
gz() { gzip -c "$1" > "$2.gz"; }
cp "$OUT/buddy_stages/"{stages_table.md,stages.json,commands.sh} "$ART/buddy/"
gz "$OUT/buddy_stages/stages_trace.json" "$ART/buddy/stages_trace.json"
gz "$OUT/ninja_trace.json" "$ART/buddy/ninja_trace.json"
cp "$OUT/buddy_pass/"*.{md,txt,json} "$ART/buddy/" 2>/dev/null || true
cp "$OUT/buddy_pass/"*.trace.json.gz "$ART/buddy/"
if [ -d "$OUT/frontend" ]; then
  cp "$OUT/frontend/"{pyspy.log,cprofile.log,frontend_cprofile_top.txt,frontend_pyspy.trace.json.gz} "$ART/buddy/" 2>/dev/null || true
fi
cp "$T/"{cold1,cold2,cold3,warm1,warm2,warm3,warm_cprofile}.{json,log} "$T/"{summary.md,env_checks.txt,env_MLIR_ENABLE_TIMING.excerpt.txt,warm_cprofile_top.txt,replay.log} "$ART/triton/"
gz "$T/cold1.trace.json" "$ART/triton/cold1.trace.json"
cp "$T/replay/"*.txt "$T/replay/triton_llvm_all.trace.json.gz" "$T/replay/replay.md" "$ART/triton/"
mkdir -p "$ART/triton/capture_matmul_rv"; cp "$T/capture/"matmul_rv_* "$ART/triton/capture_matmul_rv/"
cp "$OUT/perfetto/"* "$ART/perfetto/"
# replace the home directory in artifacts by '~' (no user names in outputs)
H=$HOME
U=$(id -un)
find "$ART" -type f ! -name '*.gz' ! -name '*.o' -print0 | xargs -0 sed -i -e "s#$H#~#g" -e "s#\b$U\b#user#g"
for f in $(find "$ART" -name '*.gz'); do
  zcat "$f" | sed -e "s#$H#~#g" -e "s#\b$U\b#user#g" | gzip -c > "$f.tmp" && mv "$f.tmp" "$f"
done
du -sh "$ART"; find "$ART" -size +20M
log "done"

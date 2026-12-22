#!/bin/bash
# Profile Buddy's model "Stage 1" (tools/buddy-codegen/import_model.py:
# PyTorch/HF model -> Buddy graph -> MLIR + weights), the same command as the
# ninja edge models/deepseek_r1/.buddy_import_done, but writing into a scratch
# output directory (the existing build tree is only read).
#   1) py-spy (sampling, 25 Hz)  -> Chrome trace (Perfetto-loadable)
#   2) cProfile (deterministic)  -> .prof + text summary
# The 2.9 GB of exported weights are deleted after each run.
set -euo pipefail
W=${W:-$HOME/profiling/expB_compiler}
BS=${BS:-$HOME/buddy/buddy-mlir}
PY=${PY:-$HOME/buddy/.venv/bin/python}
PYSPY=${PYSPY:-$HOME/profiling/venv/bin/py-spy}
MODEL=${MODEL:-$HOME/buddy/models/Qwen3-1.7B}
OUT=$W/out/frontend
mkdir -p "$OUT"
export PYTHONPATH=$BS/build/python_packages DEEPSEEKR1_MODEL_PATH=$MODEL
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
CMD=("$BS/tools/buddy-codegen/import_model.py" --config "$W/inputs/buddy/config.json")

clean() { rm -f "$1"/*.data "$1"/*.mlir; }

for mode in pyspy cprofile; do
  D=$OUT/run_$mode; rm -rf "$D"; mkdir -p "$D"
  echo "== $mode  $(date -Is)  loadavg: $(cat /proc/loadavg)" | tee "$OUT/$mode.log"
  t0=$(date +%s.%N)
  if [ $mode = pyspy ]; then
    "$PYSPY" record -r 25 -f chrometrace -o "$OUT/frontend_pyspy.trace.json" -- \
      "$PY" "${CMD[@]}" --output-dir "$D" >>"$OUT/$mode.log" 2>&1
  else
    "$PY" -m cProfile -o "$OUT/frontend.prof" "${CMD[@]}" --output-dir "$D" \
      >>"$OUT/$mode.log" 2>&1
  fi
  t1=$(date +%s.%N)
  echo "== $mode wall $(awk "BEGIN{print $t1 - $t0}") s  loadavg: $(cat /proc/loadavg)" | tee -a "$OUT/$mode.log"
  ls -la "$D" >> "$OUT/$mode.log"
  clean "$D"
done
gzip -f "$OUT/frontend_pyspy.trace.json"
"$PY" - "$OUT/frontend.prof" > "$OUT/frontend_cprofile_top.txt" <<'EOF'
import pstats, sys
p = pstats.Stats(sys.argv[1])
p.sort_stats("cumulative").print_stats(45)
p.sort_stats("tottime").print_stats(25)
EOF
echo done

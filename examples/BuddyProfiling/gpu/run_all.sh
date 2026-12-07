#!/usr/bin/env bash
# Experiment A (buddy-mlir issue #1036): reproduce every artifact from a clean checkout.
#
#   ./run_all.sh            # all steps (creates ./venv first if missing)
#   ./run_all.sh torch hta  # only selected steps
#
# Steps: env plain torch perfetto hta plot nsys dual ncu proton intra compare
# Requirements: one NVIDIA GPU (sm80 tested), driver >= CUDA 12.8, nsys and ncu on PATH
# (or under /usr/local/cuda/bin), python3 with venv, internet access for pip and for the
# one-time download of Perfetto's trace_processor_shell.
# Resource limits honoured (shared GPU): < 4 GB device memory, each GPU run lasts seconds,
# <= 8 CPU threads.
set -uo pipefail
cd "$(dirname "$0")"
export PATH="$PATH:/usr/local/cuda/bin"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=8
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
ITERS=${ITERS:-10}
A=artifacts
mkdir -p $A/{env,plain,torch_profiler,perfetto,hta,images,nsys,ncu,proton,compare}

if [ ! -x venv/bin/python ]; then
  bash setup_venv.sh > setup_venv.log 2>&1 || { echo "setup_venv.sh failed, see setup_venv.log"; exit 1; }
fi
. venv/bin/activate || exit 1

STEPS=${*:-env plain torch perfetto hta plot nsys dual ncu proton intra compare}
gpu() { bash scripts/gpu_state.sh "$1" | tee -a $A/env/gpu_state.csv; }
guard() {  # refuse to start if the shared GPU has < 6 GB free
  local used total
  read -r used total < <(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | tr -d ',')
  if [ $((total - used)) -lt 6000 ]; then echo "GPU has < 6 GB free; aborting"; exit 1; fi
}
step() { [[ " $STEPS " == *" $1 "* ]]; }
timed() {  # label cmd...  -> runs cmd, logs wall time, GPU state before/after, pmon+dmon samples
  local label=$1; shift
  guard; gpu "${label}_before"
  # per-process SM% sampling (1 s) so co-tenant activity during the step is on record
  { echo "# cotenant_pids: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')"
    exec nvidia-smi pmon -s u -d 1; } > $A/env/pmon_${label}.txt 2>&1 &
  local pm=$!
  nvidia-smi dmon -s pc -d 1 > $A/env/dmon_${label}.txt 2>&1 &   # power + SM/mem clocks
  local dm=$!
  local t0=$(date +%s.%N)
  "$@"; local rc=$?
  local t1=$(date +%s.%N)
  kill $pm $dm 2>/dev/null; wait $pm $dm 2>/dev/null
  gpu "${label}_after"
  echo "$label,rc=$rc,wall_s=$(awk "BEGIN{printf \"%.2f\", $t1 - $t0}")" | tee -a $A/env/step_times.csv
}
[ -f $A/env/gpu_state.csv ] || echo "label,timestamp,util_pct,mem_used_MiB,mem_total_MiB,n_compute_procs" > $A/env/gpu_state.csv

if step env; then
  bash scripts/env_info.sh > $A/env/env.txt 2>&1
  python -m pip freeze > $A/env/pip_freeze.txt
fi

# 1. no profiler: 3 repetitions (baseline + co-tenant noise)
if step plain; then
  for i in 1 2 3; do
    timed plain_$i python scripts/workload.py --iters $ITERS --json-out $A/plain/run_$i.json \
      > $A/plain/run_$i.log 2>&1
  done
fi

# 2. PyTorch Profiler (Kineto/CUPTI): key_averages tables, chrome trace, overhead
if step torch; then
  timed torch_profiler python scripts/prof_torch.py --iters $ITERS --out $A/torch_profiler \
    > $A/torch_profiler/prof_torch.log 2>&1
fi

# 3. Perfetto trace_processor SQL on the Kineto trace (CPU only)
if step perfetto; then
  python scripts/analyze_perfetto.py $A/torch_profiler/kineto_trace.json --out $A/perfetto \
    > $A/perfetto/analyze_perfetto.log 2>&1
fi

# 4. HTA on the Kineto trace (CPU only)
if step hta; then
  python scripts/analyze_hta.py $A/torch_profiler/kineto_trace.json --out $A/hta \
    > $A/hta/analyze_hta.log 2>&1
fi

# 5. matplotlib timeline / breakdown images from the Kineto trace (CPU only)
if step plot; then
  python scripts/plot_timeline.py $A/torch_profiler/kineto_trace.json --iters $ITERS \
    --out $A/images --csv $A/torch_profiler/kernels_by_phase.csv > $A/images/plot.log 2>&1
fi

# 6. Nsight Systems (+ nsys stats) and an attempt at GPU-metrics sampling
if step nsys; then
  ITERS=$ITERS timed nsys bash scripts/run_nsys.sh $A/nsys
fi

# 6b. Can two CUPTI-based tools run at once? PyTorch Profiler inside nsys (one repetition)
if step dual; then
  mkdir -p $A/dual
  timed dual nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true \
    -o $A/dual/nsys_plus_kineto python scripts/prof_torch.py --iters $ITERS --repeats 1 \
    --no-compile --out $A/dual/torch_profiler > $A/dual/nsys_plus_torch_profiler.log 2>&1
  rm -f $A/dual/nsys_plus_kineto.nsys-rep $A/dual/torch_profiler/kineto_trace.json
fi

# 7. Nsight Compute on one cuBLAS and two Triton GEMM launches
if step ncu; then
  timed ncu bash scripts/run_ncu.sh $A/ncu
fi

# 8. Triton Proton: scopes + launch metadata (tree), python context, trace; PC sampling try
if step proton; then
  timed proton python scripts/prof_proton.py --iters $ITERS --out $A/proton \
    > $A/proton/prof_proton.log 2>&1
  for m in "time/ms,tflop16/s" "avg_time/us,gbyte/s" "time/%" "util"; do
    echo "\$ proton-viewer -m $m $A/proton/expA.hatchet"
    proton-viewer -m "$m" $A/proton/expA.hatchet 2>&1
    echo
  done > $A/proton/proton_viewer.txt
  proton-viewer -m time/ms -d 3 --print-sorted $A/proton/expA_python.hatchet \
    > $A/proton/proton_viewer_python_ctx.txt 2>&1
  timed proton_pcsampling python scripts/prof_proton.py --pcsampling --out $A/proton \
    > $A/proton/pcsampling_attempt.log 2>&1
fi

# 9. Proton intra-kernel instrumentation (per-warp cycles of main loop vs epilogue)
if step intra; then
  timed proton_intra python scripts/proton_intra.py --out $A/proton \
    > $A/proton/proton_intra.log 2>&1
  rm -f $A/proton/intra_mm_bias_gelu_tree_timing*
  proton-viewer -m cycles $A/proton/intra_mm_bias_gelu_tree.hatchet \
    > $A/proton/proton_viewer_intra.txt 2>&1
  proton-viewer -m normalized_cycles $A/proton/intra_mm_bias_gelu_tree.hatchet \
    >> $A/proton/proton_viewer_intra.txt 2>&1
  python scripts/plot_intra.py $A/proton/intra_mm_bias_gelu_trace.chrome_trace \
    --out $A/images/proton_intra_sm_timeline.png >> $A/proton/proton_intra.log 2>&1
fi

# 10. Cross-tool comparison table (+ figure)
if step compare; then
  python scripts/compare.py --art $A --iters $ITERS > $A/compare/compare.log 2>&1
fi
echo "done: $STEPS"

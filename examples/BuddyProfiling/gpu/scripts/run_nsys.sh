#!/usr/bin/env bash
# Nsight Systems: CUDA API + kernel + NVTX + OS-runtime + cuBLAS tracing, then CLI stats.
# CPU IP sampling / context-switch tracing are off (perf_event_paranoid=2 in the container).
set -uo pipefail
OUT=${1:-artifacts/nsys}; ITERS=${ITERS:-10}
mkdir -p "$OUT"
EXPA_TOOL=nsys nsys profile -t cuda,nvtx,osrt,cublas --sample=none --cpuctxsw=none \
  --force-overwrite=true -o "$OUT/expA" \
  python scripts/workload.py --iters "$ITERS" --json-out "$OUT/run_summary.json" \
  > "$OUT/nsys_profile.log" 2>&1
echo "nsys profile exit=$?" >> "$OUT/nsys_profile.log"
REPORTS=cuda_gpu_kern_sum,nvtx_sum,nvtx_kern_sum,nvtx_gpu_proj_sum,cuda_api_sum,cuda_gpu_mem_time_sum
nsys stats -r "$REPORTS" --format csv --output "$OUT/stats" --force-export=true "$OUT/expA.nsys-rep" \
  > "$OUT/nsys_stats_csv.log" 2>&1
nsys stats -r cuda_gpu_kern_sum,nvtx_sum,nvtx_kern_sum --format column \
  "$OUT/expA.sqlite" > "$OUT/nsys_stats.txt" 2>&1
# Also try GPU hardware-metric sampling (needs the same counter permission as ncu).
EXPA_TOOL=nsys_gpumetrics nsys profile -t cuda --sample=none --cpuctxsw=none \
  --gpu-metrics-devices=0 --force-overwrite=true -o "$OUT/expA_gpumetrics" \
  python scripts/workload.py --iters 2 --only gemm_cublas_4096 --no-compile \
  > "$OUT/nsys_gpu_metrics_attempt.log" 2>&1
echo "nsys --gpu-metrics-devices exit=$?" >> "$OUT/nsys_gpu_metrics_attempt.log"

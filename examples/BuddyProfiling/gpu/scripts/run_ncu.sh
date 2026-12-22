#!/usr/bin/env bash
# Nsight Compute: one launch each of the cuBLAS GEMM and the two Triton GEMM kernels
# (4096^3), selected by NVTX range + kernel-name regex, with SOL / roofline / occupancy sections.
set -uo pipefail
OUT=${1:-artifacts/ncu}
mkdir -p "$OUT"
SECTIONS="--section SpeedOfLight --section SpeedOfLight_RooflineChart --section Occupancy \
  --section LaunchStats --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis"
run() {  # name nvtx-range kernel-regex
  local name=$1 range=$2 kre=$3
  echo "\$ ncu --target-processes all --nvtx --nvtx-include \"$range/\" -k regex:\"$kre\" -c 1 $SECTIONS -f -o $OUT/$name python scripts/workload.py --iters 2 --only ${range} --no-compile" \
    > "$OUT/$name.log"
  EXPA_TOOL=ncu ncu --target-processes all --nvtx --nvtx-include "$range/" -k regex:"$kre" -c 1 \
    $SECTIONS -f -o "$OUT/$name" \
    python scripts/workload.py --iters 2 --only "$range" --no-compile >> "$OUT/$name.log" 2>&1
  echo "ncu exit=$?" >> "$OUT/$name.log"
  if [ -f "$OUT/$name.ncu-rep" ]; then
    ncu --import "$OUT/$name.ncu-rep" --page details > "$OUT/$name.details.txt" 2>&1
    ncu --import "$OUT/$name.ncu-rep" --page raw --csv \
      --metrics gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active \
      > "$OUT/$name.raw.csv" 2>&1
  fi
}
run cublas_gemm_4096   gemm_cublas_4096x4096x4096        "gemm|cutlass|xmma"
run triton_tuned_4096  gemm_triton_4096x4096x4096        "matmul_kernel_tuned"
run triton_small_4096  gemm_triton_small_4096x4096x4096  "matmul_kernel_smalltile"

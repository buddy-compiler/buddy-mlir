#!/bin/bash
# Experiment B (RISC-V runtime half): profile Buddy Compiler's buddy-cli (Qwen3-1.7B w4g32 RAX) on the
# SpacemiT K3 with Linux perf. Reproduces steps 1-6 on the board; ~25 min, needs no root.
#
#   copy this directory to the board, e.g.  rsync -a scripts/ <k3-board>:<work dir>/
#   then on the board:                     cd <work dir> && OUT=$PWD/out ./run_all.sh
#
# Inputs (edit common.sh if they live elsewhere): ~/buddy/{buddy-cli-0.1.7.riscv64,
# qwen3_1p7b_k3_w4g32.rax, prompts/buddy_458.txt}. FlameGraph is cloned to ~/profiling/FlameGraph.
# Run nothing else heavy on the board meanwhile (DRAM bandwidth is shared by all cores).
set -u
cd "$(dirname "$0")"
export OUT=${OUT:-$PWD/out}; mkdir -p $OUT
FG=${FG:-$HOME/profiling/FlameGraph}
[ -d $FG ] || git clone --depth 1 https://github.com/brendangregg/FlameGraph $FG
[ -x ./pmu_test ] || gcc -O2 -g -fno-omit-frame-pointer -o pmu_test pmu_test.c
chmod +x *.sh
{ uname -a; grep -m1 PRETTY /etc/os-release; perf version; perf version --build-options | grep -E 'dwarf|unwind|auxtrace|pfm'
  echo "perf_event_paranoid=$(cat /proc/sys/kernel/perf_event_paranoid) kptr_restrict=$(cat /proc/sys/kernel/kptr_restrict) perf_event_mlock_kb=$(cat /proc/sys/kernel/perf_event_mlock_kb)"
  awk -F': *' '/^processor/{p=$2} /^model name/{m=$2} /^marchid/{a=$2} /^mimpid/{print m" marchid="a" mimpid="$2" cpu"p}' /proc/cpuinfo | sort -t' ' -k1,3 -u
  echo "harts: $(grep -c '^processor' /proc/cpuinfo); X100: $(grep -c 'X100' /proc/cpuinfo); A100: $(grep -c 'A100' /proc/cpuinfo)"
  grep -m1 '^isa' /proc/cpuinfo
  free -g | head -n 2; g++ --version | head -n 1; python3 --version; } > $OUT/environment.txt 2>&1

./pmu_discover.sh        # step 1: events X100 vs A100, counters, raw scan, sampling, rvtrace   (~5 min)
./perf_stat_phases.sh    # step 2: perf stat, prefill vs decode, IPC timeline                    (~3 min)
./perf_record.sh         # steps 3-4: perf record fp / cpu-clock / IPC / dwarf, reports, FlameGraphs (~3 min)
./perf_freq_sweep.sh     # observer effect of the sampling rate on the barrier-spin share       (~2 min)
./tp_profile.sh          # step 5 input: BUDDY_THREAD_POOL_PROFILE=1 + symbol table of the model .so
R=3 ./overhead.sh        # step 6: none / perf stat / perf record (perf on X100 or on A100) / TP profile (~8 min)
./rvtrace_probe.sh       # rvtrace follow-up: buffer limit, decode, address filter, A100 (~30 s)
# step 5: correlate perf samples with the thread-pool profile (python3 stdlib only)
python3 ./analyze_perf.py --script $OUT/record/script_fp.txt.gz --ipc $OUT/record/script_ipc.txt.gz \
  --tp $OUT/tpprof/tp_profile.txt --nm $OUT/tpprof/model_so.nm --folded-prefix $OUT/record/kernels > $OUT/analysis_fp.md
cat $OUT/record/kernels_prefill.folded $OUT/record/kernels_decode.folded | $FG/flamegraph.pl --countname cycles \
  --title "buddy-cli Qwen3-1.7B on K3 8xA100: phase > kernel > leaf symbol, cycles:u" --width 1600 > $OUT/record/flame_kernels.svg
echo "done: $OUT"

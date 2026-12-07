#!/bin/bash
# Step 1: PMU discovery on the SpacemiT K3 (X100 cpu0 vs A100 cpu8).
# Output: $OUT/pmu/{perf_list.txt, events_x100_a100.csv, groups.txt, raw_scan.csv, sampling.txt, rvtrace.txt}
# Needs: ./pmu_test (gcc -O2 -g -fno-omit-frame-pointer -o pmu_test pmu_test.c)
set -u
OUT=${OUT:-$PWD/out}; mkdir -p $OUT/pmu; P=$OUT/pmu
ai() { sh -c 'echo 0 > /proc/set_ai_thread && exec "$@"' sh "$@"; }
X100() { taskset -c 0 "$@"; }
A100() { ai taskset -c 8 "$@"; }
state() { echo "## $(date +%T) load: $(cut -d' ' -f1-3 /proc/loadavg)  busy: $(ps -eo pcpu,user,comm --sort=-pcpu --no-headers | awk '$1>5{printf "%s/%s/%s ", $2,$3,$1}')"; }
state | tee $P/state.log

perf list > $P/perf_list.txt 2>&1
ls /sys/bus/event_source/devices > $P/event_sources.txt
for f in /sys/bus/event_source/devices/{cpu,rvtrace}/format/*; do echo "$f: $(cat $f)"; done >> $P/event_sources.txt

# --- 1a. every generic hardware / cache event, one event per run (no multiplexing), user-space only
EVENTS="cycles instructions branches branch-misses stalled-cycles-frontend stalled-cycles-backend
 cache-references cache-misses bus-cycles ref-cycles
 L1-dcache-loads L1-dcache-load-misses L1-dcache-stores L1-dcache-store-misses L1-dcache-prefetches L1-dcache-prefetch-misses
 L1-icache-loads L1-icache-load-misses LLC-loads LLC-load-misses dTLB-loads dTLB-load-misses dTLB-stores dTLB-store-misses
 iTLB-loads iTLB-load-misses"
echo "core,workload,event,count,unit,runtime_pct" > $P/events_x100_a100.csv
for core in X100 A100; do
  for w in "alu 50000000" "stream 1" "branch 20000000"; do
    for ev in $EVENTS; do
      line=$($core perf stat -x, -e $ev:u ./pmu_test $w 2>&1 >/dev/null | grep -v '^#' | grep ",$ev" | head -n 1)
      cnt=$(echo "$line" | cut -d, -f1); unit=$(echo "$line" | cut -d, -f2); pct=$(echo "$line" | cut -d, -f5)
      [ -z "$line" ] && cnt="error"
      echo "$core,${w%% *},$ev,$cnt,$unit,$pct" >> $P/events_x100_a100.csv
    done
  done
done

# --- 1b. how many programmable counters? grow a group of distinct events until it no longer fits
{
for core in X100 A100; do
  for n in 2 3 4 5 6 7 8 9; do
    evs=$(echo branches branch-misses L1-dcache-loads L1-dcache-load-misses L1-dcache-stores L1-icache-load-misses dTLB-loads iTLB-load-misses stalled-cycles-backend | cut -d' ' -f1-$n | sed 's/ /:u,/g'):u
    r=$($core perf stat -x, -e "{cycles:u,instructions:u,$evs}" ./pmu_test alu 20000000 2>&1 >/dev/null | grep -v '^#' | grep -c "not counted")
    echo "$core group cycles+instructions+$n programmable events: not_counted_lines=$r"
  done
  echo "$core 12 events, no group (multiplexed):"
  $core perf stat -e cycles:u,instructions:u,branches:u,branch-misses:u,L1-dcache-loads:u,L1-dcache-load-misses:u,L1-dcache-stores:u,L1-icache-load-misses:u,dTLB-loads:u,iTLB-load-misses:u,stalled-cycles-backend:u,stalled-cycles-frontend:u ./pmu_test stream 1 2>&1 | grep -E "[0-9]|not"
done
} > $P/groups.txt 2>&1

# --- 1c. raw event scan r1..r0xff (user-space) on both cores, stream workload; record non-zero counts
echo "core,raw,count_alu,count_stream" > $P/raw_scan.csv
for core in X100 A100; do
  for i in $(seq 1 255); do
    r=$(printf 'r%x' $i)
    a=$($core perf stat -x, -e $r:u ./pmu_test alu 20000000 2>&1 >/dev/null | grep -v '^#' | head -n 1 | cut -d, -f1)
    s=$($core perf stat -x, -e $r:u ./pmu_test stream 1 2>&1 >/dev/null | grep -v '^#' | head -n 1 | cut -d, -f1)
    echo "$core,$r,$a,$s" >> $P/raw_scan.csv
  done
done
# SBI firmware events (config bit 63 = firmware): 0..21 per the SBI PMU spec (misaligned ld/st, illegal insn, ipi, sfence ...)
for core in X100 A100; do
  for i in 0 1 2 3 4 5 6 7; do
    echo "$core fw$i: $($core perf stat -x, -e cpu/firmware=2,event=$i/u ./pmu_test alu 1000000 2>&1 >/dev/null | grep -v '^#' | head -n 1)"
  done
done > $P/firmware_events.txt 2>&1

# --- 1d. sampling: hardware-event overflow interrupts (sscofpmf) vs the cpu-clock hrtimer, on both cores
{
for core in X100 A100; do
  for ev in "cycles:u -c 1000003|alu 200000000" "instructions:u -c 1000003|alu 200000000" \
            "branch-misses:u -c 10007|branch 20000000" "L1-dcache-load-misses:u -c 1009|stream 1" \
            "L1-dcache-loads:u -c 10007|stream 1" "cpu-clock:u -F 999|alu 200000000"; do
    rm -f $P/s.data
    $core perf record -q -o $P/s.data -e ${ev%%|*} -- ./pmu_test ${ev##*|} > /dev/null 2> $P/s.err
    n=$(perf report -i $P/s.data --stdio --sort sym 2>/dev/null | grep -m1 -oP '# Samples: \K\S+')
    top=$(perf report -i $P/s.data --stdio --sort sym 2>/dev/null | grep -v '^#' | grep -m1 '%' | tr -s ' ')
    echo "$core  -e ${ev%%|*}  (pmu_test ${ev##*|}): samples=${n:-0}  top:${top:- none} $(head -c 200 $P/s.err | tr '\n' ' ')"
  done
done
rm -f $P/s.data $P/s.err
} > $P/sampling.txt 2>&1

# --- 1e. rvtrace (RISC-V trace encoder exposed as a perf AUX PMU), once, as a normal user, no permission
#     work-arounds. It records and decodes partly; see rvtrace_probe.sh for the follow-up.
{
  echo "type=$(cat /sys/bus/event_source/devices/rvtrace/type) nr_addr_filters=$(cat /sys/bus/event_source/devices/rvtrace/nr_addr_filters)"
  ls /sys/bus/event_source/devices/rvtrace/sinks
  echo '$ perf record -e rvtrace//u -- ./pmu_test alu 1000'
  perf record -o $P/rv.data -e rvtrace//u -- ./pmu_test alu 1000 2>&1
  echo '$ perf record -e rvtrace/@tmc_etr0/u -- ./pmu_test alu 1000'
  perf record -o $P/rv.data -e rvtrace/@tmc_etr0/u -- ./pmu_test alu 1000 2>&1
  echo '$ perf stat -e rvtrace//u -- ./pmu_test alu 1000'
  perf stat -e rvtrace//u -- ./pmu_test alu 1000 2>&1
  rm -f $P/rv.data
} > $P/rvtrace.txt 2>&1
state | tee -a $P/state.log

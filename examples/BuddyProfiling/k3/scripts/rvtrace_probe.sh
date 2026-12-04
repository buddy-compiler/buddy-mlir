#!/bin/bash
# Follow-up on the rvtrace PMU (RISC-V trace encoder -> CoreSight TMC sink, perf AUX area) as a normal user.
# No permission work-arounds: the per-user perf mlock limit (perf_event_mlock_kb) is left as it is.
set -u
cd "$(dirname "$0")"; source ./common.sh
R=$OUT/rvtrace; mkdir -p $R; P=$PWD/pmu_test
{
echo "perf_event_mlock_kb=$(cat /proc/sys/kernel/perf_event_mlock_kb)"
echo '### a. AUX buffer of 8 MB'
perf record -e rvtrace//u -m ,8M -o $R/a.data -- $P alu 1000 2>&1 | grep -v frequency | head -n 3
echo '### b. AUX buffer of 256 KB, X100, pmu_test alu 1000000'
perf record -e rvtrace//u -m ,256K -o $R/b.data -- $P alu 1000000 2>&1 | tail -n 1
echo '### c. address filter "filter main @ pmu_test" (default 128 KB AUX), X100'
perf record -e rvtrace//u --filter "filter main @ $P" -o $R/c.data -- $P alu 100000 2>&1 | tail -n 1
echo '### d. as c, on the A100 cores'
./ai_exec.sh perf record -e rvtrace//u --filter "filter main @ $P" -o $R/d.data -- $P alu 100000 2>&1 | tail -n 1
for f in b c d; do
  echo "### decode $f: perf script -F ip,sym,dso | count by symbol"
  perf script -i $R/$f.data -F ip,sym,dso 2> $R/$f.err | grep -v '^RISC-V Trace' | awk '{print $2, $3}' | sort | uniq -c | sort -rn | head -n 4
  echo "  decoder messages (stderr):"; sort $R/$f.err | uniq -c | sort -rn | head -n 3
  echo "  FIFO-overrun lines (stdout): $(perf script -i $R/$f.data 2>/dev/null | grep -c 'FIFO overrun')"
  perf report -i $R/$f.data -D 2>/dev/null | grep -E 'PERF_RECORD_AUX ' | head -n 2
done
echo '### first decoded samples of c'
perf script -i $R/c.data -F ip,sym,addr 2>/dev/null | grep -v '^RISC-V Trace' | head -n 4
echo '### raw trace messages of c (perf report -D)'
perf report -i $R/c.data -D 2>/dev/null | grep -E 'MSG #' | head -n 6
} > $R/rvtrace_probe.txt 2>&1
rm -f $R/*.data
cat $R/rvtrace_probe.txt

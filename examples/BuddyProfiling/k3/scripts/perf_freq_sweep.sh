#!/bin/bash
# Observer-effect check: does the sampling rate change the share of samples in the pool spin loops
# (__kmpc_barrier, worker)? A sample interrupt delays one pool thread; the other 7 then wait for it
# at the next barrier / region end, so a profiler-induced wait shows up as extra barrier spin.
# cycles:u without call chains at 99 / 499 / 1999 Hz, plus cycles:u -g at 1999 Hz; gated as in step 3.
# --sample-cpu also records the CPU of each sample: report_cpu_*.txt shows the workload ran on CPUs 8-15.
set -u
cd "$(dirname "$0")"; source ./common.sh
D=$OUT/sweep; mkdir -p $D
echo "config,prefill_s,decode_tps,samples,barrier_pct,worker_pct,load1" > $D/sweep.csv
for cfg in "F99:-F 99" "F499:-F 499" "F1999:-F 1999" "F1999g:-F 1999 -g"; do
  name=${cfg%%:*}; opts=${cfg#*:}
  rm -f $D/err_$name.txt
  state >> $D/state.log
  gated $D/ctl $D/err_$name.txt perf record -D -1 --control fifo:$D/ctl -o $D/$name.data -e cycles:u --sample-cpu $opts -- \
    ./ai_exec.sh $CLI --model $RAX --prompt "$P458" --max-tokens 586 > /dev/null
  perf report -i $D/$name.data --stdio --no-children --sort sym 2>/dev/null > $D/report_$name.txt
  perf report -i $D/$name.data --stdio --no-children --sort cpu 2>/dev/null | grep '%' > $D/report_cpu_$name.txt  # must be 8-15
  n=$(grep -m1 -oP '# Samples: \K\S+' $D/report_$name.txt)
  b=$(grep -m1 '\] __kmpc_barrier' $D/report_$name.txt | awk '{print $1}')
  w=$(grep -m1 '\] worker$' $D/report_$name.txt | awk '{print $1}')
  echo "$name,$(prefill_s $D/err_$name.txt),$(decode_tps $D/err_$name.txt),$n,$b,$w,$(cut -d' ' -f1 /proc/loadavg)" | tee -a $D/sweep.csv
  rm -f $D/$name.data
done
state >> $D/state.log

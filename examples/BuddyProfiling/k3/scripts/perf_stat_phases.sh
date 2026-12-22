#!/bin/bash
# Step 2: perf stat on buddy-cli (Qwen3-1.7B w4g32, 8 A100 cores), counting only the inference
# window (gated on stderr, see common.sh), whole run and per phase.
#   stat_<N>_<r>.csv     max-tokens N=459 (prefill + 1 step) and 586 (prefill + 128 steps), 2 runs each,
#                        alternating; prefill = run459, decode = run586 - run459 (127 steps)
#   interval_586.csv     perf stat -I 100 time series of the 586 run (IPC timeline)
set -u
cd "$(dirname "$0")"; source ./common.sh
D=$OUT/stat; mkdir -p $D
EV=task-clock,cycles:u,instructions:u,branches:u,branch-misses:u,L1-dcache-loads:u,L1-dcache-load-misses:u,L1-dcache-stores:u,L1-icache-load-misses:u,iTLB-load-misses:u,dTLB-store-misses:u,stalled-cycles-frontend:u,stalled-cycles-backend:u
state | tee -a $D/state.log
for r in 1 2; do
  for N in 459 586; do
    rm -f $D/err_${N}_$r.txt
    gated $D/ctl $D/err_${N}_$r.txt ai perf stat -D -1 --control fifo:$D/ctl -x, -o $D/stat_${N}_$r.csv -e $EV -- \
      $CLI --model $RAX --prompt "$P458" --max-tokens $N > /dev/null
    echo "max-tokens $N run $r: prefill $(prefill_s $D/err_${N}_$r.txt) s, decode $(decode_tps $D/err_${N}_$r.txt) tok/s" | tee -a $D/state.log
    state | tee -a $D/state.log
  done
done
# IPC timeline, 100 ms intervals (counters are disabled until "KV cache:", those intervals print <not counted>)
rm -f $D/err_interval.txt
gated $D/ctl $D/err_interval.txt ai perf stat -D -1 --control fifo:$D/ctl -I 100 -x, -o $D/interval_586.csv \
  -e task-clock,cycles:u,instructions:u,L1-dcache-load-misses:u,stalled-cycles-backend:u -- \
  $CLI --model $RAX --prompt "$P458" --max-tokens 586 > /dev/null
echo "interval run: prefill $(prefill_s $D/err_interval.txt) s, decode $(decode_tps $D/err_interval.txt) tok/s" | tee -a $D/state.log
state | tee -a $D/state.log
python3 ./phase_ipc.py $D | tee $D/phase_ipc.txt

#!/bin/bash
# Step 6: profiler overhead on buddy-cli prefill time and decode tok/s (as printed by buddy-cli).
# Configurations, run round-robin (alternating) R times:
#   none      plain run
#   stat      perf stat with the 13 events of step 2 (perf on the X100 cores)
#   rec       perf record -e cycles:u -F 499 -g          (perf on the X100 cores, as in step 3)
#   rec_ai    same, but perf itself also an AI process   (ai perf record ...: perf shares cores 8-15)
#   tpprof    BUDDY_THREAD_POOL_PROFILE=1
# Not gated (whole run), as a user would run them. perf.data files are deleted after each run.
set -u
cd "$(dirname "$0")"; source ./common.sh
D=$OUT/overhead; mkdir -p $D
R=${R:-3}
EV=task-clock,cycles:u,instructions:u,branches:u,branch-misses:u,L1-dcache-loads:u,L1-dcache-load-misses:u,L1-dcache-stores:u,L1-icache-load-misses:u,iTLB-load-misses:u,dTLB-store-misses:u,stalled-cycles-frontend:u,stalled-cycles-backend:u
ARGS=(--model $RAX --prompt "$P458" --max-tokens 586)
echo "config,run,prefill_s,decode_tps,load1" > $D/overhead.csv
for r in $(seq 1 $R); do
  for c in none stat rec rec_ai tpprof; do
    state >> $D/state.log
    e=$D/err_${c}_$r.txt
    case $c in
      none)   ai $CLI "${ARGS[@]}" > /dev/null 2> $e ;;
      stat)   perf stat -e $EV -o $D/stat_$r.txt -- ./ai_exec.sh $CLI "${ARGS[@]}" > /dev/null 2> $e ;;
      rec)    perf record -e cycles:u -F 499 -g -o $D/rec.data -- ./ai_exec.sh $CLI "${ARGS[@]}" > /dev/null 2> $e ;;
      rec_ai) ai perf record -e cycles:u -F 499 -g -o $D/rec.data -- $CLI "${ARGS[@]}" > /dev/null 2> $e ;;
      tpprof) BUDDY_THREAD_POOL_PROFILE=1 ai $CLI "${ARGS[@]}" > /dev/null 2> $e ;;
    esac
    rm -f $D/rec.data
    echo "$c,$r,$(prefill_s $e),$(decode_tps $e),$(cut -d' ' -f1 /proc/loadavg)" | tee -a $D/overhead.csv
  done
done
state >> $D/state.log
python3 - $D/overhead.csv <<'EOF' | tee $D/overhead_summary.txt
import csv, sys, statistics as st
rows = list(csv.DictReader(open(sys.argv[1])))
cfgs = []
for r in rows:
    if r['config'] not in cfgs: cfgs.append(r['config'])
base = {}
print(f"{'config':8s} {'n':>2s} {'prefill_s mean':>15s} {'(min-max)':>17s} {'decode tok/s mean':>18s} {'(min-max)':>15s} {'d_prefill':>10s} {'d_decode':>9s}")
for c in cfgs:
    p = [float(r['prefill_s']) for r in rows if r['config'] == c and r['prefill_s']]
    d = [float(r['decode_tps']) for r in rows if r['config'] == c and r['decode_tps']]
    if c == 'none': base = {'p': st.mean(p), 'd': st.mean(d)}
    print(f"{c:8s} {len(p):2d} {st.mean(p):15.4f} {min(p):8.4f}-{max(p):.4f} {st.mean(d):18.3f} {min(d):7.3f}-{max(d):.3f} "
          f"{100*(st.mean(p)/base['p']-1):+9.1f}% {100*(st.mean(d)/base['d']-1):+8.1f}%")
EOF

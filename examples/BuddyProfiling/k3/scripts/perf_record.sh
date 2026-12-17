#!/bin/bash
# Steps 3-4: perf record on buddy-cli (Qwen3-1.7B w4g32, prompt 458 + 128 decode steps, 8 A100 cores),
# sampling only the inference window (gated, see common.sh). perf itself runs on the X100 cores
# (perf record ... -- ./ai_exec.sh buddy-cli ...), so its sample-buffer draining does not steal time
# from the 8 pinned pool threads.
#   fp.data      cycles:u, 499 Hz per thread, frame-pointer call chains (-g), CPU of each sample
#   clk.data     cpu-clock:u (hrtimer software event), 499 Hz, no call chains   (sampling cross-check)
#   ipc.data     {cycles:u,instructions:u}:S leader sampling, 499 Hz  -> per-symbol IPC
#   dwarf.data   cycles:u, 49 Hz, --call-graph dwarf,16384 (user stack copies; large)
#   whole.data   cycles:u, 99 Hz, -g, NOT gated: the whole process incl. weight loading and the tokenizer
set -u
cd "$(dirname "$0")"; source ./common.sh
D=$OUT/record; mkdir -p $D
rec() {  # rec <name> <perf record options...>
  local name=$1; shift
  rm -f $D/err_$name.txt
  state >> $D/state.log
  gated $D/ctl $D/err_$name.txt perf record -D -1 --control fifo:$D/ctl -o $D/$name.data "$@" -- \
    ./ai_exec.sh $CLI --model $RAX --prompt "$P458" --max-tokens 586 > /dev/null
  echo "$name: prefill $(prefill_s $D/err_$name.txt) s, decode $(decode_tps $D/err_$name.txt) tok/s; $(grep -a 'Captured and wrote' $D/err_$name.txt)" | tee -a $D/state.log
}
rec fp    -e cycles:u -F 499 -g --sample-cpu
rec clk   -e cpu-clock:u -F 499
rec ipc   -e '{cycles:u,instructions:u}:S' -F 499
rec dwarf -e cycles:u -F 49 --call-graph dwarf,16384
# whole process, not gated (weight loading + tokenizer + inference), low rate
state >> $D/state.log
perf record -o $D/whole.data -e cycles:u -F 99 -g -- ./ai_exec.sh $CLI --model $RAX --prompt "$P458" --max-tokens 586 \
  > /dev/null 2> $D/err_whole.txt
echo "whole: prefill $(prefill_s $D/err_whole.txt) s, decode $(decode_tps $D/err_whole.txt) tok/s" | tee -a $D/state.log
state >> $D/state.log

# --- reports
cd $D
for f in fp clk dwarf; do
  perf report -i $f.data --stdio --no-children --sort dso,sym -n --percent-limit 0.2 > report_${f}_dso_sym.txt 2> report_${f}.warn
done
perf report -i fp.data --stdio --no-children --sort dso -n > report_fp_dso.txt 2>/dev/null
perf report -i fp.data --stdio --no-children --sort pid -n > report_fp_tid.txt 2>/dev/null
perf report -i fp.data --stdio --no-children --sort cpu -n > report_fp_cpu.txt 2>/dev/null   # must be CPUs 8-15 only
perf report -i ipc.data --stdio --no-children --group --sort sym -n --percent-limit 0.2 > report_ipc_group.txt 2>/dev/null
# call graphs (caller-based, trimmed to the main branches)
perf report -i fp.data --stdio --children --sort sym -g caller,2,callee,function,percent --percent-limit 3 > report_fp_callgraph.txt 2>/dev/null
perf report -i dwarf.data --stdio --no-children --sort sym -g caller,1,callee,function,percent --percent-limit 2 > report_dwarf_callgraph.txt 2>/dev/null
perf report -i whole.data --stdio --no-children --sort dso,sym -n --percent-limit 0.5 -g caller,0.5,callee,function,percent > report_whole_dso_sym.txt 2>/dev/null
perf report -i whole.data --stdio --no-children --sort dso -n > report_whole_dso.txt 2>/dev/null
perf report -i fp.data --header-only > header_fp.txt 2>&1
perf buildid-list -i fp.data --with-hits > buildids_fp.txt 2>&1
# symbol-resolution check: same data, but perf cannot find the extracted RAX payload (as on another machine)
perf report -i fp.data --stdio --no-children --sort dso,sym --symfs=/nonexistent --percent-limit 2 > report_fp_nosymfs.txt 2>&1
# raw samples for offline analysis / FlameGraph
for f in fp dwarf; do perf script -i $f.data -F comm,tid,time,event,period,ip,sym,dso 2>/dev/null | gzip -9 > script_$f.txt.gz; done
perf script -i ipc.data -F tid,time,event,period,ip,sym,dso 2>/dev/null | gzip -9 > script_ipc.txt.gz
# instruction-level view (perf annotate uses objdump) of the hottest decode kernel and of the IME step:
# keep the instructions with >= 0.5% of the symbol's samples
for s in k3_q4_glu_m1_k2048_n6144_rms__tile k3_ime_hp_step; do
  perf annotate -i fp.data --stdio -s $s 2>/dev/null | awk '/Percent/ || ($1 + 0 >= 0.5)' | head -n 60 > annotate_$s.txt
done
# default-format perf script (input of FlameGraph, and importable by Perfetto trace_processor / Firefox Profiler)
perf script -i fp.data 2>/dev/null | gzip -9 > script_fp_default.txt.gz
# FlameGraphs (stacks as perf unwound them; see analyze_perf.py for the kernel-attributed one)
if [ -x $FG/flamegraph.pl ]; then
  for f in fp dwarf whole; do
    perf script -i $f.data 2>/dev/null | $FG/stackcollapse-perf.pl > $f.folded
    $FG/flamegraph.pl --title "buddy-cli Qwen3-1.7B w4g32 on K3 8xA100, prompt 458 + 128 decode, cycles:u ($f)" \
      --width 1600 $f.folded > flame_$f.svg
  done
fi
ls -la $D

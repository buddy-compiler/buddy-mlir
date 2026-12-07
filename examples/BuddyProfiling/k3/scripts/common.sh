# Shared settings for the Buddy-on-K3 profiling scripts (source me).
BUDDY=${BUDDY:-$HOME/buddy}
CLI=$BUDDY/buddy-cli-0.1.7.riscv64
RAX=$BUDDY/qwen3_1p7b_k3_w4g32.rax
P458="$(cat $BUDDY/prompts/buddy_458.txt)"    # exactly 458 buddy-cli tokens (chat template included)
P64="$(cat $BUDDY/prompts/buddy_64.txt)"
# --max-tokens counts the prompt: 586 = 458 prompt + 128 decode steps; 459 = prefill + 1 step
OUT=${OUT:-$PWD/out}; mkdir -p $OUT
FG=${FG:-$HOME/profiling/FlameGraph}

# Run a command as a K3 "AI process": write /proc/set_ai_thread, then exec. The process (and every
# child it forks, e.g. perf -> buddy-cli) is confined to the A100 cores 8-15 (VLEN 1024, IME).
ai() { sh -c 'echo 0 > /proc/set_ai_thread && exec "$@"' sh "$@"; }

# One line of machine state: load average and other users' busy processes (> 5% CPU)
state() { echo "## $(date +%T) load: $(cut -d' ' -f1-3 /proc/loadavg)  busy: $(ps -eo pcpu,user,comm --sort=-pcpu --no-headers | awk '$1>5 && $3!="ps"{printf "%s/%s/%s ", $2,$3,$1}')"; }

# Pull the buddy-cli timing lines out of a stderr log
prefill_s() { tr -d '\033' < $1 | grep -aoP '\[Prefill\]\S*\s+\K[0-9.e+-]+' | tail -n 1; }
decode_tps() { tr -d '\033' < $1 | grep -aoP '\[Decode\]\S*\s+\K[0-9.e+-]+' | tail -n 1; }

# gated <ctl-fifo> <stderr-log> <cmd...>
# Runs cmd (a perf command started with -D -1 --control fifo:<ctl-fifo>) so that the perf events count
# only the inference window:
#   enable : when the buddy-cli process gets its second thread. The Buddy thread pool is started by the
#            first parallel region, i.e. at the start of the prefill; before that buddy-cli is single
#            threaded (weight loading, then the tokenizer, which takes ~20 s for the 458-token prompt).
#   disable: when buddy-cli prints "[Total time]" on stderr (generation finished).
gated() {
  local ctl=$1 log=$2; shift 2
  rm -f $ctl; mkfifo $ctl
  "$@" 2> >(while IFS= read -r l; do
              printf '%s\n' "$l" >> $log
              case "$l" in *"Total time"*) echo disable > $ctl ;; esac
            done) &
  local job=$! pid="" t
  while [ -z "$pid" ] && kill -0 $job 2>/dev/null; do pid=$(pgrep -n -u $USER -f "^$CLI"); sleep 0.01; done
  while [ -n "$pid" ] && kill -0 $pid 2>/dev/null; do
    t=(/proc/$pid/task/*); [ ${#t[@]} -gt 1 ] && { echo enable > $ctl; break; }
    sleep 0.005
  done
  wait $job
  sleep 0.3   # let the stderr watcher finish writing the log
  rm -f $ctl
}

#!/bin/sh
# Become a K3 "AI process" (A100 cores 8-15) and exec the command. Used as the perf workload
# ("perf record ... -- ./ai_exec.sh buddy-cli ...") so that perf itself stays on the X100 cores
# and only the workload runs on the A100 cores.
echo 0 > /proc/set_ai_thread && exec "$@"

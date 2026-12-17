#!/bin/bash
# Stretch: build the Perfetto C++ SDK (v59.1 amalgamation) natively on the K3 and record a track-event
# trace from a toy multi-threaded "runtime" on the A100 cores. Load it with pf_query.py (trace_processor).
set -eu
cd "$(dirname "$0")"
SDK=${SDK:-$HOME/profiling/perfetto_sdk}
if [ ! -s $SDK/perfetto.cc ]; then
  mkdir -p $SDK
  curl -sSfL --retry 3 -o $SDK/cpp-sdk.zip https://github.com/google/perfetto/releases/download/v59.1/perfetto-cpp-sdk-src.zip
  python3 -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" $SDK/cpp-sdk.zip $SDK
fi
g++ --version | head -n 1
t0=$(date +%s)
[ -s perfetto.o ] || g++ -O1 -std=c++17 -I$SDK -c $SDK/perfetto.cc -o perfetto.o
t1=$(date +%s)
g++ -O2 -std=c++20 -I$SDK trace_demo.cc perfetto.o -o trace_demo -lpthread
t2=$(date +%s)
echo "perfetto.cc compile: $((t1 - t0)) s, trace_demo.cc compile+link: $((t2 - t1)) s"
file trace_demo
ai() { sh -c 'echo 0 > /proc/set_ai_thread && exec "$@"' sh "$@"; }
ai ./trace_demo trace_demo.pftrace 8 16
ls -la trace_demo.pftrace

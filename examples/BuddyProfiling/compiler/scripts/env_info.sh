#!/bin/bash
# Record the environment of Experiment B (compiler profiling).
BS=${BS:-$HOME/buddy/buddy-mlir}
TR=${TR:-$HOME/triton-riscv}
PV=${PV:-$HOME/profiling/venv}
echo "date: $(date -Is)"
echo "uptime: $(uptime)"
echo "nproc (all online CPUs): $(getconf _NPROCESSORS_ONLN)"
echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
echo "os: $(. /etc/os-release; echo $PRETTY_NAME) kernel $(uname -r)"
echo
echo "## Buddy Compiler"
echo "buddy-mlir: $(git -C $BS describe --tags --always 2>/dev/null) ($(git -C $BS rev-parse HEAD))"
echo "buddy-mlir local changes: $(git -C $BS status --short | tr '\n' ' ')"
echo "llvm submodule: $(git -C $BS submodule status llvm 2>/dev/null)"
$BS/llvm/build/bin/llc --version | sed -n 2,3p
grep -E "LLVM_ENABLE_ASSERTIONS|LLVM_BUILD_TYPE" $BS/llvm/build/lib/cmake/llvm/LLVMConfig.cmake
grep -E "LLVM_FORCE_ENABLE_STATS" $BS/llvm/build/include/llvm/Config/llvm-config.h
echo "python (buddy venv): $($HOME/buddy/.venv/bin/python -V)"
$HOME/buddy/.venv/bin/python -c "import torch; print('torch (buddy venv):', torch.__version__)"
echo
echo "## Triton-RISCV"
echo "triton-riscv: $(git -C $TR rev-parse --short HEAD) branch $(git -C $TR branch --show-current)"
echo "triton (submodule) commit: $(cat $TR/triton-hash.txt)  buddy used by backend: $(cat $TR/buddy-hash.txt)"
echo "triton llvm-hash: $(cat $TR/triton/cmake/llvm-hash.txt 2>/dev/null)"
(cd / && $TR/.venv/bin/python -c "import triton, torch; print('triton', triton.__version__, 'torch', torch.__version__)")
$TR/backend/bin/buddy-llc --version | sed -n 2,3p
ls -la $TR/triton/python/triton/_C/libtriton*.so 2>/dev/null | awk '{print "libtriton.so size:", $5}'
echo
echo "## Profiling tools"
$PV/bin/python -c "import importlib.metadata as m; print('perfetto', m.version('perfetto'))"
$PV/bin/py-spy --version

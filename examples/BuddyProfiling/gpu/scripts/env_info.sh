#!/usr/bin/env bash
# Record the software/hardware environment of Experiment A.
echo "## date";            date -u +%FT%TZ
echo "## os";              grep PRETTY_NAME /etc/os-release; uname -r
echo "## container";       ( [ -f /.dockerenv ] && echo "docker (/.dockerenv present)" ) || echo "no /.dockerenv"
echo "## cpu";             lscpu | grep -E 'Model name|^CPU\(s\)' ; echo "threads used by experiments: OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset}"
echo "## gpu";             nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem,compute_cap --format=csv
echo "## nvidia-smi";      nvidia-smi
echo "## driver CUDA";     nvidia-smi | grep -o 'CUDA Version: [0-9.]*'
echo "## toolkits";        for v in 12.6 12.8; do echo -n "cuda-$v: "; /usr/local/cuda-$v/bin/nvcc --version | tail -1; done
echo "## nsys";            nsys --version
echo "## ncu";             ncu --version | tail -1; echo "ncu path: $(readlink -f $(which ncu))"
echo "## counter permission"; grep RmProfilingAdminOnly /proc/driver/nvidia/params
echo "## perf_event_paranoid"; cat /proc/sys/kernel/perf_event_paranoid
echo "## python packages"
python - <<'P'
import importlib.metadata as md, sys
print("python", sys.version.split()[0])
for p in ["torch", "triton", "HolisticTraceAnalysis", "perfetto", "numpy", "pandas", "matplotlib"]:
    try: print(p, md.version(p))
    except Exception as e: print(p, "n/a", e)
import torch
print("torch.version.cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
print("cuBLAS (torch)", getattr(torch._C, "_cuda_getCompiledVersion", lambda: "n/a")())
print("device", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
P

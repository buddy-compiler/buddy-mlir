# Buddy Profiling Experiments

These are the hands-on experiments for the profiling-tools survey of issue #1036. The
report is [docs/ProfilingSurvey.md](../../docs/ProfilingSurvey.md), and the detailed
tool notes are in [docs/ProfilingSurveyNotes.md](../../docs/ProfilingSurveyNotes.md).

Each directory has a `README.md` with the following:

- the environment and the exact commands;
- trimmed profiler output;
- the limitations we observed;
- a list of what was verified and what was only documented.

Each directory also has a `run_all.sh` that reproduces the measurements. Nothing here is
built or run by `check-buddy`: `examples/lit.cfg.py` excludes this directory.

| Directory | Issue item | Hardware | Tools |
|---|---|---|---|
| [gpu](gpu/README.md) | Experiment A: AI workload profiling | One NVIDIA GPU (we used an A800 shared with other users) | PyTorch Profiler (Kineto), Perfetto trace processor (SQL), HTA, Nsight Systems, Nsight Compute, Triton Proton (including intra-kernel instrumentation) |
| [k3](k3/README.md) | Experiment B: runtime profiling on RISC-V | SpacemiT K3: `buddy-cli` running Qwen3-1.7B w4g32 on the A100 cores | Linux perf (PMU discovery, `stat`, `record`, `annotate`), FlameGraph, `BUDDY_THREAD_POOL_PROFILE`, the Perfetto SDK on riscv64, `rvtrace` |
| [compiler](compiler/README.md) | Experiment B: compiler profiling | x86 host, cross-compiling for RISC-V | MLIR `-mlir-timing` and `--profile-actions-to`, LLVM `-time-passes` and `--time-trace`, Triton's compilation listener, py-spy and cProfile, Perfetto SQL |

## Reproducing

All scripts read their inputs from environment variables. The defaults assume
`~/buddy` (a Buddy checkout with its virtual environment and models), `~/triton-riscv`
and `~/profiling` (tools and work directories); set the variables to match your own
layout.

- **gpu.** Run `bash setup_venv.sh`, then `bash run_all.sh`.
  - Needs: one NVIDIA GPU, `nsys`, `ncu`, and internet access for pip.
  - Run time: about 2 minutes after the virtual environment is built.
  - Nsight Compute and Proton PC sampling need permission to read the GPU performance
    counters.
- **k3.** Copy `scripts/` to the board, then run `OUT=$PWD/out ./run_all.sh` there.
  - Needs: perf (linux-tools), a `buddy-cli` binary, a w4g32 `.rax` package and a
    prompt file. See `scripts/common.sh`.
  - Root: not needed.
  - Run time: about 25 minutes.
  - The Perfetto demo is separate: `scripts/perfetto_demo/build_run.sh`.
- **compiler.** Run `W=<work dir> bash run_all.sh`.
  - Needs: an existing Buddy model build (`BS`), a Triton-RISCV checkout (`TR`), and a
    virtual environment with `perfetto` and `py-spy` (`PV`).
  - Run time: about 8 minutes.

The raw artifacts of our runs (traces, perf script output, timing reports) are not
committed, because several files exceed the 1 MB file limit of the repository. They are
in `buddy-profiling-artifacts.tar.gz`, linked from the pull request, and `run_all.sh`
regenerates them.

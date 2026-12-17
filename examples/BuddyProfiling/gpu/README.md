# Experiment A: AI workload profiling (PyTorch / Triton GEMM and MLP on one shared A800)

> The `artifacts/` paths below refer to the outputs of our run. They are not committed (several files exceed the 1 MB limit of the repository); they are in `buddy-profiling-artifacts.tar.gz`, linked from the pull request, and `run_all.sh` regenerates them.

This is part of the survey of AI compiler/runtime profiling tools (buddy-mlir issue #1036), hands-on Experiment A. One workload was profiled with six tools on the same GPU. The workload is fp16 GEMMs (cuBLAS through `torch.matmul`, plus a Triton kernel adapted from the official tutorial 03) and an MLP block with an unfused elementwise chain. The six tools are PyTorch Profiler (Kineto/CUPTI), Perfetto trace_processor, HTA, Nsight Systems, Nsight Compute and Triton Proton. The results were cross-checked and a hotspot was located. Every number below was produced by `run_all.sh`. The final artifact set came from a clean checkout with a freshly built venv (a fresh directory, wall time 1 min 35 s for all steps after the venv build).

**Important caveat: the GPU is shared.** The A800 sat in a Docker container used by about 30 users, and the GPU was time-sliced with two other tenants: an SGLang server holding about 18 GB and a Python job holding about 28 GB. While this work ran, their utilization went from 0 to 99 %. Absolute timings are therefore contaminated. A CUPTI kernel duration includes any time slice the GPU gives to another context while our kernel is resident. The co-tenant's SM % was sampled with `nvidia-smi pmon` during every step and is reported next to every result. The conclusions rest on per-kernel medians and minima, on comparisons within one run, and on what each tool can show.

---

## 1. Environment

| item | value |
|---|---|
| GPU | NVIDIA A800-SXM4-80GB (sm_80, 108 SMs, max SM clock 1410 MHz, 80 GB HBM2e), **shared** |
| Driver / driver CUDA | 580.178.04 / CUDA 13.0 |
| CUDA toolkits | 12.6 and 12.8 under `/usr/local` (ncu taken from 12.8) |
| Host | Docker container, Ubuntu 24.04.3 LTS, kernel 6.8.0-149, Intel Xeon Platinum 8575C, 192 logical CPUs; experiments limited to `OMP_NUM_THREADS=8` |
| Python | 3.12.3, fresh venv (`setup_venv.sh`) |
| PyTorch | 2.11.0+cu128 (CUDA 12.8, cuDNN 9.19, cuBLAS 12.8), Kineto bundled |
| Triton / Proton | 3.6.0 (wheel pulled in by torch); `proton-viewer` needs `llnl-hatchet` 2026.2.0 |
| HTA | HolisticTraceAnalysis 0.5.0 (pulls pandas 2.3.3) |
| Perfetto | `perfetto` 0.59.1 Python package; downloads `trace_processor_shell` on first use |
| Nsight Systems | 2025.6.1.190 (`/usr/local/bin/nsys`) |
| Nsight Compute | 2025.1.1.0 (`/usr/local/cuda-12.8/bin/ncu`) |
| Permissions | no root; `RmProfilingAdminOnly: 1` (GPU performance counters are admin-only); `perf_event_paranoid=2` |
| Co-tenant load in the final run | `pmon` co-tenant SM % (mean/max over 1 s samples): plain runs 0/0, 0/0, 0/0; PyTorch Profiler 9/30; nsys 7/39; Proton 0/0. Other tenants held 46–49 GB of the 80 GB. In earlier development runs the co-tenant reached 95–99 % SM. |

The full record is in `artifacts/env/`: `env.txt`, `pip_freeze.txt`, `gpu_state.csv` (snapshots before and after each step), `pmon_*.txt` (per-process SM %), `dmon_*.txt` (power and clocks), `step_times.csv`, `setup_venv.log` and `run_all.log`.

## 2. Workload (`scripts/workload.py`)

Each phase runs `--iters 10` times after a warm-up. Each phase is wrapped in a single annotation helper that opens three things under the same name: an NVTX range (for nsys and ncu), a `torch.profiler.record_function` range (for Kineto) and a `proton.scope` (for Proton). CUDA events are recorded between iterations, so every run also reports per-iteration GPU time without any profiler involvement.

| phase | what runs |
|---|---|
| `gemm_cublas_{4096³, 2048³, 128x8192x8192}` | `torch.matmul`, fp16, which runs cuBLAS |
| `gemm_triton_{same shapes}` | Triton GEMM adapted from the **official Triton tutorial 03 "Matrix Multiplication"** (`python/tutorials/03-matrix-multiplication.py`, triton-lang/triton, MIT). It keeps the grouped program ordering and fp32 accumulator. The tile is fixed to the tutorial's first fp16 config: 128x256x64, 8 warps, 3 stages. |
| `gemm_triton_small_4096³` | the same kernel with a **deliberately poor tile**: 32x32x32, 4 warps, 1 stage, GROUP_M=1 |
| `mlp_unfused` | T=4096 tokens, d=2048, f=8192. Steps: `x@W1`, `+b1`, tanh-GELU written op by op (`pow, mul, add, mul, tanh, add, mul, mul`), `@W2`, `+b2`, `+x`. This gives 2 GEMMs and 11 elementwise kernels per iteration. |
| `mlp_torch_ops` | `addmm` (bias folded into the cuBLASLt epilogue), then `F.gelu(approximate="tanh")`, then `addmm`, then `+x` |
| `mlp_compiled` | `torch.compile(mlp_unfused)` (Inductor) |
| `mlp_triton_fused` | Triton GEMM with a fused bias+GELU epilogue, then Triton GEMM with a fused bias+residual epilogue |
| `tiny_add_x200` | 200 in-place adds on a 4096-element tensor, about 2 µs each. This phase is launch-bound and exposes the per-launch CPU overhead of each profiler. |

The Triton kernels have three distinctly named entry points (`matmul_kernel_tuned`, `matmul_kernel_smalltile`, `matmul_bias_act_kernel`) so that every tool can tell them apart. They carry a Proton `launch_metadata` hook that reports FLOPs and bytes, following tutorial 09. Correctness is checked before profiling: Triton vs. cuBLAS max |err| is 0.031 at K=384, and every fused MLP variant vs. the unfused one gives max |err| 0.0039 at |y|max 6.0.

## 3. Reproduce

```bash
# on a machine with one NVIDIA GPU, nsys and ncu installed, internet for pip
./run_all.sh                 # creates ./venv via setup_venv.sh if missing, then all steps
./run_all.sh torch perfetto  # or individual steps:
# env plain torch perfetto hta plot nsys dual ncu proton intra compare
```

Exact commands executed by `run_all.sh` (environment: `OMP_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=8`):

```bash
python scripts/workload.py --iters 10 --json-out artifacts/plain/run_$i.json          # x3, no profiler
python scripts/prof_torch.py --iters 10 --out artifacts/torch_profiler                # PyTorch Profiler
python scripts/analyze_perfetto.py artifacts/torch_profiler/kineto_trace.json         # Perfetto SQL
python scripts/analyze_hta.py artifacts/torch_profiler/kineto_trace.json              # HTA
python scripts/plot_timeline.py artifacts/torch_profiler/kineto_trace.json --iters 10 # images
nsys profile -t cuda,nvtx,osrt,cublas --sample=none --cpuctxsw=none --force-overwrite=true \
     -o artifacts/nsys/expA python scripts/workload.py --iters 10 --json-out artifacts/nsys/run_summary.json
nsys stats -r cuda_gpu_kern_sum,nvtx_sum,nvtx_kern_sum,nvtx_gpu_proj_sum,cuda_api_sum,cuda_gpu_mem_time_sum \
     --format csv --output artifacts/nsys/stats --force-export=true artifacts/nsys/expA.nsys-rep
nsys profile -t cuda --gpu-metrics-devices=0 ...                                       # attempt (fails, see 4.4)
nsys profile -t cuda,nvtx ... python scripts/prof_torch.py --repeats 1 ...             # "dual" attempt (4.4)
ncu --target-processes all --nvtx --nvtx-include "gemm_cublas_4096x4096x4096/" -k regex:"gemm|cutlass|xmma" -c 1 \
    --section SpeedOfLight --section SpeedOfLight_RooflineChart --section Occupancy --section LaunchStats \
    --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis -f -o artifacts/ncu/cublas_gemm_4096 \
    python scripts/workload.py --iters 2 --only gemm_cublas_4096x4096x4096 --no-compile # (+ the two Triton kernels)
python scripts/prof_proton.py --iters 10 --out artifacts/proton                        # Proton sessions 1-3
proton-viewer -m time/ms,tflop16/s artifacts/proton/expA.hatchet                       # also avg_time/us,gbyte/s; time/%; util
proton-viewer -m time/ms -d 3 --print-sorted artifacts/proton/expA_python.hatchet
python scripts/prof_proton.py --pcsampling --out artifacts/proton                      # PC-sampling attempt
python scripts/proton_intra.py --out artifacts/proton                                  # intra-kernel instrumentation
proton-viewer -m cycles artifacts/proton/intra_mm_bias_gelu_tree.hatchet
python scripts/compare.py --art artifacts --iters 10                                   # cross-tool tables + figure
```

Before each GPU step, `run_all.sh` refuses to start if the GPU has less than 6 GB free. It also logs `nvidia-smi` before and after the step and samples `pmon`/`dmon` while it runs. Our process used about 1–2 GB of GPU memory, and each GPU step lasted 3–16 s.

---

## 4. Tool by tool

### 4.1 PyTorch Profiler (Kineto + CUPTI) — `scripts/prof_torch.py`

Configuration: `profile(activities=[CPU, CUDA], record_shapes=True)`, `export_chrome_trace`, `key_averages()` sorted by `device_time_total`, and a second table grouped by input shape. Three interleaved repetitions of {no profiler, profiler, profiler + `with_stack=True`} measured the overhead.

`key_averages()` excerpt (`artifacts/torch_profiler/key_averages_device.txt`; columns: Self CUDA, Self CUDA %, CUDA total, CUDA avg, # calls):

```
aten::mm                                                         30.860ms  26.76%   30.860ms  440.861us    70
gemm_triton_small_4096x4096x4096                                 30.727ms  26.65%   30.727ms   30.727ms     1
matmul_kernel_smalltile                                          30.689ms  26.61%   30.689ms    3.069ms    10
mlp_unfused                                                      21.012ms  18.22%   21.012ms   21.012ms     1
mlp_unfused                                                       0.000us   0.00%   20.827ms   20.827ms     1
ampere_fp16_s16816gemm_fp16_256x128_ldg8_f2f_stages_32x3_nn      17.634ms  15.29%   17.634ms  587.816us    30
tiny_add_x200                                                    17.218ms  14.93%   17.218ms   17.218ms     1
mlp_triton_fused                                                 16.068ms  13.93%   16.068ms   16.068ms     1
matmul_bias_act_kernel                                           16.018ms  13.89%   16.018ms  800.914us    20
mlp_torch_ops                                                    12.672ms  10.99%   12.672ms   12.672ms     1
aten::addmm                                                      11.501ms   9.97%   11.501ms  575.034us    20
```

Grouped by input shape (`key_averages_shapes.txt`, aten ops only). This table points at the elementwise operations and their shapes:

```
Name             # Calls   CPU total  CUDA total  Input Shapes
aten::mul             30     0.266ms     2.311ms  [[4096, 8192], []]
aten::add             10     0.111ms     1.476ms  [[4096, 8192], [8192], []]       <- broadcast bias add, 147 us/call
aten::add             10     0.083ms     1.197ms  [[4096, 8192], [4096, 8192], []]
aten::mul             10     0.087ms     1.189ms  [[4096, 8192], [4096, 8192]]
aten::tanh            10     0.085ms     0.853ms  [[4096, 8192]]
aten::pow             10     0.121ms     0.729ms  [[4096, 8192], []]
aten::add_          2000    12.333ms     4.206ms  [[4096], [], []]                 <- tiny ops: CPU 6.2 us vs GPU 2.1 us per call
```

The trace is `artifacts/torch_profiler/kineto_trace.json` (3.9 MB; 2,300 kernels, 2,410 CPU ops, 3,030 CUDA runtime/driver calls, 5,340 correlation-flow events). It opens in ui.perfetto.dev or chrome://tracing. Overhead is in Section 5.3.

### 4.2 Perfetto trace_processor (SQL on the Kineto trace) — `scripts/analyze_perfetto.py`

`TraceProcessor(trace=kineto_trace.json)` loaded and parsed the trace in 0.09 s. Five SQL queries were run; the full output with SQL text is in `artifacts/perfetto/perfetto_queries.txt`, with one CSV per query. The key technique is to map each kernel to its CPU-side phase through the CUPTI correlation id held in the args table: `extract_arg(arg_set_id,'args.correlation')` joins the kernel to its `cudaLaunchKernel`/`cuLaunchKernelEx`, and that launch to the enclosing `user_annotation`.

```
## phase_breakdown   (GPU kernel time per phase and kernel class, 10 iterations)
           phase            cls n_kernels kernel_ms
    mlp_compiled    cublas_gemm        20    11.883
    mlp_compiled inductor_fused        20     1.138
   mlp_torch_ops    cublas_gemm        20    11.553
   mlp_torch_ops    elementwise        20     1.105
mlp_triton_fused    triton_gemm        20    16.066
     mlp_unfused    cublas_gemm        20    11.705
     mlp_unfused    elementwise       110     9.223      <- 44 % of the phase's kernel time
## gpu_busy_vs_span  (kernel busy time / GPU-side span of the phase)
   mlp_torch_ops 99.4 %   mlp_triton_fused 99.7 %   mlp_unfused 99.2 %   tiny_add_x200 19.8 %  <- launch-bound
```

Per-kernel statistics for every phase are in `phase_kernel_stats.csv`; they show the same per-launch numbers as the PyTorch Profiler, because the input trace is the same.

### 4.3 Holistic Trace Analysis (HTA 0.5.0) — `scripts/analyze_hta.py`

HTA 0.5.0 loaded the single-GPU trace as-is, without `distributedInfo`. The script falls back to injecting `{"rank":0,"world_size":1}`, but that was not needed. Output is in `artifacts/hta/hta_log.txt` plus CSVs.

- `get_gpu_kernel_breakdown`: 100 % COMPUTATION (no communication kernels). It lists the top kernels: `matmul_kernel_smalltile` 30.7 ms, cuBLAS 256x128 17.6 ms, `matmul_bias_act_kernel` 16.0 ms, and so on. Elementwise kernels fall mostly into "others" (10.2 ms). The min/max/stddev columns are computed **across ranks**, so with one rank they are degenerate (stddev 0).
- `get_temporal_breakdown`: idle 13.7 %, compute 86.3 %.
- `get_idle_time_breakdown`: 94 % of the idle time is `host_wait`, meaning the GPU was waiting for the CPU. This comes from phase-boundary synchronizations and the launch-bound `tiny_add_x200`.
- `get_cuda_kernel_launch_stats`: per launch, the CPU time, GPU time and launch delay. In the GEMM phases the launch delay grows linearly, by 0.52 ms per launch up to 4.9 ms, because the CPU runs ahead and kernels queue: the phase is GPU-bound. In the tiny-op phase the delay stays at a few µs.
- `get_queue_length_summary`: stream 7 queue length has mean 4.6 and max 119.

### 4.4 Nsight Systems 2025.6.1 — `scripts/run_nsys.sh`

`nsys profile -t cuda,nvtx,osrt,cublas` works without privileges. CPU sampling and context-switch tracing were switched off because of `perf_event_paranoid=2`. The report `artifacts/nsys/expA.nsys-rep` (2.9 MB) opens in the Nsight Systems GUI. `nsys stats` output is in `nsys_stats.txt` and the `stats_*.csv` files. The `nvtx_kern_sum` report gives per-range, per-kernel statistics with median, min and max. An excerpt for the unfused MLP:

```
NVTX range      Kern Inst   Total      Med(us)  Min(us)  Max(us)  Kernel
:mlp_unfused        10    5.903ms     590.3    589.1    591.3  ampere_fp16_s16816gemm_fp16_256x128_ldg8_f2f_stages_32x3_nn
:mlp_unfused        10    5.653ms     565.4    564.1    567.0  ampere_fp16_s16816gemm_fp16_128x128_ldg8_f2f_stages_32x5_nn
:mlp_unfused        30    2.309ms      75.3     72.5     83.1  vectorized_elementwise_kernel<4, AUnaryFunctor<.. MulFunctor>>
:mlp_unfused        20    1.840ms      92.1     37.9    146.1  elementwise_kernel<128,4, gpu_kernel_impl_nocast<CUDAFunctor_add>>  (broadcast add)
:mlp_unfused        20    1.471ms      73.6     27.3    119.9  vectorized_elementwise_kernel<4, CUDAFunctor_add<Half>>
:mlp_unfused        10    1.193ms     119.3    118.9    119.9  vectorized_elementwise_kernel<4, BinaryFunctor<.. MulFunctor>>
:mlp_unfused        10    0.844ms      84.0     82.7     87.2  vectorized_elementwise_kernel<4, tanh_kernel_cuda>
...
:mlp_compiled       10    0.876ms      87.5     87.4     88.5  triton_poi_fused_add_mul_pow_tanh_0     <- Inductor: bias+whole GELU chain in 1 kernel
:mlp_compiled       10    0.226ms      22.7     22.4     22.9  triton_poi_fused_add_1                  <- bias2 + residual
```

`nvtx_gpu_proj_sum` gives GPU-projected time against CPU range time per phase. For example, `mlp_unfused` takes 1.85 ms of CPU range time and 20.9 ms of GPU projected time, so the CPU enqueues 10 iterations in under 2 ms and the phase is GPU-bound. For `tiny_add_x200` the two are 14.6 ms and 14.5 ms, so it is CPU-bound.

Two privilege-related attempts failed:
- `--gpu-metrics-devices=0` (hardware-counter sampling) printed `Illegal --gpu-metrics-devices argument: 0. Insufficient privilege, see https://developer.nvidia.com/ERR_NVGPUCTRPERM.`
- Running the PyTorch Profiler inside `nsys` (step `dual`, log in `artifacts/dual/`) also failed. Kineto printed `CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED (39) ... CUDA profiler activities will be missing`. Two CUPTI-based tools cannot observe the same kernels at the same time, so the cross-tool comparison below necessarily uses **separate runs**.

### 4.5 Nsight Compute 2025.1.1 — `scripts/run_ncu.sh` — **failed (no counter permission)**

All three runs (cuBLAS GEMM, `matmul_kernel_tuned`, `matmul_kernel_smalltile`, each `-c 1` with the SOL, roofline, occupancy, launch, memory and compute sections) ended with:

```
==PROF== Connected to process 622643 (/usr/bin/python3.12)
==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. ...
ncu exit=1
```

A minimal attempt with only `--section LaunchStats --section Occupancy` failed the same way. The driver parameter is `RmProfilingAdminOnly: 1`. Enabling the counters needs root on the host (`NVreg_RestrictProfilingToAdminUsers=0`) or a container started with `SYS_ADMIN`. Neither was attempted.

**Architecture-based assessment (not measured).** The peak figures used are A800/A100 dense fp16 tensor throughput of 312 TFLOP/s at 1410 MHz and HBM2e bandwidth of about 2.0 TB/s.
- cuBLAS `ampere_fp16_s16816gemm_fp16_256x128` at 4096³ runs in 0.548 ms per launch (nsys median). That is 251 TFLOP/s, about 80 % of peak. Speed-of-Light would be dominated by the tensor pipe, with memory SOL far lower, since the problem's arithmetic intensity is about 1.4 kFLOP/B.
- `matmul_kernel_tuned` (128x256x64, 3 stages) reaches 218 TFLOP/s, Proton util 0.70. Its shared-memory footprint is 3 x (128·64 + 64·256) x 2 B = 144 KiB, so only one CTA of 8 warps fits per SM (theoretical occupancy 8 of 64 warps). This is normal for an Ampere GEMM; the remaining gap to cuBLAS is tile and schedule choice.
- `matmul_kernel_smalltile` (32x32x32, 1 stage) reaches 46 TFLOP/s, Proton util 0.15. Each 32x32 output tile re-streams A and B: M·N·K·(1/BM + 1/BN) x 2 B = 8.6 GB of operand traffic per launch, against 1.6 GB for the tuned tile. At 2.93 ms that is about 2.9 TB/s, largely served from L2. With `num_stages=1` there is no `cp.async` software pipelining, so loads do not overlap MMAs. We would expect ncu to show high L2/LSU throughput, low tensor-pipe utilization and warp stalls dominated by long-scoreboard waits.
- `matmul_kernel_tuned` at 128x8192x8192 launches a grid of only 1 x 32 = **32 CTAs on 108 SMs** (0.3 waves). The shape is memory-bound: 138 MB of operands in 0.246 ms is 0.56 TB/s, and Proton reports util 0.28. cuBLAS runs the same shape in 0.098 ms (1.41 TB/s). ncu would report low achieved occupancy and "SM busy" and flag the tail effect. The fix would be a smaller BLOCK_N or split-K.

### 4.6 Triton Proton (Triton 3.6.0) — `scripts/prof_proton.py`, `scripts/proton_intra.py`

- **Session 1, tree.** CUPTI backend, shadow context; the workload's phases become `proton.scope`s; `hook="triton"` turns on the kernels' `launch_metadata` (FLOPs and bytes). Output is `expA.hatchet` (19 KB). Viewer output (`artifacts/proton/proton_viewer.txt`):

```
$ proton-viewer -m time/ms,tflop16/s artifacts/proton/expA.hatchet
├─ 6.316 217.595 gemm_triton_4096x4096x4096
│  └─ 6.316 217.595 matmul_kernel_tuned [M=4096,N=4096,K=4096]
├─ 29.643 46.365 gemm_triton_small_4096x4096x4096
│  └─ 29.643 46.365 matmul_kernel_smalltile [M=4096,N=4096,K=4096]
├─ 2.431 70.657 gemm_triton_128x8192x8192
│  └─ 2.431 70.657 matmul_kernel_tuned [M=128,N=8192,K=8192]
├─ 15.665 175.478 mlp_triton_fused
│  ├─ 7.911 173.739 matmul_bias_act_kernel [M=4096,N=2048,K=8192]
│  └─ 7.754 177.253 matmul_bias_act_kernel [M=4096,N=8192,K=2048]
├─ 20.682 nan mlp_unfused        (cuBLAS / ATen kernels carry no FLOP metadata -> nan)
│  ├─ 5.875 nan ampere_fp16_s16816gemm_fp16_256x128_ldg8_f2f_stages_32x3_nn
│  ├─ 2.315 nan _ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13AUnaryFunctor...MulFunctor...
│  ...
$ proton-viewer -m util ...   (max of FLOP and byte utilisation vs. device peak)
   matmul_kernel_tuned 4096³ 0.697 | smalltile 0.149 | tuned 2048³ 0.415 | tuned 128x8192x8192 0.279 | bias_act 0.557/0.568
```

- **Session 2, `context="python"`** (`expA_python.hatchet`, `proton_viewer_python_ctx.txt`). Kernel time is attributed to Python call paths, for example `workload.py:178@triton_mm -> triton/runtime/jit.py:744@run -> matmul_kernel_smalltile [M=4096,...] 29.36 ms`.
- **Session 3, `data="trace"`** (`expA_trace.chrome_trace`, 0.76 MB). This is a per-launch timeline whose `call_stack` carries the scope. It holds 2,300 kernels totalling 111.4 ms, the same kernel count as Kineto. It parses in Perfetto trace_processor.
- **PC sampling** (`mode="pcsampling"`, `pcsampling_attempt.log`) **failed and aborted the process**: `terminate called after throwing an instance of 'std::runtime_error' what(): Failed to execute cuptiPCSamplingStart with error 35`. Error 35 is CUPTI_ERROR_INSUFFICIENT_PRIVILEGES; this is the same counter restriction that blocks ncu.
- **Intra-kernel instrumentation** (`backend="instrumentation"`, `proton_intra.py`): **worked.** `pl.enter_scope`/`pl.exit_scope` markers were placed around the K main loop and the epilogue of a fused GEMM+bias+GELU kernel (4096x8192x2048, tile 128x128x64, 4 warps). Plain Triton DSL needs `pl.enable_semantic("triton")`. The instrumented output matched the uninstrumented output exactly (max err 0.0). Results:

```
$ proton-viewer -m normalized_cycles artifacts/proton/intra_mm_bias_gelu_tree.hatchet   (per warp)
└─ mm_bias_gelu_instrumented
   └─ 86910 kernel
      ├─ 78413 mainloop      (90.2 % of warp cycles)
      └─  6830 epilogue      (7.9 %: bias + tanh-GELU + fp16 store)
```

The trace mode (`intra_mm_bias_gelu_trace.chrome_trace.gz`) records 24,576 scope records: 2,048 CTAs x 4 warps x 3 scopes, each per SM ("Core") and per warp. See the image in Section 7. Each instrumented launch costs about 15.8 ms between CUDA events, against 0.68 ms uninstrumented, because Proton's profile-buffer handling runs inside the launch. The mode is therefore for attribution, not timing.

---

## 5. Cross-tool comparison

The tables below are `artifacts/compare/compare.md`, generated by `scripts/compare.py`. Every tool ran in **its own process at a different time**: running two CUPTI tools together fails (Section 4.4), and ncu could not run at all.

### 5.1 Same kernels, different tools: per-launch duration in µs, median / min over 10 launches

| phase | dominant kernel | CUDA events, no profiler (median/min; run-to-run spread of medians over 3 runs) | PyTorch Profiler | nsys | Proton (trace) | Proton (tree, avg) | ncu |
|---|---|---|---|---|---|---|---|
| gemm_cublas_4096³ | `ampere_fp16_s16816gemm_fp16_256x128…` | 570.9 / 551.9 (556–571) | 566.1 / 565.3 | 547.8 / 545.6 | 551.8 / 550.6 | 554.0 | ERR_NVGPUCTRPERM |
| gemm_triton_4096³ | `matmul_kernel_tuned` | 676.9 / 629.8 (630–678) | 671.1 / 670.2 | 619.9 / 618.9 | 625.2 / 624.3 | 631.6 | ERR_NVGPUCTRPERM |
| gemm_triton_small_4096³ | `matmul_kernel_smalltile` | 3130.9 / 2969.6 (3000–4151) | 3048.9 / 3030.3 | 2978.5 / 2919.8 | 2934.5 / 2928.9 | 2964.3 | ERR_NVGPUCTRPERM |
| gemm_cublas_2048³ | `sm80_xmma_gemm_f16f16_…160x128x32` | 82.9 / 78.8 (81–83) | 77.9 / 77.1 | 76.9 / 75.6 | 77.3 / 76.1 | 76.6 | ERR_NVGPUCTRPERM |
| gemm_triton_2048³ | `matmul_kernel_tuned` | 146.4 / 138.2 (138–146) | 137.8 / 137.6 | 134.2 / 133.9 | 134.5 / 134.4 | 132.6 | ERR_NVGPUCTRPERM |
| gemm_cublas_128x8192x8192 | `ampere_fp16_s16816gemm_fp16_256x128…64x3` | 106.5 / 99.3 (103–110) | 97.5 / 94.6 | 98.0 / 94.2 | 97.5 / 94.8 | 101.8 | ERR_NVGPUCTRPERM |
| gemm_triton_128x8192x8192 | `matmul_kernel_tuned` | 265.2 / 250.9 (252–266) | 253.2 / 253.0 | 246.7 / 246.3 | 246.5 / 246.1 | 243.1 | ERR_NVGPUCTRPERM |
| tiny_add_x200 | `vectorized_elementwise_kernel<…OnSelf_add<float>>` | (5.2 µs per op incl. launch gap) | 2.1 / 2.1 | 2.0 / 2.0 | 1.9 / 1.8 | 2.0 | ERR_NVGPUCTRPERM |

### 5.2 Same-process check: each tool against CUDA events recorded in the *same* run

Each tool's median kernel time vs. the median per-iteration CUDA-event time recorded in the same process (µs):

| phase | PyTorch Profiler | nsys | Proton (trace) |
|---|---|---|---|
| gemm_cublas_4096³ | 566.1 vs 570.5 (−0.8 %) | 547.8 vs 551.7 (−0.7 %) | 551.8 vs 556.5 (−0.9 %) |
| gemm_triton_4096³ | 671.1 vs 675.3 (−0.6 %) | 619.9 vs 623.6 (−0.6 %) | 625.2 vs 629.4 (−0.7 %) |
| gemm_triton_small_4096³ | 3048.9 vs 3052.8 (−0.1 %) | 2978.5 vs 2982.3 (−0.1 %) | 2934.5 vs 2938.7 (−0.1 %) |
| gemm_cublas_2048³ | 77.9 vs 82.1 (−5.0 %) | 76.9 vs 80.9 (−4.9 %) | 77.3 vs 81.1 (−4.7 %) |
| gemm_triton_128x8192x8192 | 253.2 vs 257.3 (−1.6 %) | 246.7 vs 250.6 (−1.6 %) | 246.5 vs 250.4 (−1.6 %) |

How to read the two tables:
- **Within one process, all three CUPTI-based tools agree with CUDA events to about 4 µs.** That constant is the inter-kernel gap plus the event record, so it shows up as −0.1 % on 3 ms kernels and −5 % on 80 µs kernels. For `gemm_cublas_128x8192x8192` it is larger (−5 % to −10 %) because cuBLAS adds a split-K memset to each iteration.
- **Across processes, the same kernel differs by up to about 8 %.** For example, `matmul_kernel_tuned` at 4096³ was 671 µs in the PyTorch Profiler run and 620 µs in the nsys run. The no-profiler runs alone spread from 630 to 678 µs. Each run's minimum is close to its median, so this is not time-slicing noise *within* a run. It is a run-level GPU state, consistent with a shared GPU under a shared power and clock budget; `dmon` showed SM clocks between 1275 and 1410 MHz. The variation is a property of the shared machine, not a disagreement between tools.
- Contamination is visible in development runs where the co-tenant was at 53 % mean SM. There, nsys recorded `matmul_kernel_smalltile` at 5.52 ms per launch instead of about 2.95 ms, and individual 0.55 ms cuBLAS launches at 3.1 ms. The outliers come in steps of about 2.5 ms (time slices). Medians and minima remain usable; sums and means do not.

MLP block, GPU kernel time per iteration (ms; sum of kernel durations / 10):

| phase | CUDA events (median iteration, no profiler) | PyTorch Profiler | nsys | Proton tree | Proton trace |
|---|---|---|---|---|---|
| mlp_unfused | 2.114 | 2.083 | 2.072 | 2.068 | 2.074 |
| mlp_torch_ops | 1.284 | 1.260 | 1.258 | 1.258 | 1.256 |
| mlp_compiled | 1.296 | 1.290 | 1.284 | 1.288 | 1.251 |
| mlp_triton_fused | 1.640 | 1.602 | 1.600 | 1.566 | 1.498 |

### 5.3 Overhead and friction

| tool | how measured | no-tool wall (s) | with-tool wall (s) | overhead | extra host time per launch (µs, from tiny ops) | co-tenant SM % mean/max |
|---|---|---|---|---|---|---|
| none (plain runs 1/2/3) | separate processes | 0.126 | 0.147 / 0.123 / 0.126 | +17 % / −2 % / 0 % (process-to-process noise) | ≈0 | 0/0 |
| PyTorch Profiler (CPU+CUDA, record_shapes) | in-process, interleaved x3, medians | 0.125 | 0.130 | **+4.2 %** | **+2.1** | 9/30 |
| PyTorch Profiler + with_stack | same | 0.125 | 0.131 | +5.0 % | +2.7 | 9/30 |
| Nsight Systems (cuda,nvtx,osrt,cublas) | separate process vs. median plain run | 0.126 | 0.127 | +1.1 % (within noise) | +2.0 (noisy, ±2) | 7/39 |
| Proton (CUPTI, shadow ctx, hook=triton) | in-process, interleaved x3, medians | 0.120 | 0.152 | **+26 %** | **+1.8** | 0/0 |
| Proton, python context | in-process, single run | 0.120 | 0.160 | +33 % | n/a | 0/0 |
| Proton intra-kernel instrumentation | CUDA events around one launch | 0.68 ms | 15.8 ms | ≈23x per launch | — | — |
| Nsight Compute | — | — | — | not runnable (ERR_NVGPUCTRPERM) | — | — |

Notes:
- Proton's +26 % is a **one-time start-up cost**. All of it lands in the first phase after `proton.start()`: `gemm_cublas_4096³` took 3.38 ms per iteration against 0.59 ms, which is about 28 ms once. Every later phase has the same wall time with and without Proton. For a long-running job this cost is negligible; for a 0.13 s region it dominates.
- The GPU-bound phases show essentially no slowdown under any of the tracing tools. Kernel tracing adds host work per launch (2–3 µs), not device time, so the overhead matters only for launch-bound code such as `tiny_add_x200` or decode-style small kernels.
- Post-processing: `export_chrome_trace` took 0.02 s and `key_averages()` table building 0.46 s. `nsys` report generation and export take about 5 s, more than half of the nsys step's 16 s. Proton `finalize()` took 0.01 s.
- Artifact sizes for 10 iterations of everything: Kineto JSON 3.9 MB; nsys-rep 2.9 MB (plus a 7.9 MB SQLite export, not kept); Proton tree 19 KB; Proton trace 0.76 MB; Proton intra-kernel trace 7.4 MB raw (0.35 MB gzipped).

Setup friction, ranked from least to most for this workload: Nsight Systems (preinstalled; worked as soon as CPU sampling was off), then PyTorch Profiler (in the wheel), then Perfetto (pip package plus a binary download on first use), then HTA (pip; works on single-rank traces), then Proton (in the Triton wheel, but `proton-viewer` needs an extra `llnl-hatchet` install and the `hook` argument is mis-documented). Nsight Compute could not run at all without host-level privileges.

---

## 6. Hotspot analysis

### H1 (operator level): unfused elementwise chain in the MLP, 44 % of GPU time

Kernel time per iteration of `mlp_unfused` is **2.08 ms**. The two cuBLAS GEMMs take **1.16 ms**. **Eleven elementwise kernels take 0.92 ms (44 %)**. Nine of them each make a full pass over a 4096x8192 fp16 tensor (64 MiB).

Taken individually, the elementwise kernels are not inefficient. `tanh` moves 134 MB in 84 µs (1.6 TB/s), and the binary `mul` moves 201 MB in 119 µs (1.7 TB/s), both close to HBM bandwidth. The cost comes from the **number of passes**. The slowest single elementwise kernel is the broadcast bias add `[4096,8192] + [8192]`: 147 µs, about 0.9 TB/s, because broadcasting forces the non-vectorized `elementwise_kernel<128,4,…nocast>` path.

How each tool exposed the hotspot:

| tool | how the hotspot showed up |
|---|---|
| PyTorch Profiler | `key_averages` rows for `aten::mul/add/pow/tanh` with input shapes `[4096, 8192]`, about 1.5–2.3 ms per 10 calls each, next to the `mlp_unfused` annotation. The Gantt chart built from the Kineto trace (Section 7) makes the red block between the two GEMMs obvious. |
| Perfetto SQL | `phase_breakdown`: `mlp_unfused / elementwise` is 110 kernels, 9.22 ms out of 20.9 ms. `mlp_unfused_kernels` ranks the individual ops. |
| HTA | Kernel breakdown: elementwise kernels appear individually (2.3 ms, 2.2 ms) and inside "others" (10.2 ms). HTA has no notion of phases, so it gives a whole-trace view only. |
| nsys | `nvtx_kern_sum` per NVTX range: the `:mlp_unfused` row group, with medians and minima per kernel. |
| Proton | Scope `mlp_unfused`: 20.7 ms, of which the two GEMMs are 11.5 ms and the rest is elementwise children (names are mangled). |

**Fix, verified.** Two library-level changes:
- `mlp_torch_ops`: the bias goes into the cuBLASLt `addmm` epilogue and one `F.gelu(tanh)` kernel replaces the chain.
- `mlp_compiled`: Inductor fuses bias plus the whole GELU chain into `triton_poi_fused_add_mul_pow_tanh_0` (87.5 µs) and bias2 plus the residual into `triton_poi_fused_add_1` (22.7 µs).

Both cut the elementwise time from 0.92 ms to **0.11 ms**:

| variant | CUDA-event time per iteration (no profiler) | speed-up vs. unfused | kernels per iteration |
|---|---|---|---|
| mlp_unfused | 2.114 ms | 1.00x | 13 |
| mlp_torch_ops | 1.284 ms | **1.65x** | 4 |
| mlp_compiled (Inductor) | 1.296 ms | **1.63x** | 4 |
| mlp_triton_fused (our Triton GEMM with bias+GELU / bias+residual epilogues) | 1.640 ms | 1.29x | 2 |

### H2 (kernel level): Triton tile configuration

At 4096³, `matmul_kernel_smalltile` (32x32x32, 1 stage) takes **2.93–3.05 ms**. `matmul_kernel_tuned` takes 0.62–0.67 ms and cuBLAS 0.55–0.57 ms. Proton's launch metadata turns these times into 46 vs. 218 TFLOP/s (util 0.15 vs. 0.70), and every timeline tool shows the small-tile kernel as the single largest GPU consumer: 27 % of all GPU time in the PyTorch Profiler table and in HTA. The *why* would come from ncu (L2/LSU-bound, unpipelined loads), which is assessed in Section 4.5 but not measured.

### H3 (shape level): skinny GEMM under-fills the GPU

At 128x8192x8192 (a decode-like shape), the tuned Triton tile launches only 32 CTAs. It takes 0.246 ms against 0.098 ms for cuBLAS (2.5x slower), and Proton util is 0.28: byte-bound at 0.56 TB/s.

### H4: why the fused Triton MLP is still slower than `torch.compile`

`mlp_triton_fused` launches no elementwise kernels, yet each of its GEMMs takes about 0.78–0.80 ms against 0.57–0.60 ms for cuBLAS (Proton: 174–177 TFLOP/s, util 0.56). Proton's **intra-kernel instrumentation** shows that the fused epilogue (bias, tanh-GELU and store) accounts for only **7.9 % of warp cycles**, against 90.2 % for the K main loop. Fusing the epilogue is therefore almost free. The remaining gap to cuBLAS is in the main-loop tiling (the fixed tutorial config was not tuned for these shapes), not in the fusion.

---

## 7. Visualization

No GUI was available on the machine, so the images below were rendered with matplotlib from the collected data. They are in the artifacts tarball; the Gantt chart is also committed as `docs/Images/ProfilingGpuMlpGantt.png` and shown here. The raw traces are kept for GUI tools.

| file | content |
|---|---|
| `artifacts/images/mlp_gantt.png` | GPU-kernel Gantt chart of one iteration of each MLP variant, from the Kineto trace. The unfused chain of 11 red kernels sits between two GEMMs. |
| `artifacts/images/mlp_breakdown.png` | GPU time per iteration stacked by kernel class: unfused 1.16 GEMM + 0.92 elementwise; torch_ops 1.15 + 0.11; compiled 1.18 + 0.11; Triton 1.60. |
| `artifacts/images/gemm_kernels.png` | Every launch (dots) and median for each GEMM phase, log scale |
| `artifacts/images/cross_tool.png` | Median per-launch time of the same kernels from CUDA events, PyTorch Profiler, nsys and Proton |
| `artifacts/images/proton_intra_sm_timeline.png` | Proton intra-kernel records: CTAs on the first 6 SMs (main loop vs. epilogue) and per-warp cycle histograms |

![MLP Gantt](../../../docs/Images/ProfilingGpuMlpGantt.png)

Trace files for GUIs:
- `artifacts/torch_profiler/kineto_trace.json`: open in ui.perfetto.dev or chrome://tracing.
- `artifacts/nsys/expA.nsys-rep`: open in the Nsight Systems GUI.
- `artifacts/proton/expA_trace.chrome_trace` and `artifacts/proton/intra_mm_bias_gelu_trace.chrome_trace.gz`: open in ui.perfetto.dev.
- `artifacts/proton/*.hatchet`: view with `proton-viewer`.

The Kineto trace and both Proton traces were checked to parse in Perfetto's trace_processor, which uses the same importer as the UI: 2,300 kernels and 24,576 intra-kernel records respectively. The nsys report was checked by running `nsys stats` on it. Opening them in the GUIs was not done here.

---

## 8. Observed limitations and setup friction

| tool | limitation or friction observed here |
|---|---|
| all GPU tools | **Shared, time-sliced GPU.** A CUPTI kernel duration spans the kernel's start to its end. If the co-tenant's context gets a time slice in the middle of our kernel, that time is counted as ours. Outliers come in steps of about 2.5 ms. Run-level GPU state (clocks/power) also moves medians by up to about 8 % between processes. Only within-run comparisons and medians or minima are robust. **Two CUPTI tools cannot run at once** (`CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED`). |
| PyTorch Profiler | `key_averages()` mixes CPU `user_annotation` rows with GPU `gpu_user_annotation` rows of the same name. For example, `mlp_unfused` appears twice, and the GPU row reports the GPU *span* (`tiny_add_x200`: 17.2 ms "Self CUDA" although its kernels sum to 4.2 ms). Kineto emits a GPU-side annotation only for the innermost `record_function`, so `mlp_compiled` (which wraps Inductor's own `## Call CompiledFxGraph` range) has no GPU span. Use correlation ids instead (as `trace_utils.py` and the Perfetto SQL do). Triton kernels (launched with `cuLaunchKernelEx`, outside any aten op) appear only as kernel-name rows. |
| Perfetto | Needs network access at first use to fetch `trace_processor_shell` (or pass `--bin`). Joins by time containment on GPU annotations miss nested ranges; joining on `args.correlation` is reliable. |
| HTA 0.5.0 | Loaded the single-rank trace without `distributedInfo`, so no workaround was needed. Its kernel statistics are aggregated per rank, so with one rank the min/max/stddev columns are degenerate. It has no awareness of user phases. Plots need plotly/kaleido, so only DataFrames were saved. It emits pandas FutureWarnings. |
| Nsight Systems | CPU IP sampling and context-switch tracing were disabled (`perf_event_paranoid=2` in the container). `--gpu-metrics-devices` fails with ERR_NVGPUCTRPERM. Without `--capture-range`, the report includes warm-up and torch.compile, so `cuda_gpu_kern_sum` counts more instances than the measured region; scope with `nvtx_kern_sum`. Report post-processing takes several seconds. Running `nsys stats` a second time on the same report printed "Existing SQLite export found … older than input file" and **exited without producing any report**; the script now reads the exported `.sqlite` instead. |
| Nsight Compute | **Not usable in this container.** Every run, including `LaunchStats`/`Occupancy` only, ended with `ERR_NVGPUCTRPERM`, because the driver sets `RmProfilingAdminOnly: 1`. Fixing this requires host root or `SYS_ADMIN` for the container. |
| Proton (Triton 3.6.0) | The `proton.start()` docstring says `hook ∈ [None, "launch"]`, but `profile.py` registers the launch-metadata hook only for `hook == "triton"`. With `"launch"` the FLOP and byte metrics are silently missing, and `proton-viewer -m tflop16/s` then fails with *"Metric flops16 is not found"*. `proton-viewer` needs `pip install llnl-hatchet`. Session start-up costs about 28 ms, all landing in the first scope. Non-Triton kernels appear under mangled names. Only Triton kernels carry FLOP/byte metrics; cuBLAS and ATen kernels show `nan`. PC sampling **aborts the process** with CUPTI error 35 (insufficient privileges); this cannot be caught from Python. |
| Proton intra-kernel | Only Gluon is instrumented by default; plain Triton needs `pl.enable_semantic("triton")`, and Proton warns that compiler rewrites such as pipelining can move code across markers. Scope durations are cycle counts, written to the Chrome trace as µs under an assumed `Frequency (MHz): 1000`. CTA start offsets appear to be global-time based, so up to three CTAs on one SM seem to overlap although only two fit. Only unit-free shares (90 % / 8 %) are used here. Each instrumented launch costs about 23x its normal time. |

## 9. Verified here vs. not verified (documented only)

| tool | verified here (by running it, artifacts above) | not verified: documented capability or expectation only |
|---|---|---|
| PyTorch Profiler / Kineto | CPU+CUDA activity tracing through CUPTI; `record_function` ranges; `record_shapes`; `with_stack`; `key_averages` sorted by device time and grouped by shape; Chrome-trace export; measured overhead +4–5 % and about 2 µs per launch | `schedule()`/`on_trace_ready` for long jobs, the TensorBoard plugin, memory profiling (`profile_memory`), `experimental_config` hardware counters, `PrivateUse1` accelerator integration, opening the trace in the Perfetto GUI |
| Perfetto | trace_processor Python API loads Kineto and Proton Chrome traces; SQL over the slice, thread_track and args tables; correlation-id joins; per-track and per-phase aggregation | Perfetto UI, native Perfetto SDK/`track_event` instrumentation, `traced` system tracing, Android/Linux ftrace data sources |
| HTA | Loading a single-rank trace; kernel, temporal and idle-time breakdowns; kernel launch stats; queue-length summary | Multi-rank communication/computation overlap, critical-path analysis, trace diff, CUPTI counter analysis, plotting |
| Nsight Systems | CUDA API, kernel, NVTX, OSRT and cuBLAS tracing; `nsys stats` reports (kernel sum, NVTX sum, NVTX-kernel sum, NVTX GPU projection, API sum); `.nsys-rep` produced. Verified **failures**: GPU-metrics sampling (ERR_NVGPUCTRPERM) and coexistence with Kineto (CUPTI multiple-subscriber error). | CPU IP and backtrace sampling, OS context switches (blocked by `perf_event_paranoid`), GPU metrics (blocked), the GUI timeline, NCCL/MPI tracing, Python sampling |
| Nsight Compute | **Only the failure**: ERR_NVGPUCTRPERM for every section set | **Everything else.** SOL, roofline, occupancy, memory and compute workload analysis, source/SASS view, kernel replay. Section 4.5 is an architecture-based expectation, not a measurement. |
| Triton Proton | CUPTI backend tree profile with scopes; `launch_metadata` FLOPs and bytes giving `tflop16/s`, `gbyte/s` and `util` in `proton-viewer`; Python-context call paths; trace data mode; **intra-kernel instrumentation** (per-warp cycles per scope, tree and trace). Verified **failure**: PC sampling (CUPTI error 35, process abort). | PC-sampling results (stall reasons per instruction), the ROCm/roctracer backend, Gluon instrumentation, the `mma` instrumentation mode, `--diff-profile` comparisons |

## 10. Files

```
pretask_profiling/expA/
├── RESULTS.md                  this report
├── run_all.sh                  reproduces everything (calls setup_venv.sh if ./venv is missing)
├── setup_venv.sh               fresh venv: torch 2.11.0+cu128 (Triton 3.6.0), HTA 0.5.0, perfetto 0.59.1, llnl-hatchet
├── scripts/
│   ├── workload.py             phases, Triton GEMM (from tutorial 03) with fused epilogues, MLP variants, NVTX/record_function/proton scopes
│   ├── prof_torch.py           PyTorch Profiler: tables, Chrome trace, interleaved overhead measurement
│   ├── analyze_perfetto.py     trace_processor SQL queries
│   ├── analyze_hta.py          HTA analyses (with distributedInfo fallback)
│   ├── plot_timeline.py        Gantt chart, breakdown and GEMM-launch images from the Kineto trace
│   ├── trace_utils.py          Kineto parsing, kernel-to-phase mapping through correlation ids
│   ├── run_nsys.sh / run_ncu.sh
│   ├── prof_proton.py          Proton sessions (tree, python context, trace) and the PC-sampling attempt
│   ├── proton_intra.py, plot_intra.py   Proton intra-kernel instrumentation and its plot
│   ├── compare.py              cross-tool tables and figure
│   └── env_info.sh, gpu_state.sh
└── artifacts/
    ├── env/            env.txt, pip_freeze.txt, gpu_state.csv, pmon_*/dmon_* (co-tenant load, clocks), step_times.csv, logs
    ├── plain/          3 no-profiler runs (JSON with per-phase CUDA-event times)
    ├── torch_profiler/ kineto_trace.json, key_averages_*.txt/json, overhead.json, kernels_by_phase.csv
    ├── perfetto/       perfetto_queries.txt + one CSV per query
    ├── hta/            hta_log.txt + CSVs
    ├── nsys/           expA.nsys-rep, nsys_stats.txt, stats_*.csv, run_summary.json, gpu-metrics attempt log
    ├── dual/           nsys + PyTorch Profiler in the same process (CUPTI conflict log)
    ├── ncu/            three ERR_NVGPUCTRPERM logs (with the exact commands)
    ├── proton/         expA*.hatchet, expA_trace.chrome_trace, proton_viewer*.txt, intra_* (trace gzipped), pcsampling_attempt.log
    ├── compare/        compare.md, per_launch_kernel_us.csv, same_run_check.csv, mlp_per_iter_ms.csv, overhead.csv
    └── images/         mlp_gantt.png, mlp_breakdown.png, gemm_kernels.png, cross_tool.png, proton_intra_sm_timeline.png
```

Removed to save space: the nsys SQLite export (7.9 MB; regenerate with `nsys export --type sqlite`) and HTA's copied input trace. No file exceeds 4 MB. The home-directory user name in paths inside text artifacts was replaced by `USER`.

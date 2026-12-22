# Survey of AI Compiler and Runtime Profiling Tools

This report answers issue #1036. It surveys the main profiling tools for AI
frameworks, compilers and runtimes and runs two kinds of experiments: one
AI workload on a GPU, and one compiler plus one inference runtime on a RISC-V
board. It ends with a recommendation for profiling support in Buddy Compiler
and the RuyiAI stack.

- The detailed notes for every tool, the full comparison matrix (24 rows) and
  287 references are in [ProfilingSurveyNotes.md](ProfilingSurveyNotes.md).
- The experiments, with scripts, raw outputs and reproduction steps, are in
  [examples/BuddyProfiling](../examples/BuddyProfiling/README.md).

**Evidence labels.**

- **[V]** marks a result we verified by running the tool in this work. The
  experiment and its section are named next to the result.
- **[D]** marks a capability we only took from documentation or source code,
  with a reference number.

A tool that is not marked [V] was not run.

## 1. Key findings

1. **The GPU tools agree with each other.**
   - In one process, PyTorch Profiler, Nsight Systems and Proton report the
     same kernel durations as CUDA events, to within about 4 µs [V, A].
   - Their cost is host time per kernel launch, about 2 µs [V, A]. Only
     launch-bound code slows down noticeably.
   - Nsight Compute and every other counter-based mode need GPU counter
     permission. In a container without it they fail [V, A].
2. **On RISC-V, Linux perf is the tool that works today, and it works on the
   SpacemiT K3 without root.**
   - Both core types (X100, and the A100 AI cores) count `cycles`,
     `instructions` and branches exactly. Both support PMU overflow sampling
     [V, B1].
   - The gaps:
     - The generic cache and TLB events behave differently on the two core
       types.
     - Raw events have no names.
     - No PMU event for the IME matrix unit was found.
     - DWARF call-graph unwinding fails on riscv64 with the board's perf
       build [V, B1].
3. **perf already resolves Buddy kernels by name.**
   - The `.rax` loader extracts the model `.so` to a regular, unstripped file,
     and the codegen names each kernel after its op, shape and IME use (for
     example `k3_q4_glu_m1_k2048_n6144_rms`) [V, B1].
   - Per-kernel shares from perf agree with Buddy's `BUDDY_THREAD_POOL_PROFILE`
     to within 2.1 percentage points [V, B1].
   - Neither tool gives a timeline per layer or per token.
4. **Buddy already has a compiler-side trace abstraction, `buddy_trace`, but
   it is not connected to the deployment path** [D 49–53].
   - It inserts observation points at graph nodes and at linalg or
     accelerator ops.
   - Its Linux runtime is out of tree. It reads `rdcycle`, which traps in
     Linux user space by default since kernel 6.6 [D 23, 39].
   - `tools/buddy-codegen`, `.rax` packages and `buddy-cli` do not use it.
   - Five open pull requests propose other timers or trace dialects (#388,
     #648, #657, #665, #781). Each prints durations in its own format, and
     none writes a timeline [D 62–66].
5. **Profiling compile time found two clear hotspots** [V, B2]. Upstream MLIR
   and LLVM flags were enough to find both.
   - **Buddy model build:** the Python frontend takes 94.6 % of the 131 s
     build. Most of it is single-threaded int4 quantization.
   - **Triton-RISCV kernel compile:** every process spends about 0.4 s hashing
     the 484 MB `libtriton.so`, even on a cache hit.
6. **A timeline tracer runs on RISC-V.** The Perfetto SDK builds and runs
   natively on the K3. Its traces, and `perf script` output, load into
   Perfetto's SQL engine [V, B1].
7. **Recommendation (Section 7).**
   - Complete `buddy_trace` into an in-tree runtime that writes Chrome-trace
     JSON (Perfetto). Feed it from the generation loop, the thread pool and
     compiler-inserted regions, timestamped with `CLOCK_MONOTONIC`, with
     optional perf self-monitoring counters.
   - Join it with perf samples through kernel symbols.
   - For Triton-RISCV, add a CPU Proton backend; SpacemiT's spine-triton is a
     precedent [D 47].

## 2. Scope and method

**Tools.**

- Eight core tools, as listed in the issue:
  - PyTorch Profiler / Kineto
  - Triton Proton
  - Nsight Systems
  - Nsight Compute, with CUPTI as the substrate it shares with the others
  - Tracy
  - Perfetto
  - Linux perf with FlameGraph
  - MLIR/LLVM facilities
- The additional tools the issue asks for: ROCm profilers, XProf, IREE and
  HTA.
- Others relevant to RISC-V: uftrace, LLVM XRay, eBPF, Intel VTune/ITT, the
  PyTorch PrivateUse1 profiler plugin, and the profilers in SpacemiT's AI
  stack.

**Hardware and experiments.**

| Experiment | Hardware | What was profiled |
|---|---|---|
| A: AI workload | NVIDIA A800-80GB, shared with other users, in a container without root | fp16 GEMMs (cuBLAS and a Triton kernel) and an MLP block, with 6 tools |
| B1: inference runtime | SpacemiT K3 (8 X100 cores + 8 A100 AI cores with the IME matrix extension), Linux 6.18, no root | `buddy-cli` running Qwen3-1.7B (int4 w4g32 `.rax`) on the A100 cores, profiled with perf |
| B2: compiler | x86 host | Buddy's model build (Qwen3-1.7B for K3) and Triton-RISCV kernel compiles |

The GPU and the board were shared, so we report medians and minima, and we
compare tools mainly within one run.

## 3. Tool landscape

The tools fall into four groups. A full design will need at least one tool
from each.

| Group | Granularity | Tools |
|---|---|---|
| Framework and runtime timelines | Python and framework op → runtime API → device kernel | PyTorch Profiler/Kineto, Nsight Systems, XProf, rocprofiler-systems, HTA (offline analysis) |
| Kernel and hardware | Kernel → instruction → HW counter | Nsight Compute, CUPTI, Proton (incl. intra-kernel), rocprofiler-compute, Linux perf, VTune |
| General tracing infrastructure | Any app-defined event, system events | Perfetto, Tracy, uftrace, LLVM XRay, eBPF |
| Compile time | Pass, pattern, codegen phase | MLIR pass timing and action profiling, LLVM `-time-passes` / `-time-trace`, IREE's compiler tracing |

### 3.1 Core tools in brief

The six dimensions the issue asks for are covered tool by tool in the notes.
The points that matter for a design are these:

- **PyTorch Profiler / Kineto** [D 1–6]
  - *Collection:* RecordFunction callbacks for operators; the vendor activity
    APIs (CUPTI, ROCm, XPU) for device work.
  - *Correlation:* an "External id" and flow events link CPU ops to kernels
    in Chrome-trace JSON.
  - *Extensibility:* out-of-tree devices plug in through
    `REGISTER_PRIVATEUSE1_PROFILER`.
  - *Counters:* optional per-operator CPU counters through `perf_event_open`.
  - [V, A]: overhead +4.2 % in wall time, about 2.1 µs per launch.
- **Triton Proton** [D 7–9]
  - *Collection:* scopes and launch hooks over the CUPTI or rocprofiler
    backends; PC sampling; compiler-inserted intra-kernel timing.
  - *Output:* Hatchet or Chrome trace.
  - *Extensibility:* third-party backends can be registered. There is no CPU
    backend upstream.
  - [V, A]:
    - FLOP and byte metrics, call paths, trace mode and intra-kernel scopes
      all worked.
    - PC sampling aborted the process without counter permission.
    - The documented `hook="launch"` does not enable the FLOP metrics; only
      `hook="triton"` does.
- **Nsight Systems** [D 10]
  - *Collection:* a system timeline built from CUPTI, API interposition, Linux
    perf sampling and GPU metrics; NVTX ranges.
  - *Output:* `.nsys-rep`, which exports to SQLite.
  - *Limits:* proprietary; NVIDIA hosts only.
  - [V, A]: kernel and NVTX summaries worked. GPU metrics and CPU sampling were
    blocked by permissions. Two CUPTI clients cannot run at once.
- **Nsight Compute** [D 11–13]
  - *Collection:* kernel replay to collect many counters (Speed of Light,
    roofline, memory and warp-stall analysis); SASS patching.
  - *Limits:* counter access is admin-only by default.
  - [V, A]: only the failure (`ERR_NVGPUCTRPERM`). Its expected results are
    given as an architecture-based assessment in Experiment A.
- **Tracy** [D 14–15]
  - *Collection:* manual zones (about 2 ns each) streamed live to a GUI;
    optional sampling through `perf_event_open`.
  - *RISC-V:* not a listed platform. The timer falls back to `clock_gettime`,
    and the bundled Capstone has no RISC-V disassembly.
  - Not run here.
- **Perfetto** [D 16–18, 45]
  - *Components:* a protobuf trace format, an in-process or system tracing
    SDK, a web UI and a SQL trace processor.
  - *Imports:* Chrome JSON, `perf script` text, pprof and others.
  - *RISC-V:* riscv64 is supported in the source, but no official binaries
    are released.
  - [V, A and B1]: the SDK built on the K3; SQL ran over Kineto, Proton, perf
    and compiler traces.
- **Linux perf / FlameGraph** [D 19–23]
  - *Collection:* `perf_event_open` counting and overflow sampling, probes,
    AUX-area hardware trace, jitdump for JIT code.
  - *Limits:* `perf_event_paranoid` controls what an unprivileged user can do.
  - [V, B1]: see Section 5.2.
- **MLIR/LLVM** [D 24–29]
  - *Compile time:*
    - `-mlir-timing` (tree, list or JSON totals);
    - `--profile-actions-to`, a Chrome trace of every pass and pattern
      application;
    - `-mlir-pass-statistics`;
    - LLVM `-time-passes` and `-time-trace` (Chrome JSON).
  - *Generated code:* LLVM XRay instruments the generated program itself
    (RISC-V support since Dec. 2024).
  - [V, B2]: everything worked except pass statistics, which are compiled out
    of release builds.

### 3.2 Additional tools in brief

- **AMD ROCm** [D 30–31]
  - rocprofiler-sdk is the tool library; rocprofv3 is its CLI.
  - rocprofiler-systems adds binary instrumentation and sampling, and writes
    Perfetto traces.
  - rocprofiler-compute adds counter-based roofline analysis.
  - All three are tied to AMD GPUs.
- **OpenXLA XProf** [D 32–33] collects XSpace/XPlane protobufs through
  `ProfilerInterface` plug-ins, including PJRT plug-ins. It has no riscv64
  wheels.
- **IREE** [D 34–35] instruments both the compiler and the runtime with Tracy.
  HAL dispatch zones carry source locations. It also has a `.ireeprof` format
  that renders to Perfetto. Of all the stacks surveyed, it is the closest
  reference design for an MLIR-based stack.
- **HTA** [D 36] analyses Kineto traces offline. [V, A]: it loaded a
  single-GPU trace without workarounds.
- **uftrace** [D 37] (riscv64 since v0.15) and **eBPF/bpftrace** [D 38] give
  function and probe tracing on RISC-V Linux.
- **SpacemiT's AI stack** already emits Chrome-trace JSON:
  - its ONNX Runtime execution provider [D 46];
  - its llama.cpp fork (`GGML_TRACE`) [D 48];
  - spine-triton, which has a CPU Proton backend with perf_event counters and
    launcher-level kernel capture [D 47].

## 4. Comparison matrix

Documented properties come from [D] references. The **Here** column says what
we verified in our experiments. The 24-row matrix, which adds XRay, uftrace,
eBPF, VTune, CUPTI, the PrivateUse1 plug-in and Buddy's two facilities, is in
the notes.

| Tool | Granularity | Mechanism | Data format | Extensibility | HW / OS dependency | Open source | Overhead | Usable on RISC-V Linux | Here |
|---|---|---|---|---|---|---|---|---|---|
| PyTorch Profiler / Kineto | Op, runtime API, kernel; per-op CPU counters | Callbacks + vendor activity APIs | Chrome JSON with correlation ids | `record_function`; PrivateUse1 plug-in | Device data needs CUPTI, ROCm or XPU | Yes (BSD) | +4.2 % here | Partial: CPU ops only; device data needs a plug-in | [V, A] |
| Triton Proton | Scope, kernel, intra-kernel, instruction | CUPTI / rocprofiler callbacks, PC sampling, compiler-inserted timers | Hatchet, Chrome trace | Scopes, launch hooks, third-party backends | NVIDIA or AMD GPU | Yes (MIT) | ~28 ms start-up; intra-kernel ~23x per launch | No upstream CPU backend | [V, A] |
| Nsight Systems | System timeline | CUPTI, interposition, perf sampling | `.nsys-rep` → SQLite | NVTX, plug-ins | NVIDIA GPU; x86/Arm hosts | No | +1.1 % here (noise) | No | [V, A] |
| Nsight Compute | Kernel, HW counters, SASS | Kernel replay, counters | `.ncu-rep` | Sections, rules (Python) | NVIDIA GPU, admin counters | No | Replay serializes kernels | No | failure only |
| Tracy | Zone, frame, lock, sampled stack | Manual instrumentation + perf sampling | `.tracy` | C/C++/Python API | HW timer on x86/Arm only | Yes (BSD-3) | ~2 ns per zone [D] | Partial: fallback timer, no RISC-V disassembly | — |
| Perfetto | App + system timeline | SDK track events, ftrace, perf; importers | Protobuf; imports Chrome JSON, perf text | Custom data sources, SQL | Root for system data | Yes (Apache-2.0) | Not quantified | Yes: SDK builds natively; no official binaries | [V, A, B1] |
| Linux perf + FlameGraph | Thread, function, instruction, HW events | `perf_event_open` counting and sampling, AUX trace | `perf.data`, `perf script` | Vendor event JSON, probes, jitdump | Kernel PMU driver, `perf_event_paranoid` | Yes (GPL-2.0) | 0.8 % (stat), 3.7 % (record 499 Hz) here | Yes; sampling needs Sscofpmf | [V, B1] |
| MLIR / LLVM timing | Pass, pattern, codegen phase | PassInstrumentation, timers, action observers | Text/JSON totals; Chrome JSON | Custom instrumentations | None (host) | Yes (Apache-2.0 + LLVM exception) | Not quantified | Yes | [V, B2] |
| ROCm profilers | API, kernel, counters, threads | Runtime registration, replay, binary instrumentation | rocpd SQLite, Perfetto | Tool libraries | AMD GPU + ROCm | Yes (MIT) | — | No | — |
| XProf | Step, HLO op, kernel | `ProfilerInterface` collectors | XSpace protobuf | PJRT profiler plug-in | TPU/GPU | Yes (Apache-2.0) | — | No | — |
| IREE tracing | Compiler pass, runtime call, dispatch with source location | Tracy macros, HAL profiling sink | `.tracy`, `.ireeprof` → Perfetto | Pluggable tracing provider | Per HAL driver | Yes (Apache-2.0 + LLVM exception) | — | Partial | — |
| HTA | Rank, stream, kernel aggregates | Offline Kineto analysis | DataFrames | Name patterns | Any host | Yes (MIT) | Offline | Partial (CPU-only traces give little) | [V, A] |
| uftrace | Function entry/exit | `-pg`, patchable entry, dynamic patching | Own format → Chrome JSON | Scripts, SDT | Linux | Yes (GPL-2.0) | Per call | Yes (since v0.15) | — |

## 5. Hands-on experiments

### 5.1 Experiment A: PyTorch and Triton matmul on a GPU

The workload, in [gpu/](../examples/BuddyProfiling/gpu/README.md):

- fp16 GEMMs at 4096³, 2048³ and 128×8192×8192, run two ways: cuBLAS through
  `torch.matmul`, and a Triton kernel adapted from Triton tutorial 03 [59];
- the same Triton kernel with a deliberately poor tile;
- an MLP block written with an unfused elementwise chain, plus three fused
  variants.

Each phase is marked with one helper that opens an NVTX range, a
`record_function` range and a `proton.scope` under the same name.

**The tools agree.** Within one process, PyTorch Profiler, Nsight Systems and
Proton match CUDA events to within about 4 µs:

- −0.1 % on 3 ms kernels;
- −5 % on 80 µs kernels, where the 4 µs gap is a larger share.

Across separate runs, the same kernel varied by up to 8 %. For example, cuBLAS
4096³ took 548–566 µs. This variation is the state of the shared GPU, not a
disagreement between tools. Two CUPTI-based tools cannot run in one process
(`CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED`).

**Overhead.**

| Tool | Wall-time overhead | Extra host time per launch |
|---|---|---|
| PyTorch Profiler | +4.2 % | 2.1 µs |
| Nsight Systems | +1.1 % (within noise) | about 2 µs |
| Proton | One-time start-up of about 28 ms | 1.8 µs |

GPU-bound phases were not slowed down by any tracing tool.

**Hotspot.** The unfused MLP takes 2.08 ms of kernel time per iteration:

- 2 cuBLAS GEMMs: 1.16 ms;
- 11 elementwise kernels: 0.92 ms (44 %).

Each elementwise kernel already runs near HBM bandwidth (1.6–1.7 TB/s). The
cost is the number of passes over the data. Every tool exposed this:

- `key_averages` grouped by input shape;
- a Perfetto SQL breakdown per phase;
- the HTA kernel breakdown;
- `nsys nvtx_kern_sum`;
- the Proton scope tree.

Fixes measured with CUDA events:

| Variant | Time per iteration | Speed-up |
|---|---|---|
| bias in the `addmm` epilogue + one GELU kernel | 1.284 ms | 1.65x |
| `torch.compile` (Inductor fuses the chain) | 1.296 ms | 1.63x |
| our Triton GEMM with a fused epilogue | 1.640 ms | 1.29x |

Proton's intra-kernel instrumentation explains why the Triton version is
slower: the fused epilogue takes 7.9 % of warp cycles and the K loop 90.2 %.
The remaining gap is in the GEMM main-loop tiling, not in the fusion.

Proton's FLOP metrics also flagged two kernel-level problems:

- the small-tile kernel reached 46 TFLOP/s, against 218 TFLOP/s for the tuned
  one;
- at the skinny decode-like shape 128×8192×8192, the Triton kernel was 2.5x
  slower than cuBLAS. It launches only 32 CTAs on 108 SMs.

![Kernel Gantt chart of one iteration of each MLP variant](Images/ProfilingGpuMlpGantt.png)

**Limitations.** GPU performance counters are admin-only on this machine
(`RmProfilingAdminOnly: 1`). This blocked three things:

- Nsight Compute entirely;
- Nsight Systems GPU metrics;
- Proton PC sampling, which aborted the process with CUPTI error 35.

Their expected output is assessed from the architecture in the experiment
record. It is not claimed as measured.

### 5.2 Experiment B1: the Buddy inference runtime on a RISC-V board

The workload, in [k3/](../examples/BuddyProfiling/k3/README.md):

- `buddy-cli` (v0.1.7) runs Qwen3-1.7B in w4g32 on the 8 A100 cores of a
  SpacemiT K3.
- The input is a 458-token prompt, followed by 128 decode steps.
- perf 6.18.3 runs as a normal user, with `perf_event_paranoid=2`.
- A FIFO gate (`perf ... --control`) enables the events only for the
  inference window. This leaves out weight loading and tokenization.

**PMU** [V]. The SBI PMU driver exposes one `cpu` PMU for both core types.

| Event | X100 | A100 |
|---|---|---|
| `cycles`, `instructions`, `branches`, `branch-misses` | exact | exact |
| L1D loads/stores, L1I, some TLB misses, stall cycles | count | count; stall semantics differ |
| L1D prefetch, dTLB loads/stores, iTLB loads | count | always 0 |
| `cache-misses`, `cache-references`, LLC, `ref-cycles`, `bus-cycles` | not supported | not supported |
| Raw codes 0x01–0x3f | accepted | accepted, but with different meanings |
| An event for the IME matrix unit | none found | none found |
| Overflow sampling (`perf record -e cycles:u`) | works | works |

At least 12 counters run without multiplexing. Upstream perf has no
event-name file for these cores [D 40, 42].

**Phases and hotspots** [V], from gated `perf stat` and `perf record`:

| | Prefill | Decode |
|---|---|---|
| IPC | 0.282 | 0.214 |
| Share of inference cycles | 21 % | 79 % |

- **Decode is memory-bound.** It misses L1D for about 1.33 GB per token, about
  30 GB/s. That is the DRAM ceiling we measured on this board with a separate
  bandwidth test.
- **The top kernels**, by share of cycles:

  | Kernel | Share |
  |---|---|
  | decode gate+up GEMV `k3_q4_glu_m1_k2048_n6144_rms` | 26 % |
  | decode attention | 10 % |
  | LM head | 10 %, at the lowest IPC of all (0.17) |
  | down projection | 9 % |
  | prefill IME step | 9 % |

  The thread pool's spin loops take about 11 %.
- **`perf annotate` decodes the IME instructions** (`smt.vmadot.hp`). They get
  only about 6 % of the IME step's samples; the rest pile up behind the
  operand loads. The step waits on memory, not on the matrix unit.
- **The tokenizer is the largest hotspot of the whole process.** The
  ungated run shows about 20 s of single-threaded vocabulary hashing
  (`std::_Hash_bytes`). That is longer than prefill and decode together
  (7.4 s), and `buddy-cli`'s own timers do not report it.

![Kernel-level flame graph of the inference window](Images/ProfilingK3FlameKernels.svg)

**Symbols and call graphs** [V].

- *Why kernel names resolve:* the `.rax` loader extracts the model `.so` to
  `~/.buddy/rax_payload/<hash>/` as a regular file and keeps its symbol table.
- *What breaks portability:* the libraries have no GNU build-id and no debug
  info. Once that directory is gone, a `perf.data` shows only raw offsets.
- *Call chains:*
  - Frame-pointer chains are correct only for one level (`ra`).
  - `--call-graph dwarf` fails on every sample with this perf build ("Fail to
    find SP/IP register for arch riscv64").
  - To attribute spin and helper samples to kernels, we used the `ra` frame
    and the time of the sample.

**perf against the built-in profile** [V].

- **Shares.** Per kernel, perf's share of cycles and the
  `BUDDY_THREAD_POOL_PROFILE` share of region time agree to within 2.1
  percentage points (mean 0.8).
- **What each source sees.**
  - Only perf sees PMU data, instruction-level hot spots and code outside the
    thread pool.
  - Only the thread-pool profile measures barrier waits exactly.
- **Sampling inflates the barrier waits.** Barrier spin under perf was 3.2 %
  at 99 Hz and 6.3 % at 1999 Hz with call graphs, against 2.3 % in the
  thread-pool profile.

Overhead on decode throughput:

| Configuration | Decode tok/s |
|---|---|
| `perf stat` | −0.8 % |
| `perf record -F 499 -g` | −3.7 % |
| `BUDDY_THREAD_POOL_PROFILE=1` | −0.8 % |

**Timeline tracing on riscv64** [V].

- *Perfetto SDK:* the v59.1 amalgamation built natively on the K3 (about 4
  minutes). A toy runtime shaped like Buddy's (a pinned pool, kernels,
  barriers) recorded a trace. Each kernel slice carries cycle and instruction
  deltas from per-thread `perf_event_open` self-monitoring, which works
  without root.
- *Reading the trace:* Perfetto's trace processor reads it with SQL.
- *perf samples:* it also imports default-format `perf script` text directly,
  29,197 of 29,472 samples.

![Perfetto trace from the riscv64 demo runtime](Images/ProfilingK3PerfettoDemo.png)

**Hardware trace.** The K3's `rvtrace` PMU is SpacemiT's N-Trace encoder
behind CoreSight sinks [D 41, 43, 44].

- [V] It records and partly decodes branch traces as a normal user.
- [V] Only short windows fit: the per-user mlock limit allows a 256 KB buffer,
  and the encoder reports FIFO overruns.
- So it suits microbenchmarks, not a 7 s inference.

### 5.3 Experiment B2: compiler pipelines

Everything ran on the x86 host, and every rebuilt object is byte-identical to
the original build ([compiler/](../examples/BuddyProfiling/compiler/README.md)).

**Buddy model build** (Qwen3-1.7B, w4g32 for K3, 131 s) [V].

- **Stage breakdown** from `.ninja_log`:

  | Stage | Time | Share |
  |---|---|---|
  | Python frontend | 123.9 s | 94.6 % |
  | MLIR → object files | 3.8 s | 2.9 % |
  | RAX packing | 3.2 s | 2.4 % |

- **The frontend.** cProfile and py-spy put most of its time in the
  single-threaded numpy loop of `k3_w4` int4 quantization (93 s in the build).
  Dynamo capture adds about 18 s.
- **The MLIR stage.** `-mlir-timing` shows that `OneShotBufferizePass` (1.08 s)
  and `EmptyTensorEliminationPass` (1.01 s) make up 96 % of the slowest
  `buddy-opt` call. An ablation confines the cost to
  `bufferize-function-boundaries`: 1.04 s with it, 5.5 ms without.
- **llc.** `-time-passes` and `--time-trace` split it into RISC-V instruction
  selection (1.25 s), greedy register allocation (1.16 s) and the machine
  scheduler (1.12 s).

**Triton-RISCV** (matmul and softmax, for riscv64) [V].

- **A cold compile of a matmul takes 585 ms.**
  - 396 ms of it is `triton_key()`, which SHA-256-hashes the 484 MB
    `libtriton.so`. This cost is paid once per process, cache hits included.
  - The seven external tool processes take 170 ms in total. About a third of
    that is process start-up, and no pass takes more than 6.5 ms.
- **Triton's debug variables reach only the TTIR stage.**
  `MLIR_ENABLE_TIMING` and `MLIR_ENABLE_DUMP` have no effect on the external
  tools; `LLVM_ENABLE_TIMING` has no effect at all [V; D 56, 58].

**Which facilities worked** (LLVM 24, release build).

- Worked:
  - `-mlir-timing`, with tree, list and JSON output (the JSON gives totals, no
    timestamps);
  - `--profile-actions-to`, a Chrome trace down to individual rewrite
    patterns;
  - llc and opt `-time-passes` and `--time-trace`.
- Empty: `-mlir-pass-statistics`, because statistics need an assertions
  build.
- Perfetto SQL over the llc time trace ranks the passes the same way
  `-time-passes` does.

**Limitation.** The Buddy frontend emits MLIR without source locations. A
pass or kernel therefore cannot be traced back to the PyTorch operator or
layer that produced it.

## 6. RISC-V specifics and existing Buddy / Triton-RISCV support

**Counters and permissions** [D 23, 39, 40].

- *Sampling:* Linux reaches RISC-V counters through the SBI PMU extension.
  Overflow sampling needs Sscofpmf.
- *Where the event names would come from:* perf matches the CPU id against
  vendor event-name files. SpacemiT has one for the K1's X60 cores only in its
  vendor kernel, and none for the K3.
- *The K3 firmware:* it reports SBI 2.0, without snapshot or counter
  delegation [D 60, 61], so every counter configuration is a firmware call. Per-region
  reads should go through perf's mmap'd self-monitoring page, not through
  repeated syscalls.
- *Direct counter reads:* since Linux 6.6, `kernel.perf_user_access=1` is the
  default. A direct `rdcycle`/`rdinstret` in user space traps unless perf has
  set up the counter; `rdtime` is always allowed.

**RVV and matrix-extension kernels.**

- *Instruction level works on the K3* [V, B1]. `perf annotate` with the
  board's objdump decodes both RVV and SpacemiT IME instructions
  (`smt.vmadot.hp`), so the samples of one kernel split into vector and
  matrix code. Samples skid onto the instruction after a stalled one, so the
  shares that sit after vector loads mean "waiting on that load".
- *Unit utilization does not* [V, B1]. There is no event list for the K3,
  and none of the accepted raw codes (0x01–0x3f) can be identified as a
  vector or IME event. Vector or matrix utilization therefore has to come
  from static FLOP and byte counts per kernel (Section 7, Approach 1,
  step 3).
- *Other matrix extensions* (assessment, not tested). Buddy also has AME,
  XTAME, XSAIAME and BOSCAME dialects, and we had no hardware for them. The
  same method applies: kernel symbols, `perf annotate` and static counts.
  `perf annotate` needs a disassembler that knows the extension's opcodes;
  otherwise they show as raw words. Hardware counters depend on what each
  vendor's PMU exposes.

**What Buddy has today** [D 49–55].

| Facility | Granularity | Output | Gap |
|---|---|---|---|
| `buddy_trace` dialect, `trace.toml` insertion, `-extend-trace-to-linalg`/`-buckyball`, `-convert-trace-to-llvm` | Graph node → linalg/accelerator op, up to 4 levels | Calls `_mlir_ciface_buddyTrace*` | Linux runtime out of tree; uses `rdcycle`; Chrome converter on a side branch only, incompatible with the current output; not used by codegen, `.rax` or `buddy-cli` |
| `BUDDY_THREAD_POOL_PROFILE=1` | Parallel region, barrier waits, gaps | Aggregate table on stderr | No timeline; offsets need `nm`; only for `"thread_pool": true` models |
| `buddy-cli` `[Prefill]`/`[Decode]` | Phase | One stderr line | Excludes tokenization and loading |
| Upstream MLIR flags in `buddy-opt` | Pass | Text/JSON/Chrome JSON | Not exposed in `buddy-codegen`; no source locations |

**Open pull requests** (not merged as of 2026-11-30) [D 62–66].

| Pull request | What it adds | How it relates to this survey |
|---|---|---|
| #388 (2024) | A `trace` dialect (`time_start`, `time_end`) lowered to `rtclock` calls, with a conv2d example that prints the elapsed time | Main has since added the `buddy_trace` dialect in the same `Dialect/Trace` directory, so the two overlap |
| #648, #657 | Per-op timing of a transformer block (#648) and of the first DeepSeek-R1 decoder layer (#657), for prefill and decode | `rtclock` and `record_timing` calls are written into a copy of the generated MLIR, once per model |
| #665 (draft) | An `enable_profile` option in `DynamoCompiler` that adds the same `rtclock` probes around every graph node and prints a per-operator table | Automates the pattern of #648 and #657 in the frontend; aggregate table only, no timeline |
| #781 | An `rvprof` dialect (`region_begin`, `region_end`), an instrumentation pass and a C runtime for RISC-V | The runtime reads `rdcycle`, which traps on Linux 6.6+ (see above) |

All of them time regions of the generated code, as `buddy_trace` does. None
shares a runtime or an output format with `buddy_trace`.

**What Triton-RISCV has today** [D 56–58].

- It honours Triton's TTIR-stage environment variables. All later stages run
  as subprocesses that receive no timing flags.
- Its launcher calls Triton's `launch_enter_hook` and `launch_exit_hook`, but
  upstream Proton has no CPU backend to consume them.
- Its benchmarks measure wall time only.

## 7. Recommendation: profiling support for Buddy Compiler and RuyiAI

The experiments show that the pieces exist and work on the K3:

- perf counting and sampling without root;
- kernel symbols that perf can resolve;
- the `buddy_trace` dialect;
- the thread-pool profiler;
- a Perfetto-readable trace written on riscv64.

What is missing is a **timeline with per-layer and per-token attribution** and
a way to **join** the layers of the stack. Both approaches below reuse
existing components. Neither needs a new viewer.

### Approach 1 (recommended first): a unified Buddy runtime trace

Implementing this is outside the scope of this task.

1. **An in-tree trace runtime** (for example `runtime/trace/`) that implements
   the existing `_mlir_ciface_buddyTrace*` hooks and a small C API used by the
   rest of the runtime.
   - *Timestamps:* `clock_gettime(CLOCK_MONOTONIC)` in nanoseconds instead of
     `rdcycle`. This avoids the `perf_user_access` trap, and the monotonic
     clock is what `perf record -k CLOCK_MONOTONIC` uses.
   - *Buffering:* per-thread buffers, written out at exit as **Chrome-trace
     JSON**.
   - *Why this format:* the Perfetto UI, `trace_processor` and
     `chrome://tracing` all read it, and the runtime needs no new dependency.
     The Perfetto SDK is an optional later backend; it builds on riscv64 but
     costs minutes of compile time.
   - *Switch:* `BUDDY_TRACE=<file>`. When it is unset, the cost is one branch
     per event site, as in the thread-pool profiler today.
2. **Event sources.**
   - *The generation loop:* loading, tokenization, each prefill chunk, each
     decode step, sampling, each with request and step ids. This makes the
     20 s tokenizer visible.
   - *The thread pool:* one slice per parallel region, named by `dladdr` (the
     profiler already does this), with barrier waits as child slices. The
     existing aggregate table becomes a query over the same data.
   - *Compiler-inserted regions:* expose `trace.toml`-driven `buddy_trace`
     insertion as a spec option in `buddy-codegen`, for example one region
     per decoder layer. This gives the per-layer view that neither perf nor
     the thread-pool profile can give.
   - *The open pull requests:* the per-node probes of #665 could emit
     `buddy_trace` ops instead of direct `rtclock` calls. Its per-operator
     table and the timeline would then come from the same events, and
     `rvprof` regions (#781) could lower to the same runtime. One dialect
     and one runtime should be agreed with the authors of these pull
     requests before any of them is extended.
   - *Optional counters:* cycle and instruction deltas per slice from
     per-thread `perf_event_open` self-monitoring, read through the mmap page.
     The Perfetto demo verified this on the A100 cores without root.
3. **Derived metrics.** The codegen already names each kernel after its op and
   shape, so FLOPs and bytes can be computed statically and attached to each
   slice. Each slice then reports throughput and percent of roofline, as
   Proton's `launch_metadata` does on GPUs. This matters on the K3 because no
   PMU event exposes IME utilization.
4. **Joining with perf.** Keep symbols and add `-Wl,--build-id` to the model
   and runner `.so`. Then `perf archive` and `perf buildid-cache` can make a
   `perf.data` portable. Record `perf` with `-k CLOCK_MONOTONIC`, convert it
   with `perf script`, and load it into the same trace processor. Samples and
   slices then line up by time and by kernel symbol. Importing `perf script`
   output is verified [V, B1]; the build-id and clock steps are not.
   - *Later:* emit source locations from the frontend (graph node and layer),
     carry them into line tables (`-gline-tables-only`), and build the model
     `.so` with frame pointers. This would make `perf annotate`, source-line
     sorting and call graphs exact. None of it is verified here.
5. **Compile-time profiling.** A `buddy-codegen --profile-compile` switch.
   - *What it passes on:* `-mlir-timing --mlir-output-format=json` or
     `--profile-actions-to` to `buddy-opt`; `--time-trace` to `llc`.
   - *What it adds:* a conversion of `.ninja_log` into a Chrome trace, and
     Python stage timers.
   - *Why:* these are the tools that found the 94.6 % frontend hotspot and the
     bufferization cost. A prototype of the `.ninja_log` converter is in
     `examples/BuddyProfiling/compiler`.

Steps 1, 2 and 4 are small and self-contained. They are also the base for
performance work on the K3, such as load balancing across the pool and
studying decode bandwidth per kernel.

### Approach 2: a Triton-RISCV and framework-level integration

1. **A CPU Proton backend for Triton-RISCV.**
   - *How it plugs in:* register it through Proton's third-party backend
     interface [D 8]. It consumes the launch hooks the Triton-RISCV launcher
     already calls [D 57].
   - *What it records:* per-launch wall time, plus cycles and instructions
     from `perf_event_open`.
   - *Output:* Hatchet or Chrome trace, so `proton-viewer` and Perfetto work
     unchanged. `launch_metadata` FLOPs and bytes give utilization, as on the
     GPU.
   - spine-triton implements this pattern for SpacemiT CPUs [D 47].
2. **Compile time.**
   - Pass timing flags through to the external tools.
   - Reduce the per-process `triton_key()` cost, for example by keying on file
     size and mtime or by caching the hash. This should be discussed with the
     owners of the cache key.
3. **PyTorch integration (longer term).** A PrivateUse1 Kineto profiler plug-in
   [D 4, 5] would put Buddy and Triton-RISCV kernel activities under ATen
   operators in `torch.profiler`. It needs a C++ plug-in against PyTorch 2.12 or
   later, and there are no riscv64 PyTorch wheels on PyPI.

### What not to build on

- **NVIDIA and AMD tools.** They do not apply to RISC-V. They remain useful
  for the GPU paths.
- **Tracy as the primary RISC-V tool.** It has no RISC-V hardware timer and no
  RISC-V disassembly, and it needs its own capture and GUI. The same
  instrumentation points could target it later through an IREE-style
  provider header.
- **`rvtrace` for whole-model profiling.** The buffer limits for
  unprivileged users and the FIFO overruns allow only millisecond windows.
- **Raw PMU events for cache or IME metrics, until SpacemiT documents them.**
  Their meanings differ between X100 and A100.

## 8. Limitations of this survey

- The GPU was time-sliced with other users, and GPU counters were admin-only.
  Nsight Compute, GPU metrics and PC sampling are therefore assessed, not
  measured.
- The K3 runs used user-space-only perf (`perf_event_paranoid=2`). We saw no
  kernel time and no system-wide events, and the board was shared by about 9
  users.
- All compile-time numbers come from a shared x86 host. Nothing was compiled
  on the board, except the Perfetto SDK.
- Tracy, the Perfetto UI (we used only the trace processor), XProf, the ROCm
  tools, IREE, uftrace, XRay and eBPF were surveyed from documentation only.
- The K3 model package includes a local patch that adds dense Qwen3 to the
  w4g32 path of v0.1.7.

## References

Numbers are local to this report. The notes hold the full list of 287.

1. PyTorch, torch.profiler. <https://docs.pytorch.org/docs/2.15/profiler.html>
2. PyTorch, torch/csrc/autograd/profiler_kineto.cpp. <https://github.com/pytorch/pytorch/blob/3f710651b00cecb920508fbf230bab450d2355db/torch/csrc/autograd/profiler_kineto.cpp>
3. Kineto, libkineto/src/output_json.cpp. <https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/output_json.cpp>
4. PyTorch, Accelerator integration: Profiler. <https://docs.pytorch.org/docs/main/accelerator/profiler.html>
5. PyTorch, torch/csrc/profiler/standalone/privateuse1_profiler.h. <https://github.com/pytorch/pytorch/blob/main/torch/csrc/profiler/standalone/privateuse1_profiler.h>
6. PyTorch, torch/csrc/profiler/perf.cpp. <https://github.com/pytorch/pytorch/blob/3f710651b00cecb920508fbf230bab450d2355db/torch/csrc/profiler/perf.cpp>
7. Triton Proton, docs/backends-and-modes.md. <https://github.com/triton-lang/triton/blob/24667335dc5a6e0a0f94c68834d8e6cf5b0455dd/third_party/proton/docs/backends-and-modes.md>
8. Triton Proton, docs/advanced.md (third-party backends). <https://github.com/triton-lang/triton/blob/24667335dc5a6e0a0f94c68834d8e6cf5b0455dd/third_party/proton/docs/advanced.md>
9. Triton Proton, proton/hooks/hook.py. <https://github.com/triton-lang/triton/blob/24667335dc5a6e0a0f94c68834d8e6cf5b0455dd/third_party/proton/proton/hooks/hook.py>
10. NVIDIA Nsight Systems User Guide. <https://docs.nvidia.com/nsight-systems/UserGuide/index.html>
11. NVIDIA Nsight Compute Profiling Guide, replay. <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#replay>
12. NVIDIA Nsight Compute Profiling Guide, overhead. <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#overhead>
13. NVIDIA CUPTI documentation. <https://docs.nvidia.com/cupti/main/main.html>
14. Tracy manual. <https://github.com/wolfpld/tracy/blob/master/manual/tracy.tex>
15. Tracy, public/client/TracyProfiler.hpp (timer selection). <https://github.com/wolfpld/tracy/blob/master/public/client/TracyProfiler.hpp>
16. Perfetto, concepts/service-model. <https://github.com/google/perfetto/blob/main/docs/concepts/service-model.md>
17. Perfetto, instrumentation/tracing-sdk. <https://github.com/google/perfetto/blob/main/docs/instrumentation/tracing-sdk.md>
18. Perfetto, getting-started/other-formats. <https://github.com/google/perfetto/blob/main/docs/getting-started/other-formats.md>
19. perf_event_open(2). <https://man7.org/linux/man-pages/man2/perf_event_open.2.html>
20. perf wiki. <https://perfwiki.github.io/main/>
21. FlameGraph. <https://github.com/brendangregg/FlameGraph>
22. Linux perf, jitdump specification. <https://github.com/torvalds/linux/blob/master/tools/perf/Documentation/jitdump-specification.txt>
23. Linux, Documentation/admin-guide/sysctl/kernel.rst (perf_event_paranoid, perf_user_access). <https://github.com/torvalds/linux/blob/master/Documentation/admin-guide/sysctl/kernel.rst>
24. MLIR, Pass Infrastructure. <https://mlir.llvm.org/docs/PassManagement/>
25. MLIR, Action: Tracing and Debugging MLIR-based Compilers. <https://mlir.llvm.org/docs/ActionTracing/>
26. llvm-project, mlir/lib/Support/Timing.cpp. <https://github.com/llvm/llvm-project/blob/dba9696403023e4712a4339d2975a144250c28ab/mlir/lib/Support/Timing.cpp>
27. llvm-project, llvm/include/llvm/Support/TimeProfiler.h. <https://github.com/llvm/llvm-project/blob/dba9696403023e4712a4339d2975a144250c28ab/llvm/include/llvm/Support/TimeProfiler.h>
28. LLVM, XRay Instrumentation. <https://llvm.org/docs/XRay.html>
29. llvm-project, "[XRay][RISCV] RISCV support for XRay". <https://github.com/llvm/llvm-project/commit/ea76b2d8d83d6885bf5707832cbc4b7655e21b08>
30. ROCm, rocprofiler-sdk tool library. <https://github.com/ROCm/rocm-systems/blob/develop/projects/rocprofiler-sdk/source/docs/api-reference/tool_library.rst>
31. ROCm, rocprofiler-systems. <https://github.com/ROCm/rocm-systems/blob/develop/projects/rocprofiler-systems/README.md>
32. OpenXLA XProf. <https://github.com/openxla/xprof>
33. OpenXLA, xla/pjrt/c/pjrt_c_api_profiler_extension.h. <https://github.com/openxla/xla/blob/main/xla/pjrt/c/pjrt_c_api_profiler_extension.h>
34. IREE, Profiling with Tracy. <https://github.com/iree-org/iree/blob/main/docs/website/docs/developers/performance/profiling-with-tracy.md>
35. IREE, runtime/src/iree/base/tracing.h. <https://github.com/iree-org/iree/blob/main/runtime/src/iree/base/tracing.h>
36. Holistic Trace Analysis. <https://github.com/facebookresearch/HolisticTraceAnalysis/blob/main/README.md>
37. uftrace releases. <https://github.com/namhyung/uftrace/releases>
38. bpftrace. <https://github.com/bpftrace/bpftrace/blob/master/README.md>
39. Linux commit cc4c07c89aad, RISC-V user counter access restricted by default (v6.6). <https://github.com/torvalds/linux/commit/cc4c07c89aad>
40. SpacemiT Bianbu, perf guide. <https://github.com/spacemit-com/docs-bianbu/blob/main/en/development/perf.md>
41. SpacemiT, Trace User Guide. <https://github.com/spacemit-com/docs-tool/blob/main/en/user_guide/trace_user_guide.md>
42. SpacemiT linux-6.6, tools/perf/pmu-events/arch/riscv. <https://github.com/spacemit-com/linux-6.6/tree/k1-bl-v2.2.y/tools/perf/pmu-events/arch/riscv>
43. LKML, "[RFC PATCH 00/12] Add Linux RISC-V trace support via CoreSight". <https://lkml.iu.edu/2604.1/09495.html>
44. SpacemiT linux-6.18 (K3), drivers/hwtracing/coresight. <https://github.com/spacemit-com/linux-6.18/tree/k3-br-v1.0.y/drivers/hwtracing/coresight>
45. Perfetto commit 62a3147bef, riscv64 standalone build. <https://github.com/google/perfetto/commit/62a3147bef>
46. SpacemiT, ONNX Runtime SpacemiT EP. <https://github.com/spacemit-com/docs-ai/blob/main/en/compute_stack/ai_compute_stack/onnxruntime.md>
47. SpacemiT spine-triton, Proton usage guide. <https://github.com/spacemit-com/spine-triton/blob/main/.github/instructions/proton_usage_guide.md>
48. SpacemiT llama.cpp, ggml/src/ggml-profile.c. <https://github.com/spacemit-com/llama.cpp/blob/mtmd-backend/ggml/src/ggml-profile.c>
49. buddy-mlir, frontend/Python/graph/transform/trace/README.md. <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/frontend/Python/graph/transform/trace/README.md>
50. buddy-mlir, midend/include/Dialect/Trace/Trace.td. <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/midend/include/Dialect/Trace/Trace.td>
51. buddy-mlir, midend/lib/Conversion/TraceInsert/InsertTensorTrace.cpp. <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/midend/lib/Conversion/TraceInsert/InsertTensorTrace.cpp>
52. buddy-examples, runtime/trace/trace.cpp. <https://github.com/buddy-compiler/buddy-examples/blob/d768b18b4580589cc08bc29d403ae2e172e3d317/runtime/trace/trace.cpp>
53. buddy-examples, framework/trace/perfetto.py (branch alexnet-workload). <https://github.com/buddy-compiler/buddy-examples/blob/7c26608a5b4a560ebeec9af9faf36730e1ddc37a/framework/trace/perfetto.py>
54. buddy-mlir, docs/ModelThreadPool.md. <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/docs/ModelThreadPool.md>
55. buddy-mlir, runtime/threadpool/BuddyThreadPool.c. <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/runtime/threadpool/BuddyThreadPool.c>
56. triton-riscv, backend/compiler.py. <https://github.com/RuyiAI-Stack/triton-riscv/blob/8178020dc94141ea8aef9ea5a49727d04f8c95c4/backend/compiler.py>
57. triton-riscv, backend/driver.py. <https://github.com/RuyiAI-Stack/triton-riscv/blob/8178020dc94141ea8aef9ea5a49727d04f8c95c4/backend/driver.py>
58. Triton, python/src/ir.cc (MLIR_ENABLE_TIMING, MLIR_ENABLE_DUMP). <https://github.com/triton-lang/triton/blob/24667335dc5a6e0a0f94c68834d8e6cf5b0455dd/python/src/ir.cc>
59. Triton, python/tutorials/03-matrix-multiplication.py. <https://github.com/triton-lang/triton/blob/main/python/tutorials/03-matrix-multiplication.py>
60. SpacemiT OpenSBI, branch k3-br-v1.0.y. <https://github.com/spacemit-com/opensbi/tree/k3-br-v1.0.y>
61. Linux, arch/riscv/boot/dts/spacemit/k3.dtsi. <https://github.com/torvalds/linux/blob/master/arch/riscv/boot/dts/spacemit/k3.dtsi>
62. buddy-mlir pull request #388, "[Dialect] Trace dialect for automatically profiling models" (open). <https://github.com/buddy-compiler/buddy-mlir/pull/388>
63. buddy-mlir pull request #648, "Add separate prefill and decode stage profiling for transformer block" (open). <https://github.com/buddy-compiler/buddy-mlir/pull/648>
64. buddy-mlir pull request #657, "[Examples] add profiling method for decode phrase" (open). <https://github.com/buddy-compiler/buddy-mlir/pull/657>
65. buddy-mlir pull request #665, "[frontend]: automatically inject profiling instructions in DynamoComiler" (open, draft). <https://github.com/buddy-compiler/buddy-mlir/pull/665>
66. buddy-mlir pull request #781, "[Midend/RVProf] feat: add a profiling dialect for riscv DSAs" (open). <https://github.com/buddy-compiler/buddy-mlir/pull/781>

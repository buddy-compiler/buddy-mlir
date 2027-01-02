# Profiling Survey: Detailed Notes

Detailed, documentation-based notes behind [ProfilingSurvey.md](ProfilingSurvey.md) (issue #1036).
Nothing in these notes is an experimental result; the experiments are in
[examples/BuddyProfiling](../examples/BuddyProfiling/README.md). Bracketed numbers refer to
Part 5 of this file.

- Part 1: profiling tools, technical notes
- Part 2: RISC-V profiling, state of the art
- Part 3: existing profiling support in Buddy Compiler and Triton-RISCV
- Part 4: comparison matrix (24 tools and facilities)
- Part 5: references

## Part 1: Profiling tools: technical notes

Scope: documented capabilities only, taken from official docs and source code
(accessed 2026-11-25). The sections do not report experiments. Bracketed numbers
refer to Part 5 (references); "not documented" means the cited documentation does not
state the point. Core tools (§1–§8) follow the six dimensions of issue #1036.
Additional tools (§9–§17) are shorter.

---

### 1. PyTorch Profiler / Kineto

**Architecture.**
- **Front end.** `torch.profiler.profile` is a Python context manager. It takes
  a `schedule` (wait/warmup/active cycles) and an `on_trace_ready` callback
  [1].
- **Operator collection.** In C++, `profiler_kineto.cpp` registers global or
  thread-local `at::RecordFunction` callbacks
  (`addGlobalCallback`/`addThreadLocalCallback`) that capture every dispatched
  operator [2].
- **Device collection.** Device activity comes from **libkineto**. It sits
  between the application and vendor tracing libraries: CUPTI on NVIDIA,
  Roctracer/rocprofiler-sdk on AMD, plus XPU and HPU. Its `prepare` and
  `collect` steps map to the profiler's warmup and start. On-demand capture
  driven by Dynolog inverts the control flow: Kineto becomes the entry point and
  calls back into the PyTorch profiler [3].
- **Repository status.** Kineto development was frozen on 2026-09-24 and moved
  into `pytorch/pytorch`, and the standalone repository is archived
  [4, 5]. PyTorch `main` builds it from
  `torch/csrc/profiler/kineto/libkineto` with `KINETO_BACKEND` set to
  `cuda|rocm|xpu|cpu`; the last is the "CPU-only version of Kineto" [6].

**Granularity.** Python call stack (`with_stack`), operator (with input shapes),
runtime API, device kernel/memcpy, memory allocation (`profile_memory`), and
estimated FLOPs for matmul/conv2d (`with_flops`) [1]. Counters
come from two places:
- CUDA PM sampling through `ProfilerActivityConfig` [1].
- On Linux, per-operator CPU PMU counts through `perf_event_open`, configured
  by `ExperimentalConfig.performance_events`. The built-in names are `cycles`,
  `instructions`, `pagefaults`, `backend-stall-cycles` and
  `frontend-stall-cycles` [7, 8].

**Collection mechanism.**
- **Instrumentation:** RecordFunction callbacks and a Python tracer.
- **Device side:** asynchronous activity buffers from vendor libraries (CUPTI
  Activity API on NVIDIA; see §4).
- **Optional ITT ranges** (`torch.profiler.itt`) for Intel VTune
  [1].

**Data representation.**
- **Trace export.** `export_chrome_trace()` writes Chrome JSON. When Kineto is
  enabled, only the last schedule cycle is exported [1].
- **Events and correlation.** `ChromeTraceLogger` emits complete (`X`),
  instant, counter and metadata events. An `"External id"` argument links CPU
  operators to runtime calls and kernels, and flow events named `ac2g`
  (async CPU→GPU) and `fwdbwd` connect them [9].
- **Other outputs.** `key_averages()` gives tables; `tensorboard_trace_handler`
  writes TensorBoard files; Execution Traces provide a graph form for replay
  [1].

**Extensibility.**
- **User annotations:** `torch.profiler.record_function` ranges.
- **Custom output formats:** `libkineto::registerLoggerFactory`
  [3].
- **Out-of-tree devices:** `ProfilerActivity.PrivateUse1` plus a Kineto
  activity-profiler plugin (§16) [1, 10].

**Overhead & limitations.**
- No overall overhead figure is documented. The docs warn that shape and stack
  recording add overhead, and that `record_shapes` keeps tensor references alive
  [1].
- Device-side cost is that of the vendor library; for CUPTI see §4.
- License: BSD-style [4].

**Relevance to RISC-V / CPU-only stacks:** A CPU-only Kineto build still gives
operator timelines and, through `perf_event_open`, per-operator cycle and
instruction counts on any Linux PMU. Buddy- or Triton-generated kernels appear
only inside their calling operator unless a PrivateUse1 activity plugin reports
them.

---

### 2. Triton Proton

**Architecture.**
- **Components.** Proton is a profiler shipped inside Triton (`triton.profiler`,
  C++ library `libproton.so`). It records Python context, user scopes, Triton
  launch metadata and GPU kernel metrics, "while keeping runtime overhead and
  profile size small" [11].
- **Core structures.** Sessions bind a *context source* (`shadow` scopes or
  `python` call paths), a *data* sink (`tree` or `trace`), a *backend* and an
  optional *hook* [12].
- **Built-in backends.** `cupti` (NVIDIA), `rocprofiler` (AMD rocprofiler-sdk),
  `roctracer` (deprecated) and `instrumentation`, which works on both GPU vendors
  [13].
- **Instrumentation backend.** It is implemented through the Proton/ProtonGPU
  MLIR dialects [14].

**Granularity.** Python region, Triton kernel launch (with user-supplied FLOP
and byte metadata through `launch_metadata`), and GPU instruction. Instruction
data comes from `mode="pcsampling"`: CUPTI on NVIDIA, rocprofiler-sdk
stochastic or host-trap sampling on AMD. The instrumentation backend adds
intra-kernel scope cycles per CTA, warp or warp group [13, 12].

**Collection mechanism.**
- **Runtime callbacks** through vendor tracing APIs.
- **Launch hooks**: Proton's hook manager registers on Triton's
  `knobs.runtime.launch_enter_hook`/`launch_exit_hook` [15].
- **Compiler instrumentation.**
  - Kernels mark regions with `pl.enter_scope`/`pl.exit_scope`/`pl.scope` and
    asynchronous events with `pl.allocate_event` / `pl.start_event`.
    Alternatively, `proton.record` ops can be inserted into TTIR/TTGIR.
  - These lower to clock reads stored in a per-CTA buffer (shared or global
    memory; circular or flush strategy).
  - Instrumenting the Triton DSL is off by default ("only Gluon semantic is
    enabled by default"). The stated reason is that pipelining and reordering
    can move the instrumentation [16].

**Data representation.**
- **Tree mode** writes Hatchet JSON (`.hatchet`; a MsgPack variant also
  exists), viewed with `proton-viewer`. The viewer provides derived metrics
  such as `time/ms`, `tflop/s`, `gbyte/s` and `util` [17, 18].
- **Trace mode** writes Chrome trace (`.chrome_trace`) for Perfetto
  [11].
- **Intra-kernel traces** report scope durations in cycles and threadblock
  start times in ns (global timer). The Chrome output "assumes 1GHz GPU
  frequency" [16].
- **CUDA graphs**: kernels in replayed graphs are attributed to their capture
  site through a `<captured_at>` frame [19].

**Extensibility.**
- **User annotations:** scopes with arbitrary metrics, and custom `LaunchHook`
  instances [12].
- **Out-of-tree Triton backends** can add a `proton/` directory to their plugin.
  The CMake helpers `add_proton_backend`, `add_proton_device_type` and
  `add_proton_backend_external_lib` register it, and the plugin implements
  `registerProtonBackend()`. That function returns optional
  `ProfilerRegistration`, `DeviceRegistration` and `RuntimeRegistration`
  entries. Implementations are told to follow the existing `CuptiProfiler`
  pattern [19].

**Overhead & limitations.**
- **Numbers:** no overall number is documented.
- **PC sampling** "can add significant end-to-end overhead" because samples are
  processed on the CPU [13].
- **Intra-kernel mode** offers the `clock32`, `time_shift` and `sched_stores`
  options to reduce perturbation. Its circular buffer drops early events when
  full [16].
- **Platform and license:** needs an NVIDIA or AMD GPU; MIT license.

**Relevance to RISC-V / CPU-only stacks:** Upstream Proton has no CPU backend,
but SpacemiT's spine-triton already ships a RISC-V CPU Proton path (in-kernel
`pl.enter_scope`, `perf_event` cycle/instruction counts, launcher-level kernel
capture, Chrome/Hatchet output; Part 2 §5.3), and upstream's third-party
backend registration is the documented way for Triton-RISCV to do the same.

---

### 3. NVIDIA Nsight Systems

**Architecture.**
- **Tool model.** A "statistical sampling profiler with tracing features". The
  `nsys` CLI runs on the target; the GUI connects over SSH or opens copied
  reports [20, 21].
- **Commands.** `profile`, `launch`/`start`/`stop`, `export`, `stats`,
  `analyze`, `recipe` [22].
- **Traced APIs.** `--trace` selects CUDA, NVTX, OS runtime, cuBLAS, cuDNN,
  OpenMP, MPI, NCCL, UCX, Python GIL, Vulkan and others. The default is
  `cuda,opengl,nvtx,osrt`. CUDA tracing goes through CUPTI
  [23, 24].
- **Other collectors.** CPU IP/backtrace sampling, context switches, ftrace,
  GPU metrics sampling, Python backtrace sampling, and `--pytorch` NVTX
  annotation modes [25].

**Granularity.** System → process/thread → API call, kernel, memcpy.
- CUDA graphs are traced per graph or per node.
- OS-runtime calls shorter than `--osrt-threshold` (default 1000 ns) are dropped.
- GPU metrics are sampled at 10 Hz–200 kHz but are device-wide: they do not know
  "which process or context is involved"
  [26].

**Collection mechanism.**
- **Instrumentation and callbacks:** CUPTI, NVTX and interposed OS-runtime
  libraries.
- **CPU sampling and scheduling:** use Linux perf (`perf_event_open`). This
  needs `perf_event_paranoid` ≤ 2 (user-mode only at 2; system-wide needs ≤ 0)
  [27].
- **GPU metrics:** a hardware sampler.

**Data representation.**
- **Report file.** `.nsys-rep` (formerly `.qdrep`) is the only
  forward-compatible format and is "not designed to be accessed by users"
  [28].
- **Exports.** `nsys export` writes SQLite, HDF5, Arrow, Parquet, JSON-lines or
  text. No Chrome-trace export is documented
  [29].
- **SQLite schema.** It uses ns timestamps. A kernel row's `correlationId`
  references the CUPTI runtime-API row
  [30].
- **Time alignment.** On one machine, reports are aligned through the TSC
  (RDTSC/CNTVCT) at ns-level precision
  [31].

**Extensibility.**
- **NVTX** (Apache-2.0 header-only annotation API, with tool injection via
  `NVTX_INJECTION64_PATH`) [32].
- **Plugins.** YAML-manifest plugins use the NsysDK collector API
  [33].
- **Analysis.** Python "recipes" run map-reduce analyses over many reports,
  optionally on Dask [34].

**Overhead & limitations.**
- **Overhead.** No global figure is documented. CUDA trace cost is per API
  call, and unified-memory page-fault capture can add "up to 70%"
  [35].
- **Tool conflicts.** GPU metrics cannot run alongside Nsight Compute or DCGM
  [36].
  CUPTI is single-subscriber by default
  [24].
- **Platforms.** Targets are x86_64, Arm SBSA, Tegra, Windows on Arm and QNX;
  RISC-V is not listed [37].
- **License.** Proprietary [38].

**Relevance to RISC-V / CPU-only stacks:** Not usable. Its design patterns are
reusable: an annotation ABI (NVTX), a documented relational export schema, and
TSC-based cross-domain alignment.

---

### 4. NVIDIA Nsight Compute, and CUPTI as the shared substrate

#### 4.1 Nsight Compute

**Architecture.**
- **Process model.** `ncu`/`ncu-ui` injects measurement libraries into the
  application, intercepts the CUDA driver, and collects metrics per kernel
  launch [39].
- **Sections and sets.** Metrics are grouped into *sections* (Speed Of Light,
  Memory Workload Analysis/Memory Chart, Roofline, Warp State Statistics …),
  which form *sets* (`basic` by default, `--set full`).
- **Rules.** Python-based rules attach automatic guidance
  [40, 41].
- **Source page.** Correlates SASS, PTX and source; source correlation needs
  `-lineinfo` [42].

**Granularity.** A kernel launch by default, or a range or CUDA graph. Metrics
follow the scheme `unit__subunit_pipestage_quantity_qualifiers` with
`.sum/.avg/.min/.max` roll-ups across hardware-unit instances
[43].
Warp-state sampling every 32–2048 cycles gives per-instruction stall reasons
[44].

**Collection mechanism.**
- **Metric sources.** Hardware counters, SASS patching, and launch attributes
  [45].
- **Replay.** Metrics that do not fit one pass are collected by replay:
  - kernel replay (default) saves and restores device memory;
  - application replay re-runs the application;
  - range replay and app-range replay replay delimited ranges
  [46].
- **Serialization and measurement conditions.** Launches are serialized,
  caches are flushed before each pass
  [47, 48],
  and clocks are locked. The default has been `--clock-control boost` since
  2026.1 [49].

**Data representation.**
- **Report file.** `.ncu-rep` (or zstd-compressed `.ncu-repz`) holds binary and
  protobuf data and may change "without prior notice"
  [50].
- **Python access.** The `ncu_report` module reads reports
  [51].
- **No timeline.** A CPU-timeline or correlation model is not documented.

**Extensibility.** Sections are protobuf text, and rules are Python files
written against the NvRules API
[52].
Profiling can be filtered by NVTX range or call stack
[53].

**Overhead & limitations.**
- **Overhead.** Hardware-counter overhead is "very low", and patched metrics
  cost the most. Serialization and replay change workload timing, and "Nsight
  Systems does not serialize launches"
  [54].
- **Permissions.** Counters are admin-only by default (ERR_NVGPUCTRPERM). The
  restriction is lifted with `NVreg_RestrictProfilingToAdminUsers=0` or
  `CAP_SYS_ADMIN`/`CAP_PERFMON`
  [55].
- **Platforms.** Turing and later GPUs; Linux x86_64/SBSA/L4T, QNX and Windows.
  RISC-V is not listed [56].
- **License.** Proprietary, restricted to systems with NVIDIA GPUs
  [57].

#### 4.2 CUPTI

- **API families.** Activity, Callback, Host/Range Profiling, PC Sampling, SASS
  Metrics, PM Sampling and Checkpoint APIs (C and Python). CUPTI ships in
  `extras/CUPTI` with samples [58].
- **Activity API.** Tools register buffer request/complete callbacks
  (`cuptiActivityRegisterCallbacks`). Records arrive asynchronously and "not
  guaranteed to be ordered"
  [59].
  - **Correlation.** Each runtime/driver API record carries a `correlationId`
    that matches the GPU records it caused
    [60].
  - **External correlation.** Ids can be pushed and popped to tie in
    higher-level tools [61].
  - **Timestamps.** In ns. GPU times are converted to the CPU clock by linear
    interpolation, and a user callback can replace the CPU clock
    [62].
- **Callback API.** Covers the runtime, driver, resource, synchronize, NVTX and
  state domains [63].
- **API churn.** CUDA 13.0 removed the legacy Event/Metric APIs
  [64].
- **Subscribers.** Before CUDA 13.3/r610 only one subscriber is allowed.
  Multi-subscriber support (Activity API only) needs the V2 APIs
  [65].
- **Overhead.** It "can vary significantly". CUPTI pins 3×3 MB of buffers per
  context [66, 67].
- **Users.** Nsight Systems, Kineto, the XLA/TensorFlow profiler and Proton all
  consume CUPTI [3, 13, 68].
- **Source availability.** Closed; headers and samples ship in the toolkit
  [69].

**Relevance to RISC-V / CPU-only stacks:** Not usable. CUPTI's contract
(asynchronous activity buffers, correlation ids, clock normalization) is exactly
what Kineto, XLA and Proton consume. A RISC-V runtime that wants to plug into
them needs to produce an equivalent record stream.

---

### 5. Tracy

**Architecture.**
- **Client.** Linked into the application (`TracyClient.cpp`, compiled with
  `TRACY_ENABLE`). Instrumentation macros live in `public/tracy/Tracy.hpp`.
- **Server.** The profiler GUI, or the headless `tracy-capture`, connects over
  TCP (default port 8086). Clients announce themselves by UDP broadcast
  [70].
- **Modes and tools.** `TRACY_ON_DEMAND` collects only while a server is
  connected. Command-line tools include `tracy-capture`,
  `tracy-capture-daemon`, `tracy-csvexport`, `tracy-merge`, `tracy-update`, and
  importers for Chrome JSON and Fuchsia traces (`tracy-import-chrome`,
  `tracy-import-fuchsia`) [70].
- **Scripting.** A Python/MCP interface for scripted analysis of `.tracy`
  captures is documented [70].

**Granularity.**
- Frames, instrumented zones (function or scope), locks, plots, messages and
  memory allocations.
- GPU zones for OpenGL, Vulkan, Direct3D 11/12, Metal, OpenCL, CUDA and WebGPU.
- Sampled call stacks, and context switches.
- Hardware-counter statistics: IPC, branch-miss and cache-miss rates
  [71, 70].

**Collection mechanism.**
- **Manual instrumentation** (`ZoneScoped`, `FrameMark`, `TracyPlot`, …) is the
  primary mode.
- **OS facilities, Linux.** Automatic call-stack sampling, context switches and
  hardware sampling use the kernel `perf_event` interface.
  - Sampling runs at 10 kHz by default (`TRACY_SAMPLING_HZ`) and is capped by
    `kernel.perf_event_max_sample_rate`. It needs no elevation on Linux, but
    root adds kernel stacks.
  - Hardware-counter readings (IPC, branch-miss and cache-miss rates) are
    "only available on Linux". The docs say "the exact set of supported hardware
    is not known": x86 is fully supported, plus "a selection of ARM designs"
    [70].
- **Timing.** "Single-digit nanosecond" resolution relies on hardware timers on
  x86 (invariant `rdtsc`) and ARM (timer register). With `TRACY_TIMER_FALLBACK`
  a lower-resolution OS timer is used where no hardware timer is available
  [70].

**Data representation.**
- **Capture file.** A compressed binary `.tracy` file. `tracy-update` can
  recompress it with LZ4, LZ4 HC or Zstandard.
- **Time base.** The client calibrates timer resolution; all analysis times are
  in ns [70].
- **Exports.** Zone and frame statistics export to CSV via `tracy-csvexport`.
- **No correlation ids.** Zones are nested per thread, and GPU zones are
  aligned through per-API calibration [70].

**Extensibility.**
- **Bindings.** C, C++, Lua, Python and Fortran APIs, plus third-party bindings
  (Rust, Zig, …).
- **User markup.** Custom zones with text, colour and values; plots; messages;
  memory pools.
- **GPU back-ends.** Each is a header-level context (e.g. a CUDA zone context).
  A new device would need its own such context that supplies device timestamps
  [70] (the last point is design inference).

**Overhead & limitations.**
- **Overhead.** The manual's benchmark gives **2.25 ns per zone**, i.e. per
  begin+end pair [70]. Call-stack capture is "a relatively slow
  operation" [70].
- **Design limits.** Designed for interactive or streaming capture; traces are
  held in the server's memory.
- **License.** 3-clause BSD [72]. Latest release v0.15.0
  (2026-11-05) [71].

**Relevance to RISC-V / CPU-only stacks:** The zone API is portable, but
riscv64 is not a listed platform: it falls back to
`clock_gettime(CLOCK_MONOTONIC_RAW)` instead of a hardware timer, the Linux
sampling backend is arch-generic, and there is no RISC-V disassembly view
(Part 2 §4). IREE already uses Tracy as its compiler and runtime profiler
(§11).

---

### 6. Perfetto

**Architecture.**
- **Service model.** A long-lived tracing *service* (`traced` on Linux/Android)
  owns the trace buffers and multiplexes sessions. Untrusted *producers* each
  share one memory buffer with the service and expose *data sources*. Trusted
  *consumers* send a trace config and read the buffers back [73].
- **Producers and packaging.** `traced_probes` provides ftrace, `/proc`
  polling and similar sources [74]. `traced_perf` implements the
  `linux.perf` sampling data source [75]. `tracebox` bundles
  `traced`, `traced_probes` and the CLI [74].
- **Tracing SDK.** Runs *in-process* (`kInProcessBackend`, no daemon) or in
  *system* mode (`kSystemBackend`, contributing to a system trace)
  [76].
- **Analysis.** Trace Processor is a C++ library and shell that imports traces
  into SQL tables (PerfettoSQL), with a Python API. The UI runs in the browser
  [77].

**Granularity.** Anything a data source emits:
- kernel scheduling and ftrace events;
- counters (CPU frequency, memory);
- user-space slices, counters and flows from `TRACE_EVENT` track events;
- per-CPU PMU counters and call-stack samples from the `linux.perf` data source
  [78, 79].

**Collection mechanism.**
- **Instrumentation:** SDK track events and custom data sources.
- **Kernel tracing:** ftrace.
- **Sampling and PMU:** `perf_event_open`, the "same system call" as
  `perf record`. Timebase and follower events are configured in
  `PerfEventConfig` [79].

**Data representation.**
- **Trace file.** A stream of protobuf `TracePacket`s (`.pftrace`)
  [74, 80].
- **Clock domains.** Domains such as BOOTTIME, MONOTONIC and GPU clocks may
  drift. Trace Processor re-synchronizes them at import time from
  `ClockSnapshot` packets, and new clock domains can be defined at trace time
  [80].
- **Flows.** Flow events link slices across threads and tracks
  [78].
- **Imports.** The UI and Trace Processor also read Chrome JSON (with `ts` in
  µs), `perf script` text, Firefox profiler JSON, pprof, Fuchsia, ftrace text
  and collapsed stacks [81]. The source tree also contains a
  `perf.data` importer [82].

**Extensibility.**
- **Custom data sources** in the SDK, for structured, high-rate data.
- **Track events** with categories, arguments, flows and custom tracks;
  explicit timestamps on a chosen clock are allowed [76, 78].
- **SQL analyses and metrics** in PerfettoSQL [77].

**Overhead & limitations.**
- **Overhead.** The SDK and track-event docs consulted give no quantitative
  figure. They state only that compile-time categories give "minimal runtime and
  binary size overhead" [78].
- **Permissions.** System tracing needs root, or access to
  `/sys/kernel/tracing` and a relaxed `perf_event_paranoid` [74].
- **License.** Apache-2.0 [83].

**Relevance to RISC-V / CPU-only stacks:** It is the most portable
format/analysis layer (traces from the board can be analysed offline), and
SpacemiT's ORT EP, spine-triton Proton and ggml tracing already emit Chrome JSON
for its UI. On-device collection (`tracebox`/`traced_perf`) has riscv64 build
support in the source but no official binaries or CI (Part 2 §4).

---

### 7. Linux perf / FlameGraph

**Architecture.**
- **Kernel side.** The `perf_events` subsystem is reached through
  `perf_event_open(2)`. Each event is a file descriptor; counts are read with
  `read()`, and samples go to an mmap'd ring buffer [84].
- **Kernel PMU drivers** expose hardware counters; on RISC-V this is the SBI PMU
  driver (Part 2).
- **User-space tool.** `perf` (`stat`, `record`, `report`, `annotate`,
  `script`, `top`, `trace`, `inject`, `data convert`) [85].
- **FlameGraph.** Scripts that fold stacks (`stackcollapse-perf.pl` on
  `perf script` output) and render SVG (`flamegraph.pl`) [86].

**Granularity.**
- System, process, thread, function/symbol, and instruction (`perf annotate`).
- Hardware events (cycles, instructions, cache, branch, vendor raw events),
  software events and tracepoints.
- Kernel and user call graphs [84, 87].

**Collection mechanism.**
- **Counting** (`perf stat`).
- **Sampling** (`perf record`, `-F` frequency or `-c` period); sampling on
  hardware-counter overflow needs a PMU overflow interrupt.
- **Tracepoints/kprobes/uprobes.**
- **Hardware trace through AUX buffers.**
- **Call-graph modes** `fp`, `dwarf` (copies 8192 bytes of user stack per
  sample by default) and `lbr` (Intel only) [87].
- **JIT code** is symbolized via `/tmp/perf-<pid>.map` or the jitdump format plus
  `perf inject --jit` [88]. MLIR's ExecutionEngine has an
  `enablePerfNotificationListener` option [89].

**Data representation.**
- **Recording.** `perf.data` is a binary file of attrs plus sample records with
  timestamps (configurable clock, e.g. `-k mono`), pid/tid, IP, call chain and
  period [87].
- **Conversion.** `perf script` produces text; `perf data convert` writes
  `--to-json` or `--to-ctf` (CTF) [90].
- **FlameGraph inputs** are "folded" text stacks, and the output is an
  interactive SVG [86].
- **Perfetto** imports `perf script` text [81].

**Extensibility.**
- **New CPUs** add PMU drivers and vendor event JSON under
  `tools/perf/pmu-events/arch/<arch>/` (RISC-V specifics in Part 2).
- **User-defined probes** via uprobes/USDT.
- **Script hooks:** Python/Perl in `perf script`.

**Overhead & limitations.**
- **Overhead.** It scales with sampling frequency and call-graph mode. No
  general figure is given in the kernel docs.
- **Access control.** `perf_event_paranoid`: the default is 2 (no kernel
  profiling without `CAP_PERFMON`), and level ≥ 1 disallows CPU-wide events
  [91].
- **Multiplexing.** When more events are requested than counters exist, the
  kernel multiplexes them and the counts are scaled estimates [85].
- **No timeline view** besides `perf timechart`/`perf script`.
- **Licenses.** perf is GPL-2.0 (kernel tree); FlameGraph is CDDL-1.0
  [92].

**Relevance to RISC-V / CPU-only stacks:** It is the only mature PMU access
path on RISC-V Linux today, with three limits: hardware-event sampling needs
Sscofpmf (on K1/X60 `cycles`/`instructions` cannot be sampled, on K3/X100 they
can), mainline has no SpacemiT event JSON, and frame-pointer call graphs need
`-fno-omit-frame-pointer` (Part 2 §1–2, §5.1).

---

### 8. MLIR / LLVM profiling facilities

**Architecture.** These are in-compiler instrumentation frameworks:

- **MLIR `PassInstrumentation`.** Hooks are `runBeforePipeline`,
  `runAfterPipeline`, `runBeforePass`, `runAfterPass`, `runAfterPassFailed`,
  `runBeforeAnalysis` and `runAfterAnalysis` [93]. Pass timing, IR
  printing and crash reproducers are built on them [94].
- **MLIR timing.** The `TimingManager`/`TimingScope` API underlies
  `PassManager::enableTiming` [95].
- **Pass statistics.** Declared per pass with `Statistic` [94].
- **Actions.** "Actions" wrap transformations (e.g. pattern applications).
  Observers can log, profile or debug them, and `DebugCounter` can skip or limit
  them [96].
- **LLVM.** `-time-passes` uses `TimePassesHandler` timers [97].
  `TimeProfiler` (`TimeTraceScope`, `timeTraceProfilerBegin/End`) underlies
  `-time-trace` / `-ftime-trace` [98].
- **LLVM XRay.** Compiler-inserted patchable sleds, a runtime library, and the
  `llvm-xray` tools [99].

**Granularity.** Pass and analysis (MLIR timing and statistics);
action/pattern-level events (action profiling); LLVM pass and front-end phase
(`-time-passes`, `-time-trace`); function entry/exit of the *generated program*
(XRay).

**Collection mechanism and flags (verified in source).**
- `-mlir-timing`; `-mlir-timing-display=list|tree` (default `tree`);
  `-mlir-output-format=text|json` [100].
  - In multithreaded runs a *User Time* column sums all threads, while *Wall
    Time* is the longest thread [94].
  - The JSON is an aggregate: nested objects with `name`, `wall`/`user`
    `{duration, percentage}` and `passes`. It is not a timeline
    [100].
- `-mlir-pass-statistics`, `-mlir-pass-statistics-display=list|pipeline`
  [101].
- `--log-actions-to=<file>`, `--profile-actions-to=<file>`,
  `--log-mlir-actions-filter=<locs>` [102]. The action profiler writes
  events "in the Chrome trace event format" [103].
- `-mlir-debug-counter=<tag>-skip=N,<tag>-count=M` and
  `-mlir-print-debug-counter` are for bisection, not timing. The handler does
  not support multithreaded execution [96].
- LLVM: `-time-passes`, `-time-passes-per-run` [97]. `opt` and
  `llc` accept `-time-trace`, `-time-trace-granularity` (default 500 µs in
  `llc`) and `-time-trace-file` [104]. Clang has `-ftime-trace`
  [105].
- XRay: `clang -fxray-instrument`, `-fxray-instruction-threshold=N`, and
  `XRAY_OPTIONS="patch_premain=true xray_mode=xray-basic|xray-fdr"`.
  `llvm-xray account|convert|graph` can convert to Chrome trace-viewer and
  flame-graph formats [99].

**Data representation.** Text or JSON pass reports; Chrome trace JSON from
`-time-trace` and `--profile-actions-to` (timestamps from
`std::chrono::steady_clock`; the LLVM header notes that threads need not see the
same clock) [98, 103]; XRay binary logs (basic/FDR).

**Extensibility.**
- **Custom instrumentation** via `PassManager::addInstrumentation`.
- **Custom timing back-ends** by subclassing `TimingManager`.
- **Custom action observers.**
- **`TimeTraceScope`** usable anywhere in LLVM-based tools [94, 95, 98].
- **Embedded tools.** Tools built on `MlirOptMain` (e.g. `buddy-opt`) inherit
  all of the above flags [106].

**Overhead & limitations.**
- **Overhead.** Not quantified in the docs.
- **Concurrency.** The default timing manager allows concurrent callbacks, but a
  custom one is serialized unless it declares itself thread-safe [94].
- **Pass timing format.** Aggregate only. A per-pass timeline is possible only
  through action profiling, because pass runs are wrapped in a
  `PassExecutionAction` [107, 103].
- **XRay.** Its documentation still lists platforms "as of July 25, 2018"
  without RISC-V. However, RISC-V support was added in Dec 2024 (runtime
  trampolines for riscv32/riscv64), and the clang driver accepts
  `-fxray-instrument` for ELF riscv32/riscv64 [99, 108, 109, 110].
- **License.** Apache-2.0 with LLVM exception.

**Relevance to RISC-V / CPU-only stacks:** The compile-time facilities are
host-independent. XRay is a source-level option for function tracing of
generated RISC-V runtimes, though no release note confirms its maturity on
riscv64.

---

### 9. AMD ROCm profiling (rocprofiler-sdk / rocprofv3, rocprofiler-systems, rocprofiler-compute)

All three tools now live under `projects/` in the `ROCm/rocm-systems`
super-repository, and the old standalone repositories are marked deprecated.
All three are MIT-licensed [111, 112].

- **rocprofiler-sdk / rocprofv3.**
  - *Registration.* ROCm runtimes call `rocprofiler-register` at init. It finds a
    tool through a `rocprofiler_configure` symbol or `ROCP_TOOL_LIBRARIES`, and
    `rocprofv3` is itself such a tool [113].
  - *Tracing domains.* HIP, HSA, kernel dispatch, memory copy and allocation,
    scratch, RCCL, rocDecode/rocJPEG, Kokkos, OMPT and ROCTx markers
    [114].
  - *Other modes.* `--pmc` counter collection replays the application when more
    counters are requested than fit one pass. PC sampling and thread trace
    (ATT) are also available [115].
  - *Output.* The default is the **rocpd** SQLite database. CSV, JSON,
    Perfetto `.pftrace` and OTF2 are also supported. Writing CSV, pftrace or
    OTF2 directly is deprecated in favour of `rocpd convert` [116].
- **rocprofiler-systems** (formerly Omnitrace).
  - *Collection.* Dyninst binary instrumentation (runtime or binary
    rewriting), call-stack and process sampling, and causal profiling. Causal
    profiling inserts pauses into concurrent code to predict the benefit of
    speeding up a block.
  - *Output.* Perfetto `.pftrace` plus timemory JSON
    [117, 118].
  - *Platform.* Linux only [119].
- **rocprofiler-compute** (formerly Omniperf). A Python tool on rocprofiler-sdk
  for Instinct GPUs. It collects per-dispatch counters with replay and
  serialized dispatches, runs an empirical roofline from micro-benchmarks, and
  shows Speed-of-Light and memory charts
  [120].

**Relevance to RISC-V / CPU-only stacks:** None of the three is usable: they
need an AMD GPU and ROCm, and the CPU-side features are not documented for
riscv64. Two design ideas carry over: a SQLite store plus converters as the
canonical format, and tool discovery through a well-known symbol.

### 10. OpenXLA XProf / TensorBoard Profiler

- **Architecture.** XProf (Apache-2.0) is the viewer and analysis server
  (`pip install xprof`) [121]. Collection happens
  inside the framework through the TSL profiler.
- **Data model.** Collectors fill an `XSpace` protobuf: `XPlane` →
  `XLine` → `XEvent`, with `XStat` metadata
  [122].
  A capture is saved as `<host>.xplane.pb`.
- **Backends.** Each backend implements `tsl::profiler::ProfilerInterface`
  (`Start`, `Stop`, `CollectData(XSpace*)`) and registers through
  `RegisterProfilerFactory` [123].
  In-tree backends cover host, Python, CUPTI, ROCm and TPU.
- **New devices.** A PJRT plugin exposes a `PJRT_Profiler_Extension` with a C
  `PLUGIN_Profiler_Api` (create/start/stop/collect/serialize)
  [124].
- **Tools.** Trace Viewer, Overview, Memory Profile/Viewer, Graph Viewer, HLO Op
  Stats/Profile, Roofline and Perf Counters. The checked tool pages list "TPU and
  GPU" as supported platforms [125].
- **Framework entry points.** JAX uses `jax.profiler` (`TraceAnnotation` for
  custom events); PyTorch/XLA uses `torch_xla.debug.profiler`
  [126].

**Relevance to RISC-V / CPU-only stacks:** Not usable on riscv64. PyPI has no
riscv64 wheels for xprof or jaxlib [127].
The XSpace schema and the C-ABI profiler plugin are reusable design patterns.

### 11. IREE profiling infrastructure and Tracy integration

IREE is the closest analogue to Buddy: an MLIR compiler plus a HAL runtime. It
has two layers [128].

**1. Tracy instrumentation throughout.**
- *Runtime build options.* `-DIREE_ENABLE_RUNTIME_TRACING=ON`;
  `IREE_TRACING_PROVIDER` = `tracy` (default), `console`, or a custom header;
  `IREE_TRACING_MODE` defaults to 2 [129].
- *Modes and macros.* Mode 1 gives instrumentation and logs, 2 adds device
  zones and allocation tracking, 3 adds allocation call stacks and fibers, and
  4+ adds instrumentation call stacks. Macros include `IREE_TRACE_ZONE_BEGIN/END`,
  `IREE_TRACE_PLOT_VALUE_*`, `IREE_TRACE_FRAME_MARK` and `IREE_TRACE_MESSAGE`
  [130].
- *CPU dispatches.* Each dispatch becomes a zone named after its export, with
  a source location from the executable library's tables
  [131].
  The compiler flag `--iree-hal-executable-debug-level` (0–3, default 2)
  controls how much source information is embedded
  [132].
- *GPU zones.* The CUDA/HIP drivers emit GPU timestamp zones
  [133].
- *Compiler tracing.* `-DIREE_ENABLE_COMPILER_TRACING=ON` turns MLIR passes
  into Tracy zones through a `PassInstrumentation` (`PassTracing`)
  [134].
- *Capture.* Run with `TRACY_NO_EXIT=1`, then use the GUI, `iree-tracy-capture`
  or `tracy-csvexport` [135].

**2. HAL-native device profiling (`.ireeprof`, 2026).**
- *API.* `iree_hal_device_profiling_begin/flush/end` with a profile sink
  [136].
- *Tool flags.* `--device_profiling_mode`, `--device_profiling_output`,
  `--device_profiling_filter_function` and `--print_device_statistics`. The docs
  show `--device_profiling_filter_export`, but the source defines `_function`
  [137, 138].
- *Reading.* `iree-profile` summarizes and exports JSONL, and
  `iree-profile-render` produces Perfetto `.pftrace`.
- *Driver support.* The CPU drivers (local-task/local-sync) record queue,
  host-execution (workgroup/tile counts), memory and executable-metadata
  events [139].
  CUDA/HIP return `UNIMPLEMENTED` [140].

**3. Dispatch instrumentation.**
`--iree-hal-instrument-dispatches=<size>` adds a device-side ring buffer and
`hal.instrument.*` ops [141].
The runtime dumps it with `--instrument_file=`, and `iree-dump-instruments`
decodes it [142].

**Relevance to RISC-V / CPU-only stacks:** IREE documents cross-compiling for
riscv64 Linux [143],
but its docs say nothing about Tracy on riscv64. There, Tracy uses its fallback
timer (§5). The portable-C local-HAL `.ireeprof` path has no documented
architecture restriction. Architecturally, IREE shows the pattern Buddy lacks:
one tracing macro layer shared by compiler and runtime, dispatch zones carrying
source locations, and a device-profiling ABI with a Perfetto renderer.

### 12. PyTorch Holistic Trace Analysis (HTA)

- **What it is.** A pure-Python, pandas-based library (MIT). It loads one
  Kineto Chrome-trace JSON per rank from a directory and runs on "Linux and Mac
  with Python >= 3.10" [144].
- **Analyses.** Temporal breakdown, idle-time breakdown (host wait / kernel
  wait / other), kernel breakdown, communication–computation overlap, frequent
  kernel sequences, CUDA launch statistics, queue-length and memory-bandwidth
  counters, critical-path analysis and `TraceDiff`
  [145].
- **GPU assumptions.** A "GPU kernel" is any event with `stream != -1`
  [146].
  Kernels are classified by name patterns (`^nccl`, Memcpy/Memset, …)
  [147].
  Critical-path analysis matches `cudaLaunchKernel` and related runtime names
  [148].
- **Extensibility and cost.** There is no device-plugin API. The tool works
  offline, so it adds no runtime overhead.

**Relevance to RISC-V / CPU-only stacks:** It runs on any host, but a CPU-only
trace (all `stream == -1`) gets little from it. To benefit, a RISC-V
accelerator backend would have to emit Kineto-style device events with stream
ids and correlation flows (inference).

### 13. Intel VTune Profiler + ITT / JIT APIs

- **ittapi structure.** Two parts: an open static part linked into the
  application, and a tool-specific dynamic collector found through
  `INTEL_LIBITTNOTIFY64`. ittapi is BSD-3-Clause / GPL-2.0 dual licensed
  [149].
- **ITT annotations.** Domains, string handles, `__itt_task_begin/end`, frames,
  counters, markers and `__itt_pause/resume`
  [150].
- **JIT profiling API.** `iJIT_NotifyEvent` reports generated code
  [151].
- **LLVM listeners.**
  - `IntelJITEventListener` (`LLVM_USE_INTEL_JITEVENTS`) feeds VTune.
  - `PerfJITEventListener` (`LLVM_USE_PERF`) writes perf jitdump files
    [152].
  - MLIR's ExecutionEngine exposes both [89].
- **PyTorch.** Integrates through `torch.profiler.itt` / `emit_itt`
  [1].
- **Requirements.** Hardware event-based sampling "requires a genuine Intel®
  processor" [153].
  VTune is closed source [154].

**Relevance to RISC-V / CPU-only stacks:** Not usable. ittapi classifies
riscv64 as `ITT_ARCH_UNSUPPORTED` [155].
The transferable piece is LLVM's perf-jitdump listener, which targets Linux perf
on any architecture.

### 14. uftrace

- **What it is.** A function-graph tracer for C, C++, Rust and Python (GPL-2.0)
  [156].
- **Hooks.** Entry/exit hooks come from `-pg`, `-finstrument-functions`,
  `-fpatchable-function-entry`, dynamic patching (`-P`), PLT hooking for
  library calls, and Python hooks.
- **Data.** It records timestamps, arguments and return values. Kernel
  functions come via ftrace, and PMU counters and scheduling events via
  perf_event.
- **Commands.** `record`, `replay`, `report`, `live`, `graph`, `dump`, `script`
  and `tui`.
- **Export.** `uftrace dump --format=chrome` (Chrome/Perfetto JSON) or
  `--format=flame-graph` [157].
- **Overhead.** `-pg` adds an `mcount()` call per function. Full dynamic
  patching of unmodified binaries is documented for x86_64 and AArch64 only
  [158].

**Relevance to RISC-V / CPU-only stacks:** `arch/riscv64` exists, and riscv64
has been supported since v0.15. v0.20 (2026-08) added
`-fpatchable-function-entry` dynamic tracing on riscv64
[159]. This makes uftrace the most
complete native function tracer for the board (Part 2 §4).

### 15. eBPF: bpftrace and BCC

- **bpftrace** (Apache-2.0) compiles scripts with LLVM and attaches them through
  libbpf. Probe types include kprobes, uprobes, USDT, tracepoints, fentry/fexit
  and perf events [160].
  `profile:hz:99 { @[ustack] = count(); }` aggregates stacks in the kernel,
  ready for flame graphs [161].
  `profile` probes use the software CPU-clock event, so they do not need
  PMU-overflow sampling [162].
- **BCC** (Apache-2.0) is the older Python/C++ front end
  [163].
- **Requirements.** Kernel ≥ 6.1 with BPF JIT, kprobes and uprobes enabled
  [164].

**Relevance to RISC-V / CPU-only stacks:** Usable in principle: the riscv64
kernel has an eBPF JIT and selects `HAVE_KPROBES`/`ARCH_SUPPORTS_UPROBES`
[165], bpftrace
has `src/arch/riscv64.cpp` [166],
and Debian builds it for riscv64 [167].
Bianbu's kernel configuration was not checked. Uprobes/USDT on Buddy runtime
entry points need no rebuild of generated code.

### 16. PyTorch out-of-tree accelerator profiler integration (PrivateUse1)

Two paths are documented [10].

1. **Legacy stubs.**
   - Called through `torch.autograd.profiler.profile(use_device=...)`.
   - The backend subclasses `torch::profiler::impl::ProfilerStubs` (`record`,
     `elapsed`, `mark`, `rangePush/Pop`, `synchronize`, …) and calls
     `registerPrivateUse1Methods()` [168].
2. **Kineto plugin.** Used with
   `torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1])`.
   - The backend implements `libkineto::IActivityProfiler` (a factory:
     `name()`, `availableActivities()`, `configure()`) and
     `IActivityProfilerSession` (`start`, `stop`, `processTrace`,
     `getTraceBuffer`, correlation-id push/pop)
     [169].
   - It registers with `REGISTER_PRIVATEUSE1_PROFILER(MyProfiler)`. That
     forwards the factory to `libkineto::api().registerProfilerFactory()` when
     Kineto initializes [170].
     The macro first shipped in v2.12.0.
   - Device events are `GenericTraceActivity` entries linked to CPU ops with
     async CPU→device flows.
   - Kineto activity types include `PRIVATEUSE1_RUNTIME` (24) and
     `PRIVATEUSE1_DRIVER` (25), alongside `XPU_RUNTIME`, `HPU_OP` and `MTIA_*`
     [171].
   - The in-tree OpenReg extension is the reference implementation
     [172].

**Python side.** `torch.utils.rename_privateuse1_backend("foo")` also aliases
`ProfilerActivity.FOO`. There is no function named
`register_privateuse1_backend` [173].

**Other vendors.**
- Intel XPU uses an in-tree XPUPTI Kineto plugin
  [174].
- Ascend `torch_npu` ships its own profiler and, on master, a Kineto plugin
  registered through the same macro [175].

**Relevance to RISC-V / CPU-only stacks:** Works on any architecture PyTorch
builds for; PyPI has no riscv64 wheel for torch 2.15
[176]. This is the documented route to put
Buddy- or RuyiAI-executed kernels into `torch.profiler` traces as device
activities correlated with their ATen ops.

### 17. Other tools briefly

- **ONNX Runtime profiler.** `SessionOptions.enable_profiling` writes a
  per-node JSON trace for Perfetto/`chrome://tracing`. Since 1.17, EPs can
  contribute device events "if the EP's SDK supports it"
  [177].
  SpacemiT's EP has its own profile switch (Part 2 §5.3).
- **Score-P / OTF2.** An HPC instrumentation suite (BSD-3-Clause) that writes
  OTF2 traces and CUBE4 profiles for Vampir, Scalasca and TAU
  [178]. OTF2 is also a rocprofv3 export
  format (§9). Supported architectures are not listed on the pages checked.
- **Vendor CPU-stack tracers on RISC-V.** spine-triton CPU Proton, the SpacemiT
  ORT EP profile and SpacemiT ggml tracing are described in Part 2 §5.3.

## Part 2: RISC-V profiling: state of the art (documented)

Snapshot of 2026-11-25. Mainline Linux is at v7.4-rc4 [179].
The SpacemiT K3 vendor kernel is 6.18.3, from `spacemit-com/linux-6.18`, branch
`k3-br-v1.0.y` [180]. This file reports
documentation and source reading only. Anything about the K3 board itself is
stated as the vendor documents it, not as measured.

### 1. Linux perf on RISC-V

#### 1.1 SBI PMU extension

Supervisor software cannot program the machine-mode counter selectors
(`mhpmevent*`) directly. Linux therefore asks firmware (OpenSBI) to do it
through the **SBI PMU extension** (EID `0x504D55`). The functions, by the SBI
version that introduced them, are:
- **v0.3:** `num_counters`, `counter_get_info` (counter discovery),
  `counter_config_matching` (find a counter that can count an event and program
  it), `counter_start`, `counter_stop`, `counter_fw_read`.
- **v2.0:** `counter_fw_read_hi` and `snapshot_set_shmem`. The snapshot is a
  shared-memory area that holds counter values and an overflow bitmap. It is
  filled through the `SBI_PMU_START_FLAG_INIT_SNAPSHOT` and
  `SBI_PMU_STOP_FLAG_TAKE_SNAPSHOT` flags.
- **v3.0:** `event_get_info`.

Event types are general (0), cache (1), raw (2, 48-bit, deprecated), raw v2
(3, 56-bit) and firmware (15). Firmware events count, for example,
misaligned-access traps, illegal instructions, IPIs and remote fences
[181].
SBI v3.0 was released as ratified on 2025-07-16
[182].

Platform-specific mapping from generic perf events to `mhpmevent` values lives
in the firmware device tree's `riscv,pmu` node, which OpenSBI parses
[183].
SpacemiT's Bianbu perf guide notes that this node is "not visible to the Linux
perf framework" [184].

#### 1.2 ISA extensions that matter for profiling

| Extension | What it provides | Relevance |
|---|---|---|
| Zicntr | `cycle`, `time`, `instret` user CSRs [185] | Basic counting and timestamps |
| Zihpm | `hpmcounter3`–`hpmcounter31` [186] | Programmable event counters |
| **Sscofpmf** | Overflow (OF) and mode-inhibit bits in `mhpmevent`, read-only `scountovf`, the local counter-overflow interrupt (LCOFI, interrupt 13). Applies to **hpmcounter3–31 only** [187] | Needed for `perf record` sampling on hardware events and for user/kernel filtering |
| Smcntrpmf | Privilege-mode filtering for `mcycle`/`minstret` (`mcyclecfg`/`minstretcfg`). Their OF bit "is read-only 0, since these counters do not generate local-counter-overflow interrupts" [188] | Mode-filtered cycle/instret counting. They can **never** be overflow-sampled |
| Smcdeleg / Ssccfg (+ Smcsrind / Sscsrind) | Delegate counters to S-mode and configure them through indirect CSR access, without SBI ecalls [189, 190] | Lower-overhead counter programming |
| Smctr / Ssctr | Control Transfer Records (LBR-like), v1.0 ratified 2024-11-23 [191] | Branch-stack sampling. There is no mainline perf driver yet (see below) |

The privileged spec 20241017 preface lists these extensions as ratified
[192].
Standalone v1.0 releases are dated:
- Smcntrpmf: 2023-11-30 [193].
- Smcsrind: 2024-02-28 [194].
- Smcdeleg/Ssccfg: 2024-04-01 [195].

The exact Sscofpmf ratification date was not pinned down.

#### 1.3 Kernel drivers

- **`drivers/perf/riscv_pmu_sbi.c`** registers the PMU named `cpu` [196].
  Its history:
  - initial driver and Sscofpmf support in v5.18
    [197, 198];
  - SBI PMU snapshot and firmware-counter high bits in v6.10
    [199];
  - SBI v3.0 raw-v2 events and `EVENT_GET_INFO` in v6.18
    [200].
- **Without Sscofpmf** (or the T-Head/Andes vendor overflow-IRQ errata), the
  driver prints "Perf sampling/filtering is not supported as sscof extension is
  not available". It then marks the PMU `PERF_PMU_CAP_NO_INTERRUPT |
  PERF_PMU_CAP_NO_EXCLUDE`. Hardware events can be *counted* (`perf stat`) but
  not *sampled* (`perf record -e cycles` fails), and there is no user/kernel
  filtering [196].
  Firmware counters never overflow.
- **`riscv_pmu_legacy.c`** is used when SBI PMU is absent. It supports only
  `cycles`/`instructions`, without interrupts [201].
- **Snapshot in practice.** Upstream OpenSBI still returns `SBI_ENOTSUPP` for
  `SNAPSHOT_SET_SHMEM` ("OpenSBI doesn't support snapshot yet")
  [202].
  On bare-metal Linux, every counter start, stop and read of a hardware counter
  that involves firmware is therefore an ecall.
- **Counter delegation.** The "Add Counter delegation ISA extension support"
  series reached v9 (2026-08-07, 20 patches) [203].
  - Patches 1–10 landed in v7.3: CSR definitions, ISA parsing for
    Smcsrind/Smcntrpmf/Smcdeleg/Ssccfg, indirect-CSR helpers and DT bindings
    [204, 205].
  - The perf-driver half (S-mode counter delegation, event-to-counter mapping,
    a perf JSON `CounterIDMask` field) is **not** in mainline as of v7.4-rc4.
    linux-next was not checked.
- **CTR.** There is no CTR (branch-record) perf driver in mainline
  `drivers/perf`.

#### 1.4 User-space counter access (`kernel.perf_user_access`)

On RISC-V the default is `1`. In that mode, user space may read counters only
*through perf* (an mmap'd event page). "Any direct access without perf
intervention will trigger an illegal instruction". The value `2` is a deprecated
legacy mode with direct `cycle`/`instret` access, and the `time` CSR is always
accessible [91]. The default changed in v6.6. The commit warns that
this "will break userspace applications which rely on direct access to rdcycle…
most… can instead use rdtime" [206].
libperf can read counters from user space on rv64 through the mmap page
[207].

**Consequence for runtimes.** Raw `rdcycle` instrumentation, as in Buddy's
out-of-tree trace runtime (Part 3 §1.1), needs either
`perf_user_access=2` or a switch to `rdtime` or perf self-monitoring.

#### 1.5 Call graphs

- **`--call-graph fp`.** The kernel walks frame pointers. The program "and the C
  library need to be compiled with -fno-omit-frame-pointer"
  [208].
- **`--call-graph dwarf`.** RISC-V selects `HAVE_PERF_REGS` and
  `HAVE_PERF_USER_STACK_DUMP` [165],
  and libdw-based unwinding for RISC-V has existed since v5.4
  [209].
- **Bianbu's perf build.** perf 6.18.3 on Bianbu reports `dwarf-unwind: on
  (libdw)` and `auxtrace: on` [210].
- **No LBR-style branch stack upstream.**

### 2. Vendor event JSON (`tools/perf/pmu-events/arch/riscv/`)

The perf tool builds a CPU id from `mvendorid-marchid-mimpid` in
`/proc/cpuinfo` [211]
and matches it against `mapfile.csv` [212].

Mainline entries:
- **SiFive:** `sifive/bullet` (U74, v6.2), `bullet-07`, `bullet-0d`, `p550` and
  `p650` (v6.15) [213, 214].
- **T-Head:** `thead/c900-legacy` (C9xx, v6.8; C920V2 id added in v6.19)
  [215, 216].
- **StarFive:** `starfive/dubhe-80` (v6.8).
- **Andes:** `andes/ax45` (v6.9) [217].
- **OpenHW:** `openhwgroup/cva6` (v7.0) [218].
- **Common file:** `riscv-sbi-firmware.json` defines 22 `FW_*` SBI firmware
  events that vendor directories reference via `ArchStdEvent` (v6.2)
  [219].

**SpacemiT: no directory in mainline.**
- SpacemiT's K1 vendor kernel (linux-6.6) has `spacemit/x60` (mapfile key
  `0x710-0x8000000058000001-*`, 164 events), including vector and VPU stall
  events but **no IME/matrix events**
  [220].
- The K3 vendor kernel (linux-6.18) mapfile has **no SpacemiT entry**, so no
  X100 or A100 JSON exists in either tree [180].
- A SpacemiT IOMMU HPM event file was proposed in Feb 2026 and is not merged
  [221].

### 3. RISC-V trace

#### 3.1 Specifications

| Spec | Status | Source |
|---|---|---|
| Efficient Trace (E-Trace) | v2.0 ratified. v2.1 marked Ratified, dated 2026-10-20 | [222] |
| N-Trace (Nexus-based) | 1.0 ratified (2024-11-22) | [223] |
| Trace Control Interface (TCI) | 1.0 ratified (Nov 2024). MMIO register map for encoders, funnels, sinks | [224] |
| Trace Connectors | 1.0 ratified (Nov 2024) | [225] |
| E-Trace Encapsulation | v1.0.0 ratified (2024-07-04) | [226] |

Reference decoders exist: an N-Trace encoder and decoder in C (`refcode/c`)
[227], and
an E-Trace reference flow [228].

#### 3.2 Upstream Linux: "Linux RISC-V trace framework and drivers"

- **Series history.** v1 was posted 2025-10-02
  [229]. The latest found is v4
  (2026-04-29, 12 patches, rebased on 7.1-rc1). The thread shows the DT binding
  reviewed and a proposal to send a first pull request
  [230].
- **Contents.** It adds `drivers/hwtracing/rvtrace/` (core, platform, encoder,
  RAM sink, and perf AUX integration), `include/linux/rvtrace.h`, the DT binding
  `riscv,trace-component`, perf `arch/riscv/util/auxtrace.c`, and an *initial*
  `rvtrace-decoder`.
- **Design.** It is protocol-agnostic (E- or N-Trace). Discovery of protocol
  parameters is "left to user-space trace decoder". It requires TCI-compliant
  MMIO encoder and RAM-sink components. Testing was on QEMU `virt` with
  `perf record -e rvtrace/event=0x1/`.
- **Status.** **Not merged.** Mainline `drivers/hwtracing/` has only
  `coresight`, `intel_th`, `ptt` and `stm`.

#### 3.3 What `rvtrace` on the SpacemiT K3 actually is

SpacemiT posted a competing "[RFC PATCH 00/12] Add Linux RISC-V trace support
via CoreSight" (2026-04-13) [231].
- **Design.** RISC-V encoder, funnel and ATB-bridge drivers live inside
  `drivers/hwtracing/coresight/` and use CoreSight TMC (ETF/ETR) sinks. perf
  gains an N-Trace decoder in `tools/perf/util/nexus-rv-decoder/`.
- **Status.** Not merged. A later reply proposed a shared layer between
  CoreSight and the rvtrace framework [232].

The **K3 vendor kernel ships this CoreSight-based code**:
- The drivers are `drivers/hwtracing/coresight/rvtrace-*.c`.
- `include/linux/coresight-pmu.h` contains
  `#ifdef CONFIG_RVTRACE #define CORESIGHT_ETM_PMU_NAME "rvtrace"`. The
  `rvtrace` entry in `/sys/bus/event_source/devices` is therefore the CoreSight
  ETM PMU (`cs_etm`) under another name, not the upstream rvtrace framework
  [233, 234].
- The topology comes from `k3-trace.dtsi`: one `riscv,trace-encoder` per hart
  (8 X100 + 8 A100), ATB bridges, 4 RISC-V funnels, a CoreSight funnel, and TMC
  ETF/ETR sinks [235].

The SpacemiT Trace User Guide [210]
documents:
- **Protocol and modes:** N-Trace, **branch trace messages (BTM) only, no
  history trace (HTM)**, and no data trace.
- **Usage:** `perf record -e rvtrace/@tmc_etr0/ --per-thread <cmd>`, then
  `perf script` (with `--firmware fw_dynamic.elf` to decode OpenSBI).
- **Buffer:** the default ETR buffer is 1 MB. It can also be dumped via sysfs or
  `/dev/tmc_etr0`, enabled at boot, or read over JTAG/OpenOCD.
- **Data loss:** the guide's own example output contains "A FIFO overrun has
  resulted in the loss of one or more messages".

### 4. Profiler tool support on riscv64

| Tool | riscv64 status (documented/source) |
|---|---|
| Linux perf | Supported. Sampling depends on Sscofpmf, and named events on vendor JSON (§1–2) |
| Tracy (v0.15.0) | Not listed. The manual's Linux platforms are "x86, x64, ARM, ARM64" [70]. Its hardware timer is used only with `rdtsc`/`cntvct`, so riscv64 falls back to `clock_gettime(CLOCK_MONOTONIC_RAW)` [236]. The Linux `perf_event_open` sampling backend is arch-generic [237]. The vendored Capstone is built without RISC-V, so there is no disassembly view [238] |
| Perfetto | Source support: `PERFETTO_ARCH_CPU_RISCV` [239]. Standalone riscv64 Linux builds were added in 2023 and tested with `tracebox` on a HiFive Unmatched [240]. Not official: the build docs list only arm/arm64/x64 cross targets [241], and releases ship no riscv64 binaries [242]. Nothing is documented for the SDK on riscv |
| uftrace | `arch/riscv64` exists [243]. Supported since v0.15 (2024-01) with `-pg`/`-finstrument-functions`. v0.20 (2026-08-30) added dynamic tracing via `-fpatchable-function-entry` on riscv64 [159] |
| LLVM XRay | Runtime and clang driver support riscv32/riscv64 since Dec 2024 [108, 109]. XRay docs not updated [99] |
| PyTorch Profiler (CPU) | `perf_event_open`-based per-operator counters are arch-generic Linux code [8] |

### 5. SpacemiT-specific profiling resources

#### 5.1 Bianbu perf guide

Source: [184].

- **X60 (K1).**
  - Has 16 programmable counters (`mhpmcounter3`–`18`).
  - `cycles` and `instructions` live on `mcycle`/`minstret`. Since Sscofpmf
    defines no overflow interrupt for these, `perf record`/`perf top` on
    `cycles`/`instructions` give no samples. The guide recommends `cpu-clock` or
    other hardware events instead.
- **X100 (K3).**
  - `cycles`→`mhpmcounter17` and `instructions`→`mhpmcounter18` are ordinary
    programmable counters, so **sampling on `cycles`/`instructions` works**.
  - 14 shared counters (`mhpmcounter3`–`16`) can count other events at the same
    time; more events are multiplexed.
  - Several generic events are unmapped (e.g. `cache-misses`,
    `cache-references`, `ref-cycles`, `stalled-cycles-*`).
  - Raw selectors are allowed within a documented list.
  - The guide pins measurements to X100 cores with `taskset`.
- **A100 (K3 AI cores).** No equivalent section was found.

#### 5.2 Firmware and device tree

- **Firmware.** The K3 firmware is OpenSBI 1.6 reporting SBI 2.0 (branch
  `k3-br-v1.0.y`) [244].
  - PMU snapshot is not supported.
  - `EVENT_GET_INFO` exists in firmware but is unused, because Linux calls it
    only for SBI ≥ 3.0.
- **Device tree.** Mainline and vendor DTs list `sscofpmf`, `zicntr` and `zihpm`
  for X60, X100 **and A100**. They list neither `smcntrpmf` nor `smcdeleg`. The
  timebase is 24 MHz [245, 246].
- **Datasheet.** The K3 datasheet mentions a RISC-V PMU and Debug/Trace for X100
  and A100, but gives no event lists [247].
- **IME.** The IME extension document defines no performance counters
  [248].

#### 5.3 AI-stack profilers shipped by SpacemiT

- **ONNX Runtime SpacemiT EP.** `SPACEMIT_EP_DEBUG_PROFILE=<prefix>` dumps a
  per-operator JSON profile viewable in Chrome tracing/Perfetto. It is separate
  from ORT's own `enable_profiling` [249].
- **spine-triton** (SpacemiT's Triton CPU backend) has a **CPU Proton path**
  [250, 251]:
  - In-kernel `pl.enter_scope`/`pl.exit_scope` instrumentation.
  - `proton.scope` measures **host-side CPU cycles and instructions via
    perf_event**, and cannot see individual kernels.
  - `PROTON_KERNEL_CAPTURE=1` compiles `proton_enter_kernel`/`proton_exit_kernel`
    calls into the launcher (absent otherwise), so every kernel launch is
    recorded with its name and grid.
  - `PROTON_OUTPUT=*.json|*.hatchet` selects Chrome trace or Hatchet output.
  - This is the closest existing precedent for Triton-RISCV.
- **SpacemiT llama.cpp fork** (branch `mtmd-backend`). Building with
  `-DGGML_BUILD_PROFILE=ON` and running with `GGML_TRACE=1` writes
  `ggml_trace.json`: Chrome-trace events per op and per thread, timed with
  `clock_gettime(CLOCK_MONOTONIC)` in µs, with separate hooks for IME ops
  [252, 253].

### 6. Implications for a Buddy/RuyiAI profiler (design inferences from the documents above)

1. **Sampling.** On X100, PMU-overflow sampling works for mapped events,
   including `cycles`. On X60, `cycles`/`instructions` cannot be sampled, so use
   `cpu-clock`. A100 advertises Sscofpmf, but its event table is undocumented
   and must be checked on hardware.
2. **Counting cost.** There is no SBI snapshot and no counter delegation on the
   K3 firmware/kernel, so each counter start, stop or configure is an SBI ecall.
   Per-region counter reads should go through perf's mmap self-monitoring (or be
   aggregated), not repeated `ioctl`s.
3. **Event names.** No X100/A100 JSON exists. A profiler must carry its own
   table of raw selectors; their meanings come only from the Bianbu guide and
   the firmware DT.
4. **Timestamps.** `rdtime` (24 MHz, ≈41.7 ns) or `clock_gettime` work. Raw
   `rdcycle` traps by default.
5. **Hardware trace.** It exists on K3 but is vendor-only: CoreSight-based, N-Trace
   BTM, lossy, and needs vendor perf with a Nexus decoder. Treat it as an
   optional backend.
6. **Viewer.** Chrome-trace JSON viewed in Perfetto UI is already the de facto
   format across SpacemiT's ORT EP, spine-triton Proton and ggml tracing.

## Part 3: Existing profiling support in Buddy Compiler and Triton-RISCV

Status: documented and source-level reading only (no experiments in this file).
Snapshot: buddy-mlir `main` @ `a051ba6` (2026-11-24) [254]; buddy-examples
`main` @ `d768b18` and branch `alexnet-workload` @ `7c26608`; RuyiAI-Stack/triton-riscv
`main` @ `8178020` (2026-11-25) [255]; upstream Triton `main` @ `2466733`.
All file paths below are relative to the respective repository root.

### Summary

| Facility | Where | Granularity | Mechanism | Output | Main gaps |
|---|---|---|---|---|---|
| `buddy_trace` dialect + `-convert-trace-to-llvm` | buddy-mlir midend + frontend; runtime hooks in buddy-examples / `runtime/boscame` | Buddy-graph node, optionally child `linalg` / `buckyball` ops (≤4 levels) | Compiler-inserted calls around regions; cycle counter reads | Per-region text files (Linux) or UART summary (bare metal); optional Chrome-JSON converter | Not wired into the LLM `.rax`/`buddy-cli` path; cycles used as timestamps; converter not on default branch and not format-compatible with current runtime; `rdcycle` traps in Linux user mode by default |
| `BUDDY_THREAD_POOL_PROFILE=1` | `runtime/threadpool/BuddyThreadPool.c` | Parallel region (outlined OpenMP body) | Runtime timing of fork/join and barriers | Aggregate table on stderr at unload | No timeline; only with `"thread_pool": true`; manual symbolization |
| `buddy-cli` `[Prefill]` / `[Decode]` | `runtime/llm/TextGeneration.cpp` | Generation phase | `std::chrono` around prefill and decode loop | One stderr line | Phase level only |
| LinalgBench / ModelBench | `benchmarks/` | Kernel / model entry point | Wall-clock loops | CSV + console table | No counters, no traces |
| Upstream MLIR flags (`-mlir-timing`, …) | `buddy-opt` (uses `MlirOptMain`) | Pass | MLIR PassInstrumentation | Text/JSON report | Compile time only |
| Upstream Triton env vars (`MLIR_ENABLE_TIMING`, …) | Triton-RISCV `make_ttir` stage only | Pass | MLIR `enableTiming()` | stderr text | Later stages run as subprocesses and are not covered |
| Triton launch hooks | Triton-RISCV `backend/driver.py` | Kernel launch | `launch_enter_hook`/`launch_exit_hook` | Python callbacks | No profiler backend consumes them on CPU |
| `python/performance` benchmarks | Triton-RISCV | Triton kernel vs. PyTorch vs. torch+Buddy | `time.perf_counter` / `time.process_time` | Console + CSV | Host-side, wall-clock only |

### 1. Buddy Compiler (buddy-mlir)

#### 1.1 `buddy_trace` dialect and the trace framework

This is the most complete profiling facility in Buddy today. Its README calls it
"a unified trace framework for workload profiling and debugging" [256].

- **Frontend.** A hand-written `trace.toml` lists Buddy-graph node names (taken
  from the graph dump written via `DynamoCompiler(verbose=True, verbose_path=...)`)
  together with an integer `id` (or an `id_path`), a human-readable `tag`, and an
  optional `extend` list. Each `extend` entry is a table with `dialect` (`linalg` or
  `buckyball`), `granularity` (only `op` is accepted) and `include` (op names)
  [256, 257]. `TraceInsertionPass` wraps the op-lowering
  registry so that each selected node is emitted between `buddy_trace.start` and
  `buddy_trace.end`. Configured nodes that do not match any graph node raise an
  error [258].
- **Dialect.** `buddy_trace` has two ops: `start {id, tag?}` and
  `end %v {id, tag?} : T`. `end` forwards the traced value so the region stays
  attached to a dataflow result. The dialect description says the ops are
  "explicit profiling and debugging observation points. Backend-specific passes
  lower these ops to runtime calls, target intrinsics, or device trace
  instructions." [259]
- **Middle-end refinement.** `-extend-trace-to-linalg` and
  `-extend-trace-to-buckyball` create child scopes around matching ops inside a
  marked scope. Child scopes carry `generated = true`, `id_path = [parent, child]`,
  `level`, `parent` and `trace_type` attributes. The lit test checks that these
  attributes survive one-shot bufferization [260, 261].
  This gives a **graph-node → linalg-op → accelerator-op** hierarchy, at most 4
  levels deep (`kRuntimeTracePathMaxDepth = 4`).
- **Lowering.** The pass pipeline
  `-convert-trace-to-llvm="tensor-trace,cycle-trace"` replaces the ops with calls to
  `buddyTraceCycleStart[Path]`, `buddyTraceCycleEnd[Path]`,
  `buddyTraceTensorF32[Path]` and `buddyTraceTensorBF16[Path]`. These are declared
  with `llvm.emit_c_interface`, so the runtime implements
  `_mlir_ciface_buddyTrace*`. The `*Path` variants pass
  `(id, depth, path0..path3)` [260, 261].
- **Runtimes.**
  - *Bare metal (in tree):* `runtime/boscame/runtime/bare_runtime_trace.c` reads
    `rdcycle`. It keeps count, total, min and max per id and prints a
    `[buddy-trace] cycle summary` over UART. A `BARE_RUNTIME_TRACE_LIVE` mode
    prints each region as it ends [262].
  - *Linux/x86 (out of tree, buddy-examples):* `runtime/trace/trace.cpp` reads
    `rdcycle` on RISC-V and `lfence; rdtsc` on x86-64 Linux. It writes one text
    record per region execution under
    `<exe dir>/trace/controller-N/thread-M/{cycle,tensor}/trace-<path>.txt`, with
    keys `platform`, `counter`, `pid`, `tid`, `start`, `end` and `elapsed`, plus a
    `cycle/summary.txt`. With `BUCKYBALL_DEVICE_TRACE` it instead writes
    12 × 64-bit `trace_event` records to `/dev/trace`, a device trace sink
    [263].
- **Visualization.** The README points to `models/scripts/perfetto.py` in
  buddy-examples [256], but that path no longer exists on
  buddy-examples `main`. A converter exists at `framework/trace/perfetto.py` on
  branch `alexnet-workload`. It emits Chrome-trace JSON: complete events
  (`"ph": "X"`, `cat: "buddy.trace"`), one `tid` per trace level, `ts`/`dur` taken
  from cycle values, and `args` holding `id`, `id_path`, the graph node and the
  tensor-dump file [264].

**Granularity:** a region around a Buddy-graph node (an ATen-level op after
decomposition), optionally refined to individual `linalg` or `buckyball` ops.
Each region records cycles, and tensor values can be dumped as well.

**Gaps (from source reading):**
1. Not connected to the LLM deployment path. A code search for
   `convert-trace-to-llvm` in buddy-mlir finds only the README, the pass and its
   lit test. `tools/buddy-codegen`, the `.rax` models and `buddy-cli` do not use
   it, and the Linux runtime hooks live outside the repository.
2. Time base. The converter puts **cycle counts** into the Chrome-trace `ts`/`dur`
   fields, which the format defines in microseconds. It records no frequency or
   clock-domain metadata, so the timeline axis cannot be aligned with OS or other
   traces.
3. RISC-V Linux user mode. The out-of-tree runtime uses raw `rdcycle`. On RISC-V
   Linux the default `kernel.perf_user_access = 1` makes direct cycle/instret CSR
   reads without perf intervention trap as illegal instructions. Only `time` is
   always readable, and `2` is a deprecated legacy mode [91]. The README
   itself mentions `rdtime` as an alternative [256]. See Part 2.
4. Format drift. The branch converter accepts only the `start`, `end` and
   `elapsed` keys and raises on any other key. The `main` runtime also writes
   `platform`, `counter`, `pid` and `tid`, and appends repeated executions to the
   same file [264, 263].
5. Overhead. Every region end opens a file and writes to it, unbuffered
   (`setvbuf(..., _IONBF)`) [263]. The README notes that tensor-trace
   perturbs cycle-trace [256]. The cost has not been quantified in
   the docs.
6. No hardware counters other than the cycle CSR, no OS or thread-pool events,
   and no link to symbols that `perf` could attribute samples to.

#### 1.2 Model thread pool profiler (`BUDDY_THREAD_POOL_PROFILE`)

- **Scope.** This applies only to models built with the spec field
  `"thread_pool": true`. That replaces libomp with `runtime/threadpool/BuddyThreadPool.c`,
  which implements the six `__kmpc_*` entry points the generated OpenMP code calls
  [265].
- **Mechanism.** With `BUDDY_THREAD_POOL_PROFILE=1`, the pool times every parallel
  region with `clock_gettime(CLOCK_MONOTONIC)`. It records the barrier waits of
  all threads and of thread 0, and the "gaps" between regions, i.e. serial code on
  the caller plus any time spent outside the model. Results are aggregated per
  region function in a hash table of `BUDDY_THREAD_POOL_PROFILE_SLOTS` (default
  1024) slots [266].
- **Output.** When the library is unloaded, the pool prints a text table on
  stderr. A summary line gives the span from first to last region, the time in
  regions, the gaps and the barrier thread-seconds. Then one row per region
  function follows: `<library>+<offset> calls wall_ms gap_before_ms gap_after_ms
  barrier_thread_ms thread0_barrier_ms barriers`. Offsets come from `dladdr`, and
  `nm -n` on the library names the function [266, 265].
- **Documented overhead.** The pool adds two clock reads per region and per
  barrier, plus one shared atomic add per barrier. The doc gives this as "under 1%
  of a Qwen3-VL-30B-A3B decode step" on the K3 with 8 threads (337 regions per
  token). Without the variable the cost is one branch per region and per barrier
  [265].
- **Documented use.** The K3 Qwen3-VL MoE notes used it to find that 7.2 of
  80.8 ms per token were gaps between parallel regions. Moving the glue ops into
  the kernels' parallel loops took decode from 12.5 to 13.1 tok/s [267].
- **Gaps.** Output is aggregated only: there is no timeline and no per-token
  phase split (per-token figures come from differencing two runs of different
  length [265]). There is no mapping from region function back to
  graph op or MLIR location, and nothing is recorded on the default libomp path.

#### 1.3 Runtime and CLI phase timing

- `printStats` prints `[Prefill] <s>s  [Decode] <tok/s> tokens/s (<n> tokens)` to
  stderr, plus `[Total time]` in verbose mode. The times come from
  `std::chrono::high_resolution_clock` around `session.prefill()` and the decode
  loop [268]. `buddy-cli --no-stats` suppresses the line, and
  `--stream-jsonl` emits token events (`event`, `phase`, `iteration`, `text`,
  `stopped`) that carry no timestamps [269, 268].
- The `runServingGeneration` library API defines `prefillMs`, `decodeMs` and
  `tokensPerSecond`. The docs state that these exclude reset, codec, validation
  and transport callbacks and "are not HTTP end-to-end throughput"
  [270].

#### 1.4 Benchmarks and performance methodology

- **LinalgBench** AOT-compiles one Linalg kernel per file through the VIR path and
  times a loop of calls (`LINALG_BENCH_ITERS`). Results go to
  `build/benchmarks/LinalgBench/results/linalg_bench.csv` with columns `mode,name,file,status,compile_s,run_s,stdout,stderr`
  [271, 272].
- **ModelBench** times one prefill and the average decode call of DeepSeek-R1
  (f32, fake weights) and writes `results.csv` [271].
- The repository's agent skill for performance work prescribes
  `perf record -F 4000 -g` with `perf report --no-children --sort sym`, A/B
  alternation (`scripts/ab_cli.py`), and upper-bound estimates. It notes that
  generated kernels appear under their own symbol names (e.g. `..omp_par` bodies)
  and that `__kmpc_barrier` samples mean idle threads [273]. The K3
  instruction microbenchmark generator times RVV instruction loops with
  `clock_gettime` [274].

#### 1.5 Items that look like profiling but are not

- `tests/Conversion/ame-gem5-profile.mlir` is a code-generation test. Here "gem5
  profile" names the `+xame-gem5` target feature, which has 4×4 tiles and 128-bit
  elements; it is not a performance profile [275]. The AME gem5 example
  runs a *functional* test in syscall-emulation mode with `RiscvAtomicSimpleCPU`
  [276].
- `buddy-opt` is built on `mlir::MlirOptMain` [106], so the upstream MLIR
  options (`-mlir-timing`, `-mlir-pass-statistics`, action tracing; see
  Part 1) are available for compile-time profiling. No Buddy doc mentions them.

### 2. Triton-RISCV (RuyiAI-Stack/triton-riscv)

#### 2.1 Compilation-time facilities

- **Pipeline.** Triton's frontend produces TTIR in process. `make_ttir` runs
  Triton's own `ir.pass_manager` with `pm.enable_debug()`. Everything after that
  runs as **subprocesses**: `triton-shared-opt`, `buddy-opt`, LLVM `opt`,
  `llc`/`buddy-llc` and `clang++` [277, 255].
- **Triton version.** Triton-RISCV does not vendor Triton. Its releases ship
  Triton wheels, e.g. `triton-3.9.0+git5d79c0bf` for x86_64 and riscv64
  [278]. The variables below were checked on upstream `main` and are
  also present at commit `5d79c0bf` [279].
- **Upstream Triton environment variables**, verified in the Triton source:
  - `MLIR_ENABLE_TIMING` calls `PassManager::enableTiming()` inside
    `pass_manager.run` [280].
  - `LLVM_ENABLE_TIMING` sets `llvm::TimePassesIsEnabled` and
    `TimePassesPerRun` in the in-process LLVM optimizer [281].
  - `MLIR_ENABLE_DUMP[=kernel]` and `MLIR_DUMP_PATH` print IR before/after each
    pass [280, 282].
  - `TRITON_KERNEL_DUMP` with `TRITON_DUMP_DIR`, `TRITON_REPRODUCER_PATH` and
    `MLIR_ENABLE_DIAGNOSTICS` are documented in the README [282, 283].
- **Effect in Triton-RISCV.**
  - `MLIR_ENABLE_TIMING` and `MLIR_ENABLE_DUMP` cover only the `make_ttir` stage,
    because only that stage uses Triton's in-process pass manager.
  - `LLVM_ENABLE_TIMING` does not apply, because LLVM optimization runs as an
    external `opt -O3`.
  - `backend/compiler.py` passes no timing flags to its subprocesses (no
    occurrence of `timing`, `time-passes` or `time-trace`).
  - The backend has its own `TRITON_SHARED_DUMP_PATH` IR dump and a sanitizer
    option (`TRITON_SHARED_SANITIZER_TYPE`; `docs/04-Debug.md`) [277, 284].

#### 2.2 Runtime facilities

- **Launch hooks.** The generated C launcher calls Triton's
  `knobs.runtime.launch_enter_hook` / `launch_exit_hook` when they are set. The
  fast path is bypassed whenever hooks or `pre_run_hooks` exist [285].
  Proton's hook manager registers on exactly these hooks [15]. However, Proton ships only `cupti`, `rocprofiler`,
  `roctracer` and GPU `instrumentation` backends, so on a CPU backend there is
  nothing to consume the hooks. A CPU/RISC-V backend would have to be registered
  through Proton's third-party backend interface (`add_proton_backend`,
  `registerProtonBackend`) [13, 19].
- **Benchmarks.** `python/performance/run_all.py` runs every
  `test_performance_*.py` case. Each case is checked against PyTorch and then
  timed for `torch`, `triton-riscv` and, optionally, `torch+buddy-mlir` (through
  `torch.compile`). The defaults are 5 warmup and 20 measured repeats, with
  `time.perf_counter` (wall) and `time.process_time` (CPU) timers. Output is a
  console table plus `artifacts/performance/triton_riscv_bench.csv`. The doc
  warns that host or QEMU numbers "are not final RISC-V hardware performance
  numbers" [286].
- **Bare-metal FPGA diagnostics.** `examples/BOSCAMEFPGA` holds per-model
  scripts, e.g. `conv_profile/collect_profile.py`, which "Summarize board phase
  measurements". It also holds a mailbox/UART op-trace header
  (`vit-base-patch16-224/tools/model_op_trace.h`) for the BOSCAME FPGA board
  [287]. These are model-specific, not a reusable profiler.
- `python/examples/flaggems/trace.py` implements the `torch.trace` *operator*. It
  is not tracing.

#### 2.3 Gaps relevant to a profiling design

- There is no timeline of kernel launches and no per-kernel aggregation in the
  runtime. The only timing is the benchmark harness's wall clock.
- Compile time can be attributed per pass only for TTIR. Time in the
  subprocesses (`triton-shared-opt`, `buddy-opt`, `opt`, `llc`) is invisible
  unless the flags are added by hand.
- Nothing links a Triton kernel name to the samples of its object code in
  `perf` beyond the ELF symbol itself, and nothing links it to the PyTorch
  operator that launched it.

### 3. Cross-cutting observations

1. Buddy already has a compiler-level observation-point abstraction,
   `buddy_trace`, with hierarchical ids. It is the natural anchor for
   operator → kernel correlation. What is missing is a production runtime
   backend, a time-base convention and an export path.
2. Both projects measure only wall clock or the cycle CSR. Neither uses
   `perf_event_open`, so neither gets RISC-V PMU counters, sampling or OS context.
3. Neither project emits a standard trace format directly. The only Chrome-JSON
   producer is an off-branch script in buddy-examples.
4. A close precedent exists outside both projects. SpacemiT's spine-triton (a
   Triton CPU backend for RISC-V) has a CPU Proton path:
   - in-kernel `pl.enter_scope` scopes;
   - `perf_event` cycle/instruction counts around `proton.scope`;
   - launcher-level kernel capture under `PROTON_KERNEL_CAPTURE=1`;
   - Chrome or Hatchet output.

   See Part 2 §5.3
   [250].
5. Five open pull requests in buddy-mlir add timers of their own. None was
   merged as of 2026-11-30.
   - [#388](https://github.com/buddy-compiler/buddy-mlir/pull/388): a `trace`
     dialect (`time_start`, `time_end`) lowered to `rtclock` calls. Main has
     since added `buddy_trace` in the same `Dialect/Trace` directory.
   - [#648](https://github.com/buddy-compiler/buddy-mlir/pull/648) and
     [#657](https://github.com/buddy-compiler/buddy-mlir/pull/657): per-op
     prefill and decode timing of a transformer block and of the first
     DeepSeek-R1 decoder layer. `rtclock` and `record_timing` calls are
     written into a copy of the generated MLIR.
   - [#665](https://github.com/buddy-compiler/buddy-mlir/pull/665) (draft):
     `DynamoCompiler(enable_profile=True)` adds the same probes around every
     graph node and prints a per-operator table.
   - [#781](https://github.com/buddy-compiler/buddy-mlir/pull/781): an
     `rvprof` dialect (`region_begin`, `region_end`), an instrumentation pass
     and a C runtime that reads `rdcycle`. On Linux 6.6+ that instruction
     traps in user space unless perf has enabled it (Part 2).

## Part 4: Comparison matrix

These are documented capabilities, not measurements. Numbers in brackets refer
to Part 5 (references). For "Usable on RISC-V Linux today?", **yes** means the tool
runs on riscv64 Linux with its core function. **Partial** means part of it runs,
or it runs only off-target (e.g. analysis of traces produced elsewhere). **No**
means it cannot be used there. The column reflects source or documentation
evidence; it is not a hands-on test.

| Tool | Primary layer / granularity | Collection mechanism | Trace / data format | Viewer / analysis | Extensibility (custom events / new HW backend) | HW / OS dependency | Open source / license | Documented overhead | Usable on RISC-V Linux today? |
|---|---|---|---|---|---|---|---|---|---|
| PyTorch Profiler / Kineto | Python, framework op, runtime API, device kernel; per-op CPU PMU counts | RecordFunction callbacks + vendor activity APIs; `perf_event_open` counters [2, 8] | Chrome JSON (`External id`, `ac2g` flows) [9] | Perfetto/Chrome UI, TensorBoard, HTA | `record_function`; PrivateUse1 + Kineto activity-profiler plugin [10] | CUPTI/ROCm/XPU for device data; CPU-only build exists [6] | Yes, BSD-style [4] | Not quantified; shapes/stacks add overhead [1] | Partial: CPU-only Kineto build gives op timelines + `perf_event` op counters [6, 8]; no device/kernel activity for Buddy/Triton code without a plugin |
| Triton Proton | Python scope, Triton kernel, GPU instruction / intra-kernel scope | CUPTI / rocprofiler-sdk callbacks, PC sampling, compiler-inserted clock reads [13] | Hatchet JSON/MsgPack, Chrome trace [18] | `proton-viewer`, Perfetto | Scopes, launch hooks; third-party backend registration [19] | NVIDIA or AMD GPU | Yes, MIT | Not quantified; PC sampling "significant" [13] | No (no CPU backend) |
| NVIDIA Nsight Systems | System timeline: OS, CPU samples, CUDA API, kernels, NVTX | CUPTI tracing, interposition, Linux perf sampling, GPU metric sampler [23] | `.nsys-rep`; export SQLite/Arrow/Parquet/HDF5/JSONL | nsys GUI, `stats`, `analyze`, recipes | NVTX, NsysDK plugins [33] | NVIDIA GPU; x86_64/Arm/QNX hosts | No (proprietary) | Not quantified globally [35] | No (not a listed target) |
| NVIDIA Nsight Compute | GPU kernel; HW counters; SASS instruction | Counter collection with kernel/app/range replay, SASS patching [46] | `.ncu-rep(z)` (binary + protobuf) | ncu-ui, `ncu_report` Python | Section files, Python rules | NVIDIA Turing+ GPU; admin counters by default | No (proprietary) | HW metrics "very low"; replay serializes [45] | No |
| NVIDIA CUPTI | API call, kernel/memcpy record, PC sample, PM sample | Activity buffers, callbacks, PC/PM sampling [59] | In-memory C records; `correlationId` | none (library) | External correlation, NVTX | NVIDIA GPU + CUDA | No (headers/samples only) | "can vary significantly" [66] | No |
| Tracy | Frame, zone, lock, alloc, GPU zone, sampled stack, IPC/miss stats | Manual instrumentation; Linux `perf_event` sampling [70] | `.tracy` (compressed binary); CSV export | Tracy GUI (live/remote), Python/MCP | C/C++/Lua/Python/Fortran API; per-API GPU contexts | HW timer on x86/ARM, fallback timer otherwise | Yes, BSD-3 [72] | 2.25 ns per zone (manual benchmark) [70] | Partial: not a listed platform; `clock_gettime` fallback timer, arch-generic perf sampling, no RISC-V disassembly [236] |
| Perfetto | System + app timeline: ftrace, counters, track events, perf samples | Service/producer model; SDK instrumentation; ftrace; `perf_event_open` [73, 79] | Protobuf `.pftrace`; imports Chrome JSON, perf text, pprof … [81] | Perfetto UI, Trace Processor (SQL, Python) | Custom data sources, track events, PerfettoSQL [76] | Linux/Android/Chrome; root or relaxed perf for system data | Yes, Apache-2.0 [83] | Not quantified [78] | Partial: UI/Trace Processor usable off-board; riscv64 build support in source but no official binaries/CI [240] |
| Linux perf | Process/thread/function/instruction; HW/SW events, tracepoints | `perf_event_open` counting, overflow sampling, probes, AUX trace [84] | `perf.data`; `perf script` text; JSON/CTF convert [90] | `perf report/annotate`, Perfetto, FlameGraph | Vendor JSON events, uprobes/USDT, jitdump [88] | Kernel PMU driver; `perf_event_paranoid` [91] | Yes, GPL-2.0 | Not quantified (rate/call-graph dependent) | Yes, with limits: HW-event sampling needs Sscofpmf (X100 yes, X60 no for `cycles`); no SpacemiT event JSON upstream [184] |
| FlameGraph | Aggregated call stacks | Post-processing of sampled stacks [86] | Folded stacks → SVG | Browser | `stackcollapse-*` converters for many profilers | None (Perl) | Yes, CDDL-1.0 [92] | n/a (offline) | Yes (offline tool) |
| MLIR pass timing / statistics / action tracing | Pass, analysis, action/pattern | PassInstrumentation, TimingManager, action observers [93, 96] | Text/JSON aggregate; Chrome JSON (`--profile-actions-to`) [100, 103] | Text, Perfetto | Custom instrumentations, TimingManager, observers | Host-independent | Yes, Apache-2.0 w/ LLVM exc. | Not quantified | Yes (compile time, any host) |
| LLVM `-time-passes` / `-time-trace` | LLVM pass, front-end phase | Timers, TimeTraceScope [97, 98] | Text; Chrome JSON | Perfetto/Chrome/speedscope | `TimeTraceScope` anywhere | Host-independent | Yes, Apache-2.0 w/ LLVM exc. | Not quantified (granularity filter, 500 µs default in `llc`) [104] | Yes (compile time) |
| LLVM XRay | Function entry/exit of the generated program | Patchable instrumentation sleds + runtime [99] | XRay basic/FDR binary logs; convert to Chrome trace / flame | `llvm-xray` tools, Chrome/Perfetto | Custom event / typed event hooks (`-fxray-instrumentation-bundle`) [99] | Arch-specific trampolines | Yes, Apache-2.0 w/ LLVM exc. | Not quantified | Partial (riscv64 support landed Dec 2024 [108]; not in docs' platform list) |
| AMD rocprofiler-sdk / rocprofv3 | HIP/HSA API, kernel dispatch, memory ops; GPU counters, PC samples, thread trace | Runtime registration (`rocprofiler_configure`), callbacks/buffers, counter replay [113] | rocpd SQLite; convert to CSV/JSON/pftrace/OTF2 [116] | Perfetto, rocpd tools | Tool libraries, ROCTx markers | AMD GPU + ROCm, Linux | Yes, MIT | Not quantified | No |
| AMD rocprofiler-systems | Process/thread, function, CPU samples + GPU activity; causal profiling | Dyninst binary instrumentation, sampling, PAPI [117] | Perfetto `.pftrace`, timemory JSON | Perfetto UI | Not documented in sources checked | Linux; ROCm for GPU parts | Yes, MIT | Not quantified | No (riscv64 not documented) |
| AMD rocprofiler-compute | GPU kernel counters, roofline, SOL | Counter replay + micro-benchmarks on rocprofiler-sdk [120] | Not documented in sources checked | Not documented in sources checked | Not documented in sources checked | AMD Instinct GPU | Yes, MIT | Serializes dispatches | No |
| OpenXLA XProf | Framework step, HLO op, device kernel, memory | TSL `ProfilerInterface` collectors (host, CUPTI, ROCm, TPU) [123] | XSpace/XPlane protobuf (`.xplane.pb`) | XProf / TensorBoard (trace viewer, op profile, roofline) | `TraceAnnotation`; PJRT `PLUGIN_Profiler_Api` [124] | TPU/GPU focus | Yes, Apache-2.0 | Not quantified | No (no riscv64 wheels) [127] |
| IREE (Tracy + `.ireeprof`) | Compiler pass, runtime call, HAL dispatch (with source loc), device queue events | Tracy macros; MLIR pass instrumentation; HAL profiling sink; dispatch instrumentation [130] | `.tracy`; `.ireeprof` → JSONL / Perfetto | Tracy GUI, `iree-profile`, Perfetto | Pluggable tracing provider header; HAL drivers implement profiling | Per driver (CPU local HAL implemented; CUDA/HIP unimplemented) | Yes, Apache-2.0 w/ LLVM exc. | Not quantified | Partial (riscv64 cross-build documented; Tracy fallback timer; no Tracy-on-riscv doc) |
| PyTorch HTA | Rank/stream/kernel aggregates | Offline analysis of Kineto JSON [144] | Pandas DataFrames; augmented Chrome JSON | Jupyter/plots | Edit name patterns; no device plugin | Any host; assumes CUDA-like events | Yes, MIT | n/a (offline) | Partial (runs, but CPU-only traces yield little) |
| Intel VTune + ITT | Function/instruction, HW events, ITT tasks/frames | HW event sampling (driver or perf), ITT/JIT APIs [150] | Proprietary (closed tool) | VTune GUI/CLI | ITT API, JIT API | Genuine Intel CPU for HW sampling | VTune closed; ittapi BSD-3/GPL-2.0 | Not quantified | No (`ITT_ARCH_UNSUPPORTED`) [155] |
| uftrace | Function entry/exit (+args), library calls, kernel funcs | `-pg`/`-finstrument-functions`/patchable entry, dynamic patching, PLT hooks [156] | uftrace data dir; Chrome JSON, flame graph export | `replay/report/graph/tui`, Perfetto | Scripts (Python/Lua), SDT | Linux | Yes, GPL-2.0 | Per-call `mcount` cost, not quantified | Yes (riscv64 since v0.15; dynamic tracing v0.20) [159] |
| bpftrace / BCC (eBPF) | Kernel + user probes, sampled stacks | kprobes/uprobes/USDT/tracepoints, software-clock sampling [160] | In-kernel maps → text/histograms | CLI, FlameGraph | Scripts, USDT | Kernel ≥ 6.1 with BPF JIT, kprobes, uprobes | Yes, Apache-2.0 | Not quantified | Yes in principle (riscv64 JIT + arch support); vendor kernel config unchecked |
| PyTorch PrivateUse1 profiler plugin | Device runtime/kernel activities of an out-of-tree backend | Kineto `IActivityProfiler` + `REGISTER_PRIVATEUSE1_PROFILER` [170] | Kineto Chrome JSON | As PyTorch Profiler | The plugin *is* the extension point | PyTorch ≥ 2.12 with Kineto | Yes, BSD-style | Backend-dependent | Partial (arch-neutral C++; no riscv64 PyPI wheels) [176] |
| Buddy `buddy_trace` (existing) | Buddy-graph node → linalg/accelerator op regions | Compiler-inserted runtime calls; cycle CSR reads [260] | Per-region text; off-branch Chrome-JSON converter [264] | Perfetto UI (via converter) | New dialect lowering / runtime hooks | `rdcycle`/`rdtsc`; bare metal or Linux | Yes, Apache-2.0 | Not quantified; unbuffered file I/O per region [263] | Partial (`rdcycle` traps under default `perf_user_access=1`) [91] |
| Buddy thread-pool profiler (existing) | Parallel region, barrier waits, serial gaps | Runtime timing in custom OpenMP pool [266] | Text table on stderr | none | n/a | Linux, `thread_pool: true` models | Yes, Apache-2.0 | < 1% of a K3 decode step (documented) [265] | Yes |

## Part 5: References

Numbered in order of first citation across Part 1, Part 2,
Part 3 and Part 4. All URLs were accessed on
2026-11-25. Source-code links are pinned to a commit where the content is
version-sensitive. Otherwise they point at the default branch as of that date.

1. PyTorch 2.15 documentation, torch.profiler. <https://docs.pytorch.org/docs/2.15/profiler.html>
2. PyTorch, torch/csrc/autograd/profiler_kineto.cpp (RecordFunction global/TLS callbacks). <https://github.com/pytorch/pytorch/blob/3f710651b00cecb920508fbf230bab450d2355db/torch/csrc/autograd/profiler_kineto.cpp>
3. libkineto README ("How Libkineto works"). <https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/README.md>
4. Kineto README (development frozen; BSD license). <https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/README.md>
5. pytorch/kineto issue #1571, "Timeline for upstreaming Kineto into PyTorch" (2026-09-21). <https://github.com/pytorch/kineto/issues/1571>
6. PyTorch, cmake/Dependencies.cmake (KINETO_BACKEND cuda/rocm/xpu/cpu; KINETO_SOURCE_DIR). <https://github.com/pytorch/pytorch/blob/3f710651b00cecb920508fbf230bab450d2355db/cmake/Dependencies.cmake>
7. PyTorch, torch/csrc/profiler/collection.cpp and orchestration/observer.h (ExperimentalConfig.performance_events). <https://github.com/pytorch/pytorch/blob/3f710651b00cecb920508fbf230bab450d2355db/torch/csrc/profiler/collection.cpp>
8. PyTorch, torch/csrc/profiler/perf.cpp / perf.h (perf_event_open-based per-op CPU counters). <https://github.com/pytorch/pytorch/blob/3f710651b00cecb920508fbf230bab450d2355db/torch/csrc/profiler/perf.cpp>
9. libkineto, src/output_json.cpp (ChromeTraceLogger: "External id", flow "ac2g"/"fwdbwd"). <https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/output_json.cpp>
10. PyTorch documentation, Accelerator integration: Profiler. <https://docs.pytorch.org/docs/main/accelerator/profiler.html>
11. Triton Proton README. <https://github.com/triton-lang/triton/blob/24667335dc5a6e0a0f94c68834d8e6cf5b0455dd/third_party/proton/README.md>
12. Triton Proton docs, python-api.md. <https://github.com/triton-lang/triton/blob/24667335dc5a6e0a0f94c68834d8e6cf5b0455dd/third_party/proton/docs/python-api.md>
13. Triton Proton docs, backends-and-modes.md. <https://github.com/triton-lang/triton/blob/24667335dc5a6e0a0f94c68834d8e6cf5b0455dd/third_party/proton/docs/backends-and-modes.md>
14. Triton Proton MLIR dialects (Proton, ProtonGPU). <https://github.com/triton-lang/triton/tree/24667335dc5a6e0a0f94c68834d8e6cf5b0455dd/third_party/proton/Dialect>
15. Triton Proton, proton/hooks/hook.py (HookManager registers knobs.runtime.launch_enter_hook/launch_exit_hook). <https://github.com/triton-lang/triton/blob/24667335dc5a6e0a0f94c68834d8e6cf5b0455dd/third_party/proton/proton/hooks/hook.py>
16. Triton Proton docs, intra-kernel.md. <https://github.com/triton-lang/triton/blob/24667335dc5a6e0a0f94c68834d8e6cf5b0455dd/third_party/proton/docs/intra-kernel.md>
17. Triton Proton docs, cli-and-viewer.md. <https://github.com/triton-lang/triton/blob/24667335dc5a6e0a0f94c68834d8e6cf5b0455dd/third_party/proton/docs/cli-and-viewer.md>
18. Triton Proton C++ sources (csrc/: Profiler/Cupti, RocprofSDK, Instrumentation; Data/Dump: Hatchet, HatchetMsgPack, ChromeTrace). <https://github.com/triton-lang/triton/tree/24667335dc5a6e0a0f94c68834d8e6cf5b0455dd/third_party/proton/csrc>
19. Triton Proton docs, advanced.md (knobs, third-party backends). <https://github.com/triton-lang/triton/blob/24667335dc5a6e0a0f94c68834d8e6cf5b0455dd/third_party/proton/docs/advanced.md>
20. NVIDIA Nsight Systems Installation Guide, section "overview". <https://docs.nvidia.com/nsight-systems/InstallationGuide/index.html#overview>
21. NVIDIA Nsight Systems User Guide, section "installing-the-cli-on-your-target". <https://docs.nvidia.com/nsight-systems/UserGuide/index.html#installing-the-cli-on-your-target>
22. NVIDIA Nsight Systems User Guide, section "cli-command-switches". <https://docs.nvidia.com/nsight-systems/UserGuide/index.html#cli-command-switches>
23. NVIDIA Nsight Systems User Guide, section "cli-profile-command-switch-options". <https://docs.nvidia.com/nsight-systems/UserGuide/index.html#cli-profile-command-switch-options>
24. NVIDIA Nsight Systems User Guide, section "profiling-applications-that-use-cupti". <https://docs.nvidia.com/nsight-systems/UserGuide/index.html#profiling-applications-that-use-cupti>
25. NVIDIA Nsight Systems User Guide, section "pytorch-profiling". <https://docs.nvidia.com/nsight-systems/UserGuide/index.html#pytorch-profiling>
26. NVIDIA Nsight Systems User Guide, section "gpu-metrics". <https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics>
27. NVIDIA Nsight Systems User Guide, section "system-requirements". <https://docs.nvidia.com/nsight-systems/UserGuide/index.html#system-requirements>
28. NVIDIA Nsight Systems Analysis Guide, section "available-export-formats". <https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html#available-export-formats>
29. NVIDIA Nsight Systems User Guide, section "cli-export-command-switch-options". <https://docs.nvidia.com/nsight-systems/UserGuide/index.html#cli-export-command-switch-options>
30. NVIDIA Nsight Systems Analysis Guide, section "sqlite-schema-reference". <https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html#sqlite-schema-reference>
31. NVIDIA Nsight Systems User Guide, section "time-synchronization". <https://docs.nvidia.com/nsight-systems/UserGuide/index.html#time-synchronization>
32. NVIDIA NVTX repository. <https://github.com/NVIDIA/NVTX>
33. NVIDIA Nsight Systems User Guide, section "nsight-systems-plugins". <https://docs.nvidia.com/nsight-systems/UserGuide/index.html#nsight-systems-plugins>
34. NVIDIA Nsight Systems Analysis Guide, section "tutorial-create-a-user-defined-recipe". <https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html#tutorial-create-a-user-defined-recipe>
35. NVIDIA Nsight Systems User Guide, section "unified-memory-cpu-page-faults". <https://docs.nvidia.com/nsight-systems/UserGuide/index.html#unified-memory-cpu-page-faults>
36. NVIDIA Nsight Systems User Guide, section "gpu-metrics-limitations". <https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics-limitations>
37. NVIDIA Nsight Systems Installation Guide, section "supported-platforms". <https://docs.nvidia.com/nsight-systems/InstallationGuide/index.html#supported-platforms>
38. NVIDIA Nsight Systems, Copyright and Licenses. <https://docs.nvidia.com/nsight-systems/CopyrightAndLicenses/index.html>
39. NVIDIA Nsight Compute Kernel Profiling Guide, section "profiling-applications". <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#profiling-applications>
40. NVIDIA Nsight Compute Kernel Profiling Guide, section "sections-and-rules". <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#sections-and-rules>
41. NVIDIA Nsight Compute Customization Guide, section "rule-system". <https://docs.nvidia.com/nsight-compute/CustomizationGuide/index.html#rule-system>
42. NVIDIA Nsight Compute UI documentation, section "source-page". <https://docs.nvidia.com/nsight-compute/NsightCompute/index.html#source-page>
43. NVIDIA Nsight Compute Kernel Profiling Guide, section "metrics-structure". <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#metrics-structure>
44. NVIDIA Nsight Compute Kernel Profiling Guide, section "warp-sampling". <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#warp-sampling>
45. NVIDIA Nsight Compute Kernel Profiling Guide, section "overhead". <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#overhead>
46. NVIDIA Nsight Compute Kernel Profiling Guide, section "replay". <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#replay>
47. NVIDIA Nsight Compute Kernel Profiling Guide, section "serialization". <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#serialization>
48. NVIDIA Nsight Compute Kernel Profiling Guide, section "cache-control". <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#cache-control>
49. NVIDIA Nsight Compute Release Notes, section "updates-in-2026-1". <https://docs.nvidia.com/nsight-compute/ReleaseNotes/index.html#updates-in-2026-1>
50. NVIDIA Nsight Compute Customization Guide, section "report-file-format". <https://docs.nvidia.com/nsight-compute/CustomizationGuide/index.html#report-file-format>
51. NVIDIA Nsight Compute Python Report Interface, section "introduction". <https://docs.nvidia.com/nsight-compute/PythonReportInterface/index.html#introduction>
52. NVIDIA Nsight Compute Customization Guide, section "section-files". <https://docs.nvidia.com/nsight-compute/CustomizationGuide/index.html#section-files>
53. NVIDIA Nsight Compute CLI documentation, section "profile". <https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#profile>
54. NVIDIA Nsight Compute Kernel Profiling Guide, section "workload-durations". <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#workload-durations>
55. NVIDIA, ERR_NVGPUCTRPERM: permission issue with performance counters. <https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters>
56. NVIDIA Nsight Compute Release Notes, section "platform-support". <https://docs.nvidia.com/nsight-compute/ReleaseNotes/index.html#platform-support>
57. NVIDIA Nsight Compute, Copyright and Licenses. <https://docs.nvidia.com/nsight-compute/CopyrightAndLicenses/index.html>
58. NVIDIA CUPTI documentation, overview. <https://docs.nvidia.com/cupti/index.html>
59. NVIDIA CUPTI documentation, main guide, section "buffer-management-and-callbacks". <https://docs.nvidia.com/cupti/main/main.html#buffer-management-and-callbacks>
60. NVIDIA CUPTI documentation, main guide, section "correlation-id-mechanism". <https://docs.nvidia.com/cupti/main/main.html#correlation-id-mechanism>
61. NVIDIA CUPTI documentation, main guide, section "external-correlation". <https://docs.nvidia.com/cupti/main/main.html#external-correlation>
62. NVIDIA CUPTI API reference. <https://docs.nvidia.com/cupti/api/group__CUPTI__ACTIVITY__API.html#_CPPv438cuptiActivityRegisterTimestampCallback27CUpti_TimestampCallbackFunc>
63. NVIDIA CUPTI documentation, main guide, section "cupti-callback-api". <https://docs.nvidia.com/cupti/main/main.html#cupti-callback-api>
64. NVIDIA CUPTI release notes, section "updates-in-cuda-13-0". <https://docs.nvidia.com/cupti/release-notes/release-notes.html#updates-in-cuda-13-0>
65. NVIDIA CUPTI documentation, main guide, section "multiple-subscribers". <https://docs.nvidia.com/cupti/main/main.html#multiple-subscribers>
66. NVIDIA CUPTI documentation, main guide, section "cupti-overhead". <https://docs.nvidia.com/cupti/main/main.html#cupti-overhead>
67. NVIDIA CUPTI documentation, main guide, section "memory-overhead". <https://docs.nvidia.com/cupti/main/main.html#memory-overhead>
68. OpenXLA XLA source, xla/backends/profiler/gpu (CUPTI collector). <https://github.com/openxla/xla/tree/main/xla/backends/profiler/gpu>
69. NVIDIA CUPTI, Copyright and Licenses. <https://docs.nvidia.com/cupti/copyright-and-licenses/index.html>
70. Tracy manual (manual/tracy.tex; PDF at github.com/wolfpld/tracy/releases/latest/download/tracy.pdf). <https://github.com/wolfpld/tracy/blob/master/manual/tracy.tex>
71. Tracy repository README (v0.15.0 released 2026-11-05). <https://github.com/wolfpld/tracy>
72. Tracy LICENSE (3-clause BSD). <https://github.com/wolfpld/tracy/blob/master/LICENSE>
73. Perfetto docs, concepts/service-model.md (perfetto.dev/docs/concepts/service-model). <https://github.com/google/perfetto/blob/main/docs/concepts/service-model.md>
74. Perfetto docs, getting-started/linux-cookbook.md (tracebox). <https://github.com/google/perfetto/blob/main/docs/getting-started/linux-cookbook.md>
75. Perfetto source, src/profiling/perf/ (traced_perf, the linux.perf data source). <https://github.com/google/perfetto/tree/main/src/profiling/perf>
76. Perfetto docs, instrumentation/tracing-sdk.md. <https://github.com/google/perfetto/blob/main/docs/instrumentation/tracing-sdk.md>
77. Perfetto docs, analysis/trace-processor.md. <https://github.com/google/perfetto/blob/main/docs/analysis/trace-processor.md>
78. Perfetto docs, instrumentation/track-events.md. <https://github.com/google/perfetto/blob/main/docs/instrumentation/track-events.md>
79. Perfetto docs, getting-started/cpu-profiling.md (linux.perf data source). <https://github.com/google/perfetto/blob/main/docs/getting-started/cpu-profiling.md>
80. Perfetto docs, concepts/clock-sync.md. <https://github.com/google/perfetto/blob/main/docs/concepts/clock-sync.md>
81. Perfetto docs, getting-started/other-formats.md (Chrome JSON, perf script, pprof, Fuchsia, collapsed stacks). <https://github.com/google/perfetto/blob/main/docs/getting-started/other-formats.md>
82. Perfetto source, src/trace_processor/importers/perf/ (perf.data importer). <https://github.com/google/perfetto/tree/main/src/trace_processor/importers/perf>
83. Perfetto LICENSE (Apache-2.0). <https://github.com/google/perfetto/blob/main/LICENSE>
84. perf_event_open(2) manual page. <https://man7.org/linux/man-pages/man2/perf_event_open.2.html>
85. perf wiki (tutorial, event multiplexing). <https://perfwiki.github.io/main/>
86. FlameGraph repository README (stackcollapse-*.pl, flamegraph.pl). <https://github.com/brendangregg/FlameGraph>
87. Linux perf, tools/perf/Documentation/perf-record.txt. <https://github.com/torvalds/linux/blob/master/tools/perf/Documentation/perf-record.txt>
88. Linux perf, tools/perf/Documentation/jitdump-specification.txt. <https://github.com/torvalds/linux/blob/master/tools/perf/Documentation/jitdump-specification.txt>
89. llvm-project, mlir/include/mlir/ExecutionEngine/ExecutionEngine.h (enablePerfNotificationListener). <https://github.com/llvm/llvm-project/blob/dba9696403023e4712a4339d2975a144250c28ab/mlir/include/mlir/ExecutionEngine/ExecutionEngine.h>
90. Linux perf, tools/perf/Documentation/perf-data.txt (perf data convert --to-json/--to-ctf). <https://github.com/torvalds/linux/blob/master/tools/perf/Documentation/perf-data.txt>
91. Linux kernel, Documentation/admin-guide/sysctl/kernel.rst (perf_event_paranoid, perf_user_access). <https://github.com/torvalds/linux/blob/master/Documentation/admin-guide/sysctl/kernel.rst>
92. FlameGraph, flamegraph.pl header (CDDL-1.0). <https://github.com/brendangregg/FlameGraph/blob/master/flamegraph.pl>
93. llvm-project, mlir/include/mlir/Pass/PassInstrumentation.h. <https://github.com/llvm/llvm-project/blob/dba9696403023e4712a4339d2975a144250c28ab/mlir/include/mlir/Pass/PassInstrumentation.h>
94. MLIR documentation, Pass Infrastructure (Pass Statistics, Pass Instrumentation, Pass Timing). <https://mlir.llvm.org/docs/PassManagement/>
95. llvm-project, mlir/include/mlir/Support/Timing.h (TimingManager, TimingScope, DefaultTimingManager). <https://github.com/llvm/llvm-project/blob/dba9696403023e4712a4339d2975a144250c28ab/mlir/include/mlir/Support/Timing.h>
96. MLIR documentation, Action: Tracing and Debugging MLIR-based Compilers (mlir/docs/ActionTracing.md). <https://mlir.llvm.org/docs/ActionTracing/>
97. llvm-project, llvm/lib/IR/PassTimingInfo.cpp (-time-passes, -time-passes-per-run). <https://github.com/llvm/llvm-project/blob/dba9696403023e4712a4339d2975a144250c28ab/llvm/lib/IR/PassTimingInfo.cpp>
98. llvm-project, llvm/include/llvm/Support/TimeProfiler.h (time-trace, Chrome trace). <https://github.com/llvm/llvm-project/blob/dba9696403023e4712a4339d2975a144250c28ab/llvm/include/llvm/Support/TimeProfiler.h>
99. LLVM documentation, XRay Instrumentation (llvm/docs/XRay.md). <https://llvm.org/docs/XRay.html>
100. llvm-project, mlir/lib/Support/Timing.cpp (-mlir-timing, -mlir-timing-display, -mlir-output-format=json). <https://github.com/llvm/llvm-project/blob/dba9696403023e4712a4339d2975a144250c28ab/mlir/lib/Support/Timing.cpp>
101. llvm-project, mlir/lib/Pass/PassManagerOptions.cpp (-mlir-pass-statistics[-display]). <https://github.com/llvm/llvm-project/blob/dba9696403023e4712a4339d2975a144250c28ab/mlir/lib/Pass/PassManagerOptions.cpp>
102. llvm-project, mlir/lib/Debug/CLOptionsSetup.cpp (--log-actions-to, --profile-actions-to, --log-mlir-actions-filter). <https://github.com/llvm/llvm-project/blob/dba9696403023e4712a4339d2975a144250c28ab/mlir/lib/Debug/CLOptionsSetup.cpp>
103. llvm-project, mlir/include/mlir/Debug/Observers/ActionProfiler.h (Chrome trace event format). <https://github.com/llvm/llvm-project/blob/dba9696403023e4712a4339d2975a144250c28ab/mlir/include/mlir/Debug/Observers/ActionProfiler.h>
104. llvm-project, llvm/tools/llc/llc.cpp and llvm/tools/opt/optdriver.cpp (-time-trace, -time-trace-granularity, -time-trace-file). <https://github.com/llvm/llvm-project/blob/dba9696403023e4712a4339d2975a144250c28ab/llvm/tools/llc/llc.cpp>
105. Clang command line reference (-ftime-trace, -ftime-trace-granularity). <https://clang.llvm.org/docs/ClangCommandLineReference.html>
106. buddy-mlir, tools/buddy-opt/buddy-opt.cpp (uses mlir::MlirOptMain). <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/tools/buddy-opt/buddy-opt.cpp>
107. llvm-project, mlir/include/mlir/Pass/Pass.h (PassExecutionAction). <https://github.com/llvm/llvm-project/blob/dba9696403023e4712a4339d2975a144250c28ab/mlir/include/mlir/Pass/Pass.h>
108. llvm-project commit "[XRay][RISCV] RISCV support for XRay (#117368)", 2024-12-11. <https://github.com/llvm/llvm-project/commit/ea76b2d8d83d6885bf5707832cbc4b7655e21b08>
109. llvm-project, clang/lib/Driver/XRayArgs.cpp (ELF targets incl. riscv32/riscv64). <https://github.com/llvm/llvm-project/blob/dba9696403023e4712a4339d2975a144250c28ab/clang/lib/Driver/XRayArgs.cpp>
110. llvm-project, compiler-rt/lib/xray (xray_riscv.cpp, xray_trampoline_riscv64.S). <https://github.com/llvm/llvm-project/tree/dba9696403023e4712a4339d2975a144250c28ab/compiler-rt/lib/xray>
111. GitHub ROCm/rocm-systems, projects. <https://github.com/ROCm/rocm-systems/tree/develop/projects>
112. GitHub ROCm/rocprofiler-sdk. <https://github.com/ROCm/rocprofiler-sdk>
113. GitHub ROCm/rocm-systems, projects/rocprofiler-sdk/source/docs/api-reference/tool_library.rst. <https://github.com/ROCm/rocm-systems/blob/develop/projects/rocprofiler-sdk/source/docs/api-reference/tool_library.rst>
114. GitHub ROCm/rocm-systems, projects/rocprofiler-sdk/source/docs/how-to/using-rocprofv3.rst. <https://github.com/ROCm/rocm-systems/blob/develop/projects/rocprofiler-sdk/source/docs/how-to/using-rocprofv3.rst>
115. GitHub ROCm/rocm-systems, projects/rocprofiler-sdk/README.md. <https://github.com/ROCm/rocm-systems/blob/develop/projects/rocprofiler-sdk/README.md>
116. GitHub ROCm/rocm-systems, projects/rocprofiler-sdk/source/docs/how-to/using-rocpd-output-format.rst. <https://github.com/ROCm/rocm-systems/blob/develop/projects/rocprofiler-sdk/source/docs/how-to/using-rocpd-output-format.rst>
117. GitHub ROCm/rocm-systems, projects/rocprofiler-systems/README.md. <https://github.com/ROCm/rocm-systems/blob/develop/projects/rocprofiler-systems/README.md>
118. GitHub ROCm/rocm-systems, projects/rocprofiler-systems/docs/how-to/performing-causal-profiling.rst. <https://github.com/ROCm/rocm-systems/blob/develop/projects/rocprofiler-systems/docs/how-to/performing-causal-profiling.rst>
119. GitHub ROCm/rocm-systems, projects/rocprofiler-systems/docs/install/build.rst. <https://github.com/ROCm/rocm-systems/blob/develop/projects/rocprofiler-systems/docs/install/build.rst>
120. GitHub ROCm/rocm-systems, projects/rocprofiler-compute/docs/what-is-rocprof-compute.rst. <https://github.com/ROCm/rocm-systems/blob/develop/projects/rocprofiler-compute/docs/what-is-rocprof-compute.rst>
121. GitHub openxla/xprof. <https://github.com/openxla/xprof>
122. GitHub openxla/xla, third_party/tsl/tsl/profiler/protobuf/xplane.proto. <https://github.com/openxla/xla/blob/main/third_party/tsl/tsl/profiler/protobuf/xplane.proto>
123. GitHub openxla/xla, third_party/tsl/tsl/profiler/lib/profiler_interface.h. <https://github.com/openxla/xla/blob/main/third_party/tsl/tsl/profiler/lib/profiler_interface.h>
124. GitHub openxla/xla, xla/pjrt/c/pjrt_c_api_profiler_extension.h. <https://github.com/openxla/xla/blob/main/xla/pjrt/c/pjrt_c_api_profiler_extension.h>
125. GitHub openxla/xprof, docs. <https://github.com/openxla/xprof/tree/master/docs>
126. GitHub openxla/xprof, docs/jax_profiling.md. <https://github.com/openxla/xprof/blob/master/docs/jax_profiling.md>
127. pypi.org/project/xprof/#files. <https://pypi.org/project/xprof/#files>
128. GitHub iree-org/iree, docs/website/docs/developers/performance/profiling.md. <https://github.com/iree-org/iree/blob/main/docs/website/docs/developers/performance/profiling.md>
129. GitHub iree-org/iree, CMakeLists.txt. <https://github.com/iree-org/iree/blob/main/CMakeLists.txt>
130. GitHub iree-org/iree, runtime/src/iree/base/tracing.h. <https://github.com/iree-org/iree/blob/main/runtime/src/iree/base/tracing.h>
131. GitHub iree-org/iree, runtime/src/iree/hal/local/executable_library_util.c. <https://github.com/iree-org/iree/blob/main/runtime/src/iree/hal/local/executable_library_util.c>
132. GitHub iree-org/iree, compiler/src/iree/compiler/Dialect/HAL/Target/TargetOptions.cpp. <https://github.com/iree-org/iree/blob/main/compiler/src/iree/compiler/Dialect/HAL/Target/TargetOptions.cpp>
133. GitHub iree-org/iree, runtime/src/iree/hal/utils/stream_tracing.h. <https://github.com/iree-org/iree/blob/main/runtime/src/iree/hal/utils/stream_tracing.h>
134. GitHub iree-org/iree, compiler/src/iree/compiler/Utils/TracingUtils.h. <https://github.com/iree-org/iree/blob/main/compiler/src/iree/compiler/Utils/TracingUtils.h>
135. GitHub iree-org/iree, docs/website/docs/developers/performance/profiling-with-tracy.md. <https://github.com/iree-org/iree/blob/main/docs/website/docs/developers/performance/profiling-with-tracy.md>
136. GitHub iree-org/iree, runtime/src/iree/hal/device.h. <https://github.com/iree-org/iree/blob/main/runtime/src/iree/hal/device.h>
137. GitHub iree-org/iree, runtime/src/iree/tooling/device_util.c. <https://github.com/iree-org/iree/blob/main/runtime/src/iree/tooling/device_util.c>
138. GitHub iree-org/iree, docs/website/docs/developers/performance/device-profiling.md. <https://github.com/iree-org/iree/blob/main/docs/website/docs/developers/performance/device-profiling.md>
139. GitHub iree-org/iree, runtime/src/iree/hal/local/profile.h. <https://github.com/iree-org/iree/blob/main/runtime/src/iree/hal/local/profile.h>
140. GitHub iree-org/iree, runtime/src/iree/hal/drivers/cuda/cuda_device.c. <https://github.com/iree-org/iree/blob/main/runtime/src/iree/hal/drivers/cuda/cuda_device.c>
141. GitHub iree-org/iree, compiler/src/iree/compiler/Dialect/HAL/Transforms/Passes.cpp. <https://github.com/iree-org/iree/blob/main/compiler/src/iree/compiler/Dialect/HAL/Transforms/Passes.cpp>
142. GitHub iree-org/iree, runtime/src/iree/tooling/instrument_util.c. <https://github.com/iree-org/iree/blob/main/runtime/src/iree/tooling/instrument_util.c>
143. GitHub iree-org/iree, docs/website/docs/building-from-source/riscv.md. <https://github.com/iree-org/iree/blob/main/docs/website/docs/building-from-source/riscv.md>
144. GitHub facebookresearch/HolisticTraceAnalysis, README.md. <https://github.com/facebookresearch/HolisticTraceAnalysis/blob/main/README.md>
145. GitHub facebookresearch/HolisticTraceAnalysis, hta/trace_analysis.py. <https://github.com/facebookresearch/HolisticTraceAnalysis/blob/main/hta/trace_analysis.py>
146. GitHub facebookresearch/HolisticTraceAnalysis, hta/analyzers/breakdown_analysis.py. <https://github.com/facebookresearch/HolisticTraceAnalysis/blob/main/hta/analyzers/breakdown_analysis.py>
147. GitHub facebookresearch/HolisticTraceAnalysis, hta/common/types.py. <https://github.com/facebookresearch/HolisticTraceAnalysis/blob/main/hta/common/types.py>
148. GitHub facebookresearch/HolisticTraceAnalysis, hta/analyzers/critical_path_analysis.py. <https://github.com/facebookresearch/HolisticTraceAnalysis/blob/main/hta/analyzers/critical_path_analysis.py>
149. GitHub intel/ittapi, README.md. <https://github.com/intel/ittapi/blob/master/README.md>
150. GitHub intel/ittapi, include/ittnotify.h. <https://github.com/intel/ittapi/blob/master/include/ittnotify.h>
151. GitHub intel/ittapi, include/jitprofiling.h. <https://github.com/intel/ittapi/blob/master/include/jitprofiling.h>
152. GitHub llvm/llvm-project, llvm/lib/ExecutionEngine/PerfJITEvents/PerfJITEventListener.cpp. <https://github.com/llvm/llvm-project/blob/main/llvm/lib/ExecutionEngine/PerfJITEvents/PerfJITEventListener.cpp>
153. Intel, VTune Profiler 2025.1 system requirements. <https://www.intel.com/content/www/us/en/developer/articles/system-requirements/vtune-profiler/2025-1.html>
154. Intel, VTune Profiler product page. <https://www.intel.com/content/www/us/en/developer/tools/oneapi/vtune-profiler.html>
155. GitHub intel/ittapi, src/ittnotify/ittnotify_config.h. <https://github.com/intel/ittapi/blob/master/src/ittnotify/ittnotify_config.h>
156. GitHub namhyung/uftrace, README.md. <https://github.com/namhyung/uftrace/blob/master/README.md>
157. GitHub namhyung/uftrace, doc/uftrace-dump.md. <https://github.com/namhyung/uftrace/blob/master/doc/uftrace-dump.md>
158. GitHub namhyung/uftrace, doc/uftrace-record.md. <https://github.com/namhyung/uftrace/blob/master/doc/uftrace-record.md>
159. uftrace releases (v0.15 riscv64 support; v0.20 riscv64 dynamic tracing). <https://github.com/namhyung/uftrace/releases>
160. GitHub bpftrace/bpftrace, README.md. <https://github.com/bpftrace/bpftrace/blob/master/README.md>
161. GitHub bpftrace/bpftrace, docs/tutorial_one_liners.md. <https://github.com/bpftrace/bpftrace/blob/master/docs/tutorial_one_liners.md>
162. GitHub bpftrace/bpftrace, src/attached_probe.cpp. <https://github.com/bpftrace/bpftrace/blob/master/src/attached_probe.cpp>
163. GitHub iovisor/bcc. <https://github.com/iovisor/bcc>
164. GitHub bpftrace/bpftrace, docs/dependency_support.md. <https://github.com/bpftrace/bpftrace/blob/master/docs/dependency_support.md>
165. GitHub torvalds/linux, arch/riscv/Kconfig. <https://github.com/torvalds/linux/blob/master/arch/riscv/Kconfig>
166. GitHub bpftrace/bpftrace, src/arch/riscv64.cpp. <https://github.com/bpftrace/bpftrace/blob/master/src/arch/riscv64.cpp>
167. qa.debian.org/madison.php. <https://qa.debian.org/madison.php?package=bpftrace&text=on&s=sid>
168. GitHub pytorch/pytorch, torch/csrc/profiler/stubs/base.h. <https://github.com/pytorch/pytorch/blob/main/torch/csrc/profiler/stubs/base.h>
169. GitHub pytorch/pytorch, torch/csrc/profiler/kineto/libkineto/include/IActivityProfiler.h. <https://github.com/pytorch/pytorch/blob/main/torch/csrc/profiler/kineto/libkineto/include/IActivityProfiler.h>
170. GitHub pytorch/pytorch, torch/csrc/profiler/standalone/privateuse1_profiler.h. <https://github.com/pytorch/pytorch/blob/main/torch/csrc/profiler/standalone/privateuse1_profiler.h>
171. GitHub pytorch/pytorch, torch/csrc/profiler/kineto/libkineto/include/ActivityType.h. <https://github.com/pytorch/pytorch/blob/main/torch/csrc/profiler/kineto/libkineto/include/ActivityType.h>
172. GitHub pytorch/pytorch, test/cpp_extensions/open_registration_extension/torch_openreg/csrc/profiler. <https://github.com/pytorch/pytorch/tree/main/test/cpp_extensions/open_registration_extension/torch_openreg/csrc/profiler>
173. GitHub pytorch/pytorch, torch/utils/backend_registration.py. <https://github.com/pytorch/pytorch/blob/main/torch/utils/backend_registration.py>
174. GitHub pytorch/pytorch, torch/csrc/profiler/kineto/libkineto/src/plugin/xpupti. <https://github.com/pytorch/pytorch/tree/main/torch/csrc/profiler/kineto/libkineto/src/plugin/xpupti>
175. GitHub Ascend/pytorch, torch_npu/csrc/profiler/npu_activity_profiler.cpp. <https://github.com/Ascend/pytorch/blob/master/torch_npu/csrc/profiler/npu_activity_profiler.cpp>
176. pypi.org/project/torch/#files. <https://pypi.org/project/torch/#files>
177. onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html. <https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html>
178. www.vi-hps.org/projects/score-p/. <https://www.vi-hps.org/projects/score-p/>
179. Linux mainline top-level Makefile (version v7.4-rc4 at access time). <https://github.com/torvalds/linux/blob/master/Makefile>
180. SpacemiT linux-6.18 vendor kernel (K3), branch k3-br-v1.0.y. <https://github.com/spacemit-com/linux-6.18>
181. RISC-V SBI specification, PMU extension (ext-pmu.adoc). <https://github.com/riscv-non-isa/riscv-sbi-doc/blob/master/src/ext-pmu.adoc>
182. RISC-V SBI specification releases. <https://github.com/riscv-non-isa/riscv-sbi-doc/releases>
183. OpenSBI docs, pmu_support.md (riscv,pmu DT node). <https://github.com/riscv-software-src/opensbi/blob/master/docs/pmu_support.md>
184. SpacemiT Bianbu documentation, "perf" guide (X60 and X100 PMU mapping). <https://github.com/spacemit-com/docs-bianbu/blob/main/en/development/perf.md>
185. GitHub riscv/riscv-isa-manual, src/unpriv/zicntr.adoc. <https://github.com/riscv/riscv-isa-manual/blob/main/src/unpriv/zicntr.adoc>
186. GitHub riscv/riscv-isa-manual, src/unpriv/zihpm.adoc. <https://github.com/riscv/riscv-isa-manual/blob/main/src/unpriv/zihpm.adoc>
187. GitHub riscv/riscv-isa-manual, src/priv/sscofpmf.adoc. <https://github.com/riscv/riscv-isa-manual/blob/main/src/priv/sscofpmf.adoc>
188. GitHub riscv/riscv-isa-manual, src/priv/smcntrpmf.adoc. <https://github.com/riscv/riscv-isa-manual/blob/main/src/priv/smcntrpmf.adoc>
189. GitHub riscv/riscv-isa-manual, src/priv/smcdeleg.adoc. <https://github.com/riscv/riscv-isa-manual/blob/main/src/priv/smcdeleg.adoc>
190. GitHub riscv/riscv-isa-manual, src/priv/smcsrind.adoc. <https://github.com/riscv/riscv-isa-manual/blob/main/src/priv/smcsrind.adoc>
191. GitHub riscv/riscv-control-transfer-records, releases. <https://github.com/riscv/riscv-control-transfer-records/releases>
192. GitHub riscv/riscv-isa-manual, src/priv/preface.adoc. <https://github.com/riscv/riscv-isa-manual/blob/main/src/priv/preface.adoc>
193. GitHub riscv/riscv-smcntrpmf, releases. <https://github.com/riscv/riscv-smcntrpmf/releases>
194. GitHub riscv/riscv-indirect-csr-access, releases. <https://github.com/riscv/riscv-indirect-csr-access/releases>
195. GitHub riscv/riscv-smcdeleg-ssccfg, releases. <https://github.com/riscv/riscv-smcdeleg-ssccfg/releases>
196. GitHub torvalds/linux, drivers/perf/riscv_pmu_sbi.c. <https://github.com/torvalds/linux/blob/master/drivers/perf/riscv_pmu_sbi.c>
197. Linux commit e9991434596f: initial RISC-V SBI PMU driver (v5.18). <https://github.com/torvalds/linux/commit/e9991434596f>
198. Linux commit 4905ec2fb7e6: RISC-V SBI PMU Sscofpmf overflow support (v5.18). <https://github.com/torvalds/linux/commit/4905ec2fb7e6>
199. Linux commit a8625217a054: SBI PMU snapshot / firmware counter high bits (v6.10). <https://github.com/torvalds/linux/commit/a8625217a054>
200. Linux commit 8c8d0f002b76: SBI v3.0 PMU support (v6.18). <https://github.com/torvalds/linux/commit/8c8d0f002b76>
201. GitHub torvalds/linux, drivers/perf/riscv_pmu_legacy.c. <https://github.com/torvalds/linux/blob/master/drivers/perf/riscv_pmu_legacy.c>
202. OpenSBI, lib/sbi/sbi_ecall_pmu.c. <https://github.com/riscv-software-src/opensbi/blob/master/lib/sbi/sbi_ecall_pmu.c>
203. "Add Counter delegation ISA extension support" v9 cover letter (LWN mailing-list mirror, 2026-08-07). <https://lwn.net/ml/all/20260807-counter_delegation-v9-0-58658104e487@meta.com/>
204. Linux commit ebdec8d2c156: counter-delegation series, ISA/CSR definitions (v7.3). <https://github.com/torvalds/linux/commit/ebdec8d2c156>
205. Linux commit e6b8e7f217c7: counter-delegation series, indirect CSR helpers (v7.3). <https://github.com/torvalds/linux/commit/e6b8e7f217c7>
206. Linux commit cc4c07c89aad: restrict RISC-V user-space counter access by default (v6.6). <https://github.com/torvalds/linux/commit/cc4c07c89aad>
207. GitHub torvalds/linux, tools/lib/perf/mmap.c. <https://github.com/torvalds/linux/blob/master/tools/lib/perf/mmap.c>
208. GitHub torvalds/linux, arch/riscv/kernel/perf_callchain.c. <https://github.com/torvalds/linux/blob/master/arch/riscv/kernel/perf_callchain.c>
209. Linux commit 51bc620ba972: perf tools libdw DWARF unwinding for RISC-V (v5.4). <https://github.com/torvalds/linux/commit/51bc620ba972>
210. SpacemiT Trace User Guide (docs-tool). <https://github.com/spacemit-com/docs-tool/blob/main/en/user_guide/trace_user_guide.md>
211. GitHub torvalds/linux, tools/perf/arch/riscv/util/header.c. <https://github.com/torvalds/linux/blob/master/tools/perf/arch/riscv/util/header.c>
212. GitHub torvalds/linux, tools/perf/pmu-events/arch/riscv/mapfile.csv. <https://github.com/torvalds/linux/blob/master/tools/perf/pmu-events/arch/riscv/mapfile.csv>
213. Linux commit c4f769d4093d: perf vendor events for SiFive U74 (v6.2). <https://github.com/torvalds/linux/commit/c4f769d4093d>
214. Linux commit 2e3a13d6b74e: perf vendor events for SiFive P550/P650 (v6.15). <https://github.com/torvalds/linux/commit/2e3a13d6b74e>
215. Linux commit 7340c6df49df: perf vendor events for T-Head C9xx (v6.8). <https://github.com/torvalds/linux/commit/7340c6df49df>
216. Linux commit c9573287729b: T-Head C920V2 mapfile entry (v6.19). <https://github.com/torvalds/linux/commit/c9573287729b>
217. Linux commit f5102e31c209: perf vendor events for Andes AX45 (v6.9). <https://github.com/torvalds/linux/commit/f5102e31c209>
218. Linux commit 240156b25a39: perf vendor events for OpenHW CVA6 (v7.0). <https://github.com/torvalds/linux/commit/240156b25a39>
219. GitHub torvalds/linux, tools/perf/pmu-events/arch/riscv/riscv-sbi-firmware.json. <https://github.com/torvalds/linux/blob/master/tools/perf/pmu-events/arch/riscv/riscv-sbi-firmware.json>
220. GitHub spacemit-com/linux-6.6, tools/perf/pmu-events/arch/riscv. <https://github.com/spacemit-com/linux-6.6/tree/k1-bl-v2.2.y/tools/perf/pmu-events/arch/riscv>
221. linux-riscv list: SpacemiT IOMMU HPM perf events patch v3 (Feb 2026). <https://lists.infradead.org/pipermail/linux-riscv/2026-February/085117.html>
222. GitHub riscv-non-isa/riscv-trace-spec. <https://github.com/riscv-non-isa/riscv-trace-spec>
223. GitHub riscv-non-isa/riscv-nexus-trace. <https://github.com/riscv-non-isa/riscv-nexus-trace>
224. GitHub riscv-non-isa/riscv-nexus-trace, docs/RISC-V-Trace-Control-Interface.adoc. <https://github.com/riscv-non-isa/riscv-nexus-trace/blob/main/docs/RISC-V-Trace-Control-Interface.adoc>
225. GitHub riscv-non-isa/riscv-nexus-trace, docs/RISC-V-Trace-Connectors.adoc. <https://github.com/riscv-non-isa/riscv-nexus-trace/blob/main/docs/RISC-V-Trace-Connectors.adoc>
226. GitHub riscv-non-isa/riscv-e-trace-encap, releases. <https://github.com/riscv-non-isa/riscv-e-trace-encap/releases>
227. GitHub riscv-non-isa/riscv-nexus-trace, refcode/c. <https://github.com/riscv-non-isa/riscv-nexus-trace/tree/main/refcode/c>
228. GitHub riscv-non-isa/riscv-trace-spec, referenceFlow. <https://github.com/riscv-non-isa/riscv-trace-spec/tree/main/referenceFlow>
229. LKML: "Linux RISC-V trace framework and drivers" v1 cover letter (2025-10-02). <https://lkml.iu.edu/2510.0/01463.html>
230. linux-riscv list: RISC-V trace framework and drivers v4 thread (May 2026). <https://lists.infradead.org/pipermail/linux-riscv/2026-May/091655.html>
231. LKML: "[RFC PATCH 00/12] Add Linux RISC-V trace support via CoreSight" cover letter (2026-04-13). <https://lkml.iu.edu/2604.1/09495.html>
232. LKML: reply proposing a shared trace-common layer for CoreSight and rvtrace (2026-06). <https://lkml.iu.edu/2606.1/00282.html>
233. SpacemiT linux-6.18 vendor kernel (K3), branch k3-br-v1.0.y, drivers/hwtracing/coresight. <https://github.com/spacemit-com/linux-6.18/tree/k3-br-v1.0.y/drivers/hwtracing/coresight>
234. SpacemiT linux-6.18 vendor kernel (K3), branch k3-br-v1.0.y, include/linux/coresight-pmu.h. <https://github.com/spacemit-com/linux-6.18/blob/k3-br-v1.0.y/include/linux/coresight-pmu.h>
235. SpacemiT linux-6.18 vendor kernel (K3), branch k3-br-v1.0.y, arch/riscv/boot/dts/spacemit/k3-trace.dtsi. <https://github.com/spacemit-com/linux-6.18/blob/k3-br-v1.0.y/arch/riscv/boot/dts/spacemit/k3-trace.dtsi>
236. GitHub wolfpld/tracy, public/client/TracyProfiler.hpp. <https://github.com/wolfpld/tracy/blob/master/public/client/TracyProfiler.hpp>
237. GitHub wolfpld/tracy, public/client/TracySysTrace.cpp. <https://github.com/wolfpld/tracy/blob/master/public/client/TracySysTrace.cpp>
238. GitHub wolfpld/tracy, cmake/vendor.cmake. <https://github.com/wolfpld/tracy/blob/master/cmake/vendor.cmake>
239. GitHub google/perfetto, include/perfetto/base/build_config.h. <https://github.com/google/perfetto/blob/main/include/perfetto/base/build_config.h>
240. Perfetto commit 62a3147bef: riscv64 Linux standalone build support (2023-05-18). <https://github.com/google/perfetto/commit/62a3147bef>
241. GitHub google/perfetto, docs/contributing/build-instructions.md. <https://github.com/google/perfetto/blob/main/docs/contributing/build-instructions.md>
242. Perfetto releases. <https://github.com/google/perfetto/releases>
243. GitHub namhyung/uftrace, arch. <https://github.com/namhyung/uftrace/tree/master/arch>
244. SpacemiT OpenSBI, branch k3-br-v1.0.y. <https://github.com/spacemit-com/opensbi/tree/k3-br-v1.0.y>
245. GitHub torvalds/linux, arch/riscv/boot/dts/spacemit/k3.dtsi. <https://github.com/torvalds/linux/blob/master/arch/riscv/boot/dts/spacemit/k3.dtsi>
246. SpacemiT linux-6.18 vendor kernel (K3), branch k3-br-v1.0.y, arch/riscv/boot/dts/spacemit/k3-cpus.dtsi. <https://github.com/spacemit-com/linux-6.18/blob/k3-br-v1.0.y/arch/riscv/boot/dts/spacemit/k3-cpus.dtsi>
247. SpacemiT K3 datasheet (docs-chip). <https://github.com/spacemit-com/docs-chip/blob/main/en/key_stone/k3/k3_docs/k3_ds.md>
248. SpacemiT docs-ai, IME extension architecture document. <https://github.com/spacemit-com/docs-ai/blob/main/en/architecture/ime_extension.md>
249. SpacemiT docs-ai, ONNX Runtime (SpacemiT EP) page. <https://github.com/spacemit-com/docs-ai/blob/main/en/compute_stack/ai_compute_stack/onnxruntime.md>
250. SpacemiT spine-triton, Proton usage guide (CPU Proton). <https://github.com/spacemit-com/spine-triton/blob/main/.github/instructions/proton_usage_guide.md>
251. SpacemiT docs-ai, Triton (spine-triton) compute stack page. <https://github.com/spacemit-com/docs-ai/blob/main/en/compute_stack/ai_compute_stack/triton.md>
252. SpacemiT llama.cpp fork, ggml/src/ggml-profile.c (branch mtmd-backend). <https://github.com/spacemit-com/llama.cpp/blob/mtmd-backend/ggml/src/ggml-profile.c>
253. SpacemiT llama.cpp fork, ggml/CMakeLists.txt (GGML_BUILD_PROFILE). <https://github.com/spacemit-com/llama.cpp/blob/mtmd-backend/ggml/CMakeLists.txt>
254. buddy-mlir source tree, main @ a051ba6 (2026-11-24). <https://github.com/buddy-compiler/buddy-mlir/tree/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba>
255. triton-riscv README, main @ 8178020 (2026-11-25). <https://github.com/RuyiAI-Stack/triton-riscv/blob/8178020dc94141ea8aef9ea5a49727d04f8c95c4/README.md>
256. buddy-mlir, frontend/Python/graph/transform/trace/README.md ("Trace framework design"). <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/frontend/Python/graph/transform/trace/README.md>
257. buddy-mlir, frontend/Python/trace/config.py (TraceConfig, trace.toml parsing). <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/frontend/Python/trace/config.py>
258. buddy-mlir, frontend/Python/graph/transform/trace/passes.py and lowering.py (TraceInsertionPass). <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/frontend/Python/graph/transform/trace/passes.py>
259. buddy-mlir, midend/include/Dialect/Trace/Trace.td (buddy_trace dialect). <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/midend/include/Dialect/Trace/Trace.td>
260. buddy-mlir, midend/lib/Conversion/TraceInsert/InsertTensorTrace.cpp (extend-trace-to-linalg/buckyball, convert-trace-to-llvm). <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/midend/lib/Conversion/TraceInsert/InsertTensorTrace.cpp>
261. buddy-mlir, tests/Conversion/convert-trace-to-llvm.mlir and extend-trace-to-linalg.mlir. <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/tests/Conversion/convert-trace-to-llvm.mlir>
262. buddy-mlir, runtime/boscame/runtime/bare_runtime_trace.c (bare-metal cycle-trace hooks). <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/runtime/boscame/runtime/bare_runtime_trace.c>
263. buddy-examples, runtime/trace/trace.cpp and event.h, main @ d768b18 (Linux/x86/bare-metal trace runtime). <https://github.com/buddy-compiler/buddy-examples/blob/d768b18b4580589cc08bc29d403ae2e172e3d317/runtime/trace/trace.cpp>
264. buddy-examples, framework/trace/perfetto.py on branch alexnet-workload @ 7c26608 (trace -> Chrome JSON converter). <https://github.com/buddy-compiler/buddy-examples/blob/7c26608a5b4a560ebeec9af9faf36730e1ddc37a/framework/trace/perfetto.py>
265. buddy-mlir, docs/ModelThreadPool.md (BUDDY_THREAD_POOL_PROFILE). <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/docs/ModelThreadPool.md>
266. buddy-mlir, runtime/threadpool/BuddyThreadPool.c. <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/runtime/threadpool/BuddyThreadPool.c>
267. buddy-mlir, docs/K3Qwen3VLMoE.md. <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/docs/K3Qwen3VLMoE.md>
268. buddy-mlir, runtime/llm/TextGeneration.cpp (printStats, runGeneration). <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/runtime/llm/TextGeneration.cpp>
269. buddy-mlir, tools/buddy-cli/buddy-cli.cpp. <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/tools/buddy-cli/buddy-cli.cpp>
270. buddy-mlir, docs/Runtime.md. <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/docs/Runtime.md>
271. buddy-mlir, benchmarks/README.md, LinalgBench/README.md, ModelBench/README.md. <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/benchmarks/README.md>
272. buddy-mlir, benchmarks/LinalgBench/run_linalg_bench.py. <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/benchmarks/LinalgBench/run_linalg_bench.py>
273. buddy-mlir, .agents/skills/performance-optimization (SKILL.md, references/methodology.md, scripts/ab_cli.py). <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/.agents/skills/performance-optimization/references/methodology.md>
274. buddy-mlir, .agents/skills/hardware-targets/scripts/spacemit_k3_insn_bench.py. <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/.agents/skills/hardware-targets/scripts/spacemit_k3_insn_bench.py>
275. buddy-mlir, tests/Conversion/ame-gem5-profile.mlir. <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/tests/Conversion/ame-gem5-profile.mlir>
276. buddy-mlir, examples/AMEDialect/gem5/run-se.py. <https://github.com/buddy-compiler/buddy-mlir/blob/a051ba6aee4c409f6fd746b5627d8b60b3cc31ba/examples/AMEDialect/gem5/run-se.py>
277. triton-riscv, backend/compiler.py. <https://github.com/RuyiAI-Stack/triton-riscv/blob/8178020dc94141ea8aef9ea5a49727d04f8c95c4/backend/compiler.py>
278. triton-riscv release release/20261124-4be260f (wheels triton-3.9.0+git5d79c0bf for x86_64 and riscv64). <https://github.com/RuyiAI-Stack/triton-riscv/releases/tag/release/20261124-4be260f>
279. Triton python/src/ir.cc at commit 5d79c0bf (the Triton commit in the triton-riscv release wheel). <https://github.com/triton-lang/triton/blob/5d79c0bf138904deb55c7fcf00841d6beb850bbe/python/src/ir.cc>
280. Triton, python/src/ir.cc (pass_manager.enable_debug / run: MLIR_ENABLE_DUMP, MLIR_ENABLE_TIMING, TRITON_REPRODUCER_PATH). <https://github.com/triton-lang/triton/blob/24667335dc5a6e0a0f94c68834d8e6cf5b0455dd/python/src/ir.cc>
281. Triton, python/src/llvm.cc (LLVM_ENABLE_TIMING, LLVM_IR_ENABLE_DUMP). <https://github.com/triton-lang/triton/blob/24667335dc5a6e0a0f94c68834d8e6cf5b0455dd/python/src/llvm.cc>
282. Triton README, "Tips for hacking" environment variables. <https://github.com/triton-lang/triton/blob/24667335dc5a6e0a0f94c68834d8e6cf5b0455dd/README.md>
283. Triton, python/triton/knobs.py. <https://github.com/triton-lang/triton/blob/24667335dc5a6e0a0f94c68834d8e6cf5b0455dd/python/triton/knobs.py>
284. triton-riscv, docs/04-Debug.md. <https://github.com/RuyiAI-Stack/triton-riscv/blob/8178020dc94141ea8aef9ea5a49727d04f8c95c4/docs/04-Debug.md>
285. triton-riscv, backend/driver.py. <https://github.com/RuyiAI-Stack/triton-riscv/blob/8178020dc94141ea8aef9ea5a49727d04f8c95c4/backend/driver.py>
286. triton-riscv, docs/08-Benchmark.md and python/performance/benchmark.py. <https://github.com/RuyiAI-Stack/triton-riscv/blob/8178020dc94141ea8aef9ea5a49727d04f8c95c4/docs/08-Benchmark.md>
287. triton-riscv, examples/BOSCAMEFPGA (conv_profile diagnostics, vit model_op_trace.h). <https://github.com/RuyiAI-Stack/triton-riscv/tree/8178020dc94141ea8aef9ea5a49727d04f8c95c4/examples/BOSCAMEFPGA>

# Experiment B (compiler half): pass-level profiling of two MLIR compilation pipelines

> The `artifacts/` paths below refer to the outputs of our run. They are not committed (several files exceed the 1 MB limit of the repository); they are in `buddy-profiling-artifacts.tar.gz`, linked from the pull request, and `run_all.sh` regenerates them.

Part of the profiling-tools survey for buddy-mlir issue #1036 ("Experiment B: Compiler or Runtime
Profiling"). This half profiles compilation, not execution. It covers two real pipelines that
target RISC-V:

1. **Buddy Compiler model build**: Qwen3-1.7B, int4 w4g32, RAX for the SpacemiT K3. The
   pipeline is the PyTorch frontend, then `buddy-opt` / `mlir-opt`, then `mlir-translate`, then
   `llc` for riscv64 with RVV at VLEN 1024, then link and RAX pack.
2. **Triton-RISCV kernel compile**: Triton 3.9 CPU backend `triton_shared`. The pipeline is
   TTIR, then `triton-shared-opt` (Linalg), then `buddy-opt`, then `mlir-translate`, then
   `opt -O3`, then `buddy-llc`. It is run on a matmul and a softmax kernel, both for a riscv64
   object and for the host.

The tools used are MLIR pass timing (`-mlir-timing`, tree, list and JSON),
MLIR action profiling (`--profile-actions-to`, which writes a Chrome trace), LLVM `-time-passes`
and `--time-trace`, Triton's `knobs.compilation.listener`, py-spy and cProfile for the Python
frontends, and the Perfetto `trace_processor` for SQL over all of the traces.

All numbers come from `run_all.sh`, run on the shared x86 host. Timings are noisy, so the machine
load is recorded with every number. Everything ran on the x86 host, and RISC-V code was
cross-compiled. Neither compiler was run on the RISC-V board.

---

## 0. Key results

| pipeline | where the compile time goes (measured) | top passes / functions |
|---|---|---|
| Buddy model build (131 s, from the ninja log) | **Stage 1, the Python frontend: 123.9 s (94.6 %)**. Stage 2 (MLIR → .o): 3.78 s (2.9 %). RAX pack: 3.20 s (2.4 %). Link: 0.06 s. | Frontend: `k3_w4` int4 quantize and pack took 93 s in the build (43–147 s in 4 reruns). Most of it is numpy in `quantize_q4` (282 calls; `argmax`, `astype` and `clip` are the leaves). Dynamo capture (`compile_graphs`) took 18 s. |
| Buddy Stage 2, run one tool at a time (7.81 s summed) | `llc` 4.11 s (52.7 %), `buddy-opt` 3.01 s (38.5 %), `mlir-translate` 0.41 s | **MLIR**: `OneShotBufferizePass` 1.08 s and `EmptyTensorEliminationPass` 1.01 s. Together they are 96 % of the hottest invocation (subgraph_decode, 2.18 s) and 76 % of all MLIR pass time. Only the interprocedural mode (`bufferize-function-boundaries`) is slow: 1.04 s, against 5.5 ms without it. **llc**: RISC-V ISel 1.25 s (31 %), Greedy RA 1.16 s (29 %), MachineScheduler 1.12 s (28 %). |
| Triton-RISCV matmul → riscv64 .o, cold (585 ms in `compile()`, 627 ms per call) | The first `compile()` in a process takes **396 ms in `ir_initialization`**. That is `triton_key()`, which hashes the 484 MB `libtriton.so` with SHA-256, and it is paid even on a cache hit. The `llir` stage takes 126 ms and `obj` 35 ms. The 7 tool processes take 170 ms in total, of which about 59 ms (34 %) is a fixed cost per process. | No pass is dominant. The largest are `TritonToLinalgExperimental` 4.9 ms, `opt` InstCombine 5.6 ms, and the RISC-V ISel in `llc` 6.5 ms. On a host-x86 first launch, the C++ launcher build (`g++`, 450 ms) costs more than the whole kernel compile. |

Which timing facilities worked in these versions (LLVM 24.0.0git, release build without
assertions):

| flag / facility | status here |
|---|---|
| `-mlir-timing`, `-mlir-timing-display=tree\|list` (buddy-opt, mlir-opt, triton-shared-opt, mlir-translate) | **works** |
| `--mlir-output-format=json` (for timing) | **works** for both the list and tree displays. The output is an array of `{name, user, wall}` with nested `passes`, with **no timestamps**, so it is not a trace. |
| `-mlir-disable-threading` | **works**. The `User Time` column disappears and nested pipelines run serially. |
| `-mlir-pass-statistics` | Accepted, but the **report is empty**: `LLVM_ENABLE_ASSERTIONS=OFF` and `LLVM_FORCE_ENABLE_STATS=0`, so statistics are compiled out. |
| `--profile-actions-to=<f>` (MLIR action profiler) | **works**. It writes Chrome trace-event JSON with `pass-execution`, `GreedyPatternRewriteIteration`, `apply-pattern` and `apply-conversion` events, which Perfetto loads directly. |
| `llc` / `opt` `-time-passes` | **works**. llc prints 3–4 timer groups (passes, ISel, RA, IR parsing). opt prints analysis and pass reports. |
| `llc` / `opt` `--time-trace --time-trace-file=f --time-trace-granularity=N` | **works**. The traces are Chrome JSON and load in Perfetto. |
| `llc -stats` | Listed as "available with Asserts", so not usable in this build (not tried). |
| Triton `MLIR_ENABLE_TIMING=1` / `MLIR_ENABLE_DUMP=1` | Honoured **only for the in-process TTIR pass manager** (`make_ttir`). The external tools never see them. |
| Triton `LLVM_ENABLE_TIMING=1` | **No effect**: 0 reports. This backend runs `llc` as a subprocess and never calls Triton's `llvm.translate_to_asm`, which is where the variable is read. |
| Triton `knobs.compilation.listener` (CompileTimes) | **works**. It gives the time per stage (`ttir`, `ttsharedir`, `llir`, `obj`) and a `cache_hit` flag. |
| `perf record` on the compiler binaries | **Not available**. The container refuses `perf_event_open` ("No permission to enable cycles:Pu event"). |

---

## 1. Environment

From `artifacts/env.txt`.

| item | value |
|---|---|
| host | shared x86 dev box (Docker container), Intel Xeon Platinum 8575C, 192 logical CPUs, Ubuntu 24.04.3, kernel 6.8. No GPU was used (`CUDA_VISIBLE_DEVICES=`). Thread pools were capped at 16 (`OMP/MKL/OPENBLAS_NUM_THREADS=16`). |
| machine load (1-min loadavg) during the measurements | 63–205. Buddy Stage 2 runs: 63–89. Buddy pass profiling: 89–138. Frontend: 89–205. Triton: 164–205 (final run). |
| Buddy Compiler | buddy-mlir `release/v0.1.7-1-gfca7d76` (v0.1.7 = a848378, plus one commit that accepts dense Qwen3). One local change in `midend/CMakeLists.txt`. |
| Buddy LLVM/MLIR | llvm submodule `163d6a753b58`, "LLVM version 24.0.0git", `LLVM_BUILD_TYPE=RELEASE`, `LLVM_ENABLE_ASSERTIONS=OFF`, `LLVM_FORCE_ENABLE_STATS=0` |
| model build | `tools/buddy-codegen/build_model.py --target deepseek_r1_rax` with spec `qwen3_1p7b_k3_w4g32.json`. The build dir `build/models/deepseek_r1` currently holds **Qwen3-1.7B**: `generated/config.json` has `hf_model_path: Qwen/Qwen3-1.7B` and `Qwen3ForCausalLM`. Variant w4g32, prefill chunk 64, `num_threads=8`, arena on. llc options: `-march=riscv64 -mattr=+m,+d,+v,+zfh,+zvfh -mtriple=riscv64-unknown-linux-gnu -mattr=+v,+zvl1024b -riscv-v-vector-bits-max=1024 -code-model=large -O3`. |
| Triton-RISCV | checkout `3d59c4c`, branch `splat-store-to-fill` (used as built). Triton submodule `bbe38e5742` (triton 3.9.0). The backend's own Buddy is `f9d71899` (nightly v0.1.4.dev20261103) and its own LLVM is 24.0.0git. torch 2.15.0+cpu. `libtriton.so` is 483.6 MB. |
| Python | 3.12.3 (both venvs) |
| profiling tools | perfetto (Python, `trace_processor`) 0.59.1, py-spy 0.4.4, cProfile (stdlib). Installed in a separate venv (`PV`). |

Nothing in the existing build trees was modified. The six MLIR inputs, `config.json`, the RHAL
manifest and `.ninja_log` were copied to `$W/inputs`, and all tools
ran from there. As a check, all six `.o` files rebuilt by the per-tool re-run are **byte-identical**
to the objects in the build (`artifacts/buddy/objects_vs_build.txt`). So the profiled commands
are exactly the ones the build ran.

---

## 2. Pipeline 1: Buddy Compiler model build

### 2.1 What was measured, and how

| level | source | tool |
|---|---|---|
| whole build, by stage | `build/.ninja_log` of the real build (2026-11-23; `build_model.py ... -j 32`). Last session: 24 edges. | `scripts/ninja_log_to_trace.py` → table and a Chrome trace (`ninja_trace.json.gz`) |
| Stage 1 sub-steps | `[import][time]` lines in the build log, plus 2 fresh re-runs of `import_model.py` into a scratch dir | py-spy (25 Hz, `-f chrometrace`) and cProfile |
| Stage 2, by tool | `compile_pipeline.build_stages()`, **imported from the Buddy source** with the arguments that `compile_all()` derives from `config.json`. Each tool runs alone with files instead of pipes, sequentially, 3 repeats, median. Exact commands: `artifacts/buddy/commands.sh`. | `scripts/buddy_stages.py` (wall time, user time and max RSS from `wait4`) |
| Stage 2, by pass | every buddy-opt / mlir-opt / mlir-translate / llc invocation re-run with timing flags | `scripts/buddy_pass_profile.py` |

Stage 1 was not re-run inside the build. Stages 3 and 4 (link and pack) were taken from the
ninja log only and not re-run. The 3 GB `rax-pack --embed-payload` is I/O-bound and has no
compiler passes.

### 2.2 Stage breakdown of the whole build (ninja log)

| stage | ninja edge | start → end (s) | wall (s) | % of 130.98 s |
|---|---|---:|---:|---:|
| config and C++ codegen (`gen_config`, `gen_session`) | `generated/*` | 0.04 → 0.13 | 0.09 | 0.1 |
| host and riscv64 runtime C++ (`clang++ --target=riscv64`), in parallel with Stage 1 | 13 edges | 0.13 → 6.24 | ≤ 3.44 each | (overlapped) |
| **Stage 1: import, PyTorch → Buddy graph → MLIR + weights** (`import_model.py`) | `.buddy_import_done` | 0.09 → 123.98 | **123.89** | **94.6** |
| Stage 2: MLIR → .o, 6 files in a process pool (`compile_pipeline.py -j 192`) | `forward_prefill.o` (+5 outputs) | 123.98 → 127.76 | 3.78 | 2.9 |
| Stage 3: link `deepseek_r1_model.so` | `deepseek_r1_model.so` | 127.76 → 127.82 | 0.06 | 0.05 |
| Stage 4: `rax-pack --embed-payload` (3.0 GB) | `deepseek_r1.rax` | 127.82 → 131.02 | 3.20 | 2.4 |

Stage 1 sub-steps. The first column is from the original build log. The other two are the final
`run_all.sh` re-runs into a scratch dir.

| `[import][time]` step | build (s) | rerun, py-spy (s) | rerun, cProfile (s) |
|---|---:|---:|---:|
| load_model (HF safetensors, f32) | 0.84 | 0.89 | 5.31 |
| compile_graphs (TorchDynamo capture → Buddy graph, prefill + decode) | 18.34 | 17.67 | 36.02 |
| pre_transforms | 0.88 | 3.16 | 1.57 |
| **k3_w4** (int4 g32 quantization, weight packing, K3 kernel MLIR generation) | **93.12** | **102.09** | **147.31** |
| extract_weights | 2.20 | 1.37 | 4.31 |
| export_full_mlir | 0.77 | 0.77 | 1.61 |
| export_weights (2.9 GB) | 0.77 | 0.66 | 1.22 |
| process wall | 123.9 (ninja) | 133.5 | 217.9 (cProfile overhead) |
| loadavg at start → end | n/a | 89 → 126 | 126 → 206 |

`k3_w4` is single-threaded numpy code, and its time follows machine load: 43.6 s and 57.2 s in two
earlier re-runs at loadavg 78–110, and 102–147 s at 126–206. The re-runs produced MLIR files of
identical size to the build's (e.g. `subgraph0_decode-w4g32.mlir`, 113 885 B).

### 2.3 Frontend hotspots (Python): py-spy + cProfile

cProfile, cumulative time. The full list is in `artifacts/buddy/frontend_cprofile_top.txt`.

```
   ncalls  tottime  cumtime  function
        1    0.000  147.310  import_model.py:952(apply_k3_w4)
        2    0.389  146.999  graph/transform/k3_w4.py:1058(k3_w4_rewrite)
      282    0.138  112.681  k3_w4.py:196(pack_q4_both)
      282   45.473  100.094  k3_w4.py:131(quantize_q4)
      282   23.952   23.952  {method 'argmax' of 'numpy.ndarray' objects}
     2058   21.888   21.888  {method 'astype' of 'numpy.ndarray' objects}
      282   13.573   13.573  numpy/_core/_methods.py:96(_clip)
      282    5.317    6.733  k3_w4.py:153(pack_tiles)
      282    5.014    5.716  k3_w4.py:183(pack_ime)
```

The py-spy flame data, queried with Perfetto SQL (§4), ranks functions by self time:
`quantize_q4` 73.9 s, `_clip` 8.7 s, `pack_tiles` 6.5 s, `pack_ime` 4.4 s, `take_along_axis` 3.2 s.
`quantize_q4` reshapes each `[K, N]` weight to `[K/32, 32, N]` and calls
`abs().argmax(axis=1)`, `take_along_axis`, `rint`, `clip` and `astype`. These are reductions over
a middle axis, on one thread, 282 times. On this host this one Python function costs more than
the whole MLIR and LLVM back end (7.8 s summed).

### 2.4 Stage 2 (MLIR → .o), one tool at a time

Median of 3 sequential repeats, loadavg 63–65. Rows under 0.03 s are omitted here; the full
table is `artifacts/buddy/stages_table.md`.

| entry (pipeline) | tool (stage) | wall (s) | in → out (KB) | % of Stage 2 |
|---|---|---:|---:|---:|
| **subgraph_decode** (`subgraph_decode`) | **buddy-opt s2**: bufferize → vectorize → LLVM | **2.269** | 57 → 1848 | **29.1** |
| subgraph_prefill (`subgraph`) | llc | 1.140 | 183 → 237 | 14.6 |
| subgraph_decode | llc | 0.948 | 67 → 157 | 12.1 |
| forward_prefill (`standard`) | llc | 0.885 | 51 → 117 | 11.3 |
| forward_decode (`standard`) | llc | 0.779 | 51 → 117 | 10.0 |
| k3_kernels (`kernels_a100`) | llc | 0.289 | 93 → 80 | 3.7 |
| subgraph_prefill | buddy-opt s2 | 0.272 | 135 → 2082 | 3.5 |
| k3_kernels | buddy-opt s0 | 0.150 | 261 → 893 | 1.9 |
| subgraph_prefill | mlir-translate | 0.120 | 2082 → 1836 | 1.5 |
| all others (19 invocations) | | ≤ 0.09 each | | |
| **sum** | | **7.81** | | 100 |

By tool: llc 4.11 s (52.7 %), buddy-opt 3.01 s (38.5 %), mlir-translate 0.41 s (5.3 %),
llvm-as 0.15 s, mlir-opt 0.11 s, buddy-translate 0.02 s.

By entry: subgraph_decode 3.37 s (43 %), subgraph_prefill 1.62 s, forward_prefill 1.13 s,
forward_decode 1.02 s, k3_kernels 0.52 s, k3_kernels_ime 0.14 s.

The build ran the 6 entries in parallel, so its 3.78 s Stage-2 wall is the critical path: the
build log shows `subgraph_decode 3.56 s`. That path is dominated by the one buddy-opt invocation
above.

### 2.5 MLIR pass level: the hot invocation (subgraph_decode, buddy-opt stage 2)

Command, from `artifacts/buddy/commands.sh`:

```
buddy-opt s1_mlir-opt.mlir -eliminate-empty-tensors -empty-tensor-to-alloc-tensor
  -convert-elementwise-to-linalg -one-shot-bufferize=bufferize-function-boundaries
  -expand-strided-metadata -convert-bufferization-to-memref -cse -canonicalize
  -optimize-allocation-liveness -eliminate-memref-copy -assume-tight-memref-layout
  -staticize-memref-layout -matmul-vectorization-decode=vector-size=32 ... -convert-scf-to-openmp=num-threads=8
  ... -convert-func-to-llvm -reconcile-unrealized-casts -o s2_buddy-opt.mlir
  + -mlir-timing -mlir-timing-display=list --mlir-output-format=json      (x3, median)
```

| pass | median wall (s) | min | max | % of 2.176 s |
|---|---:|---:|---:|---:|
| **OneShotBufferizePass** | **1.077** | 1.050 | 1.212 | **49.5** |
| **EmptyTensorEliminationPass** | **1.010** | 1.003 | 1.163 | **46.4** |
| Output (printing 1.8 MB of LLVM-dialect IR) | 0.020 | 0.020 | 0.022 | 0.9 |
| ConvertMathToLibmPass | 0.010 | | | 0.5 |
| ConvertOpenMPToLLVMPass | 0.009 | | | 0.4 |
| the other 30+ passes | < 0.008 each | | | |

Excerpt from the tree display, `-mlir-timing -mlir-timing-display=tree`. This run happened
during a load spike, so its absolute values are about 2x the medians above.

```
  ----User Time----  ----Wall Time----  ----Name----
    0.0031 (  0.1%)    0.0031 (  0.1%)  Parser
    2.0641 ( 46.4%)    2.0641 ( 46.5%)  EmptyTensorEliminationPass
    2.1923 ( 49.3%)    2.1923 ( 49.4%)  OneShotBufferizePass
    0.0071 (  0.2%)    0.0070 (  0.2%)  'func.func' Pipeline
    0.0011 (  0.0%)    0.0011 (  0.0%)    OptimizeAllocationLivenessPass
    0.0022 (  0.0%)    0.0021 (  0.0%)    {anonymous}::EliminateMemRefCopyPass
    ...
    0.0498 (  1.1%)    0.0498 (  1.1%)  Output
    4.4463 (100.0%)    4.4380 (100.0%)  Total
```

JSON output, `--mlir-output-format=json` (list display):

```
[{"user": {"duration": 2.1946, ...}, "wall": {"duration": 2.1889, ...}, "name": "root"},
 {"user": {"duration": 1.0651, ...}, "wall": {"duration": 1.0651, ...}, "name": "OneShotBufferizePass"},
 {"user": {"duration": 1.0184, ...}, "wall": {"duration": 1.0184, ...}, "name": "EmptyTensorEliminationPass"}, ...
```

**Drill-down by ablation** (`artifacts/buddy/subgraph_decode_s2_buddy-opt.ablation.txt`). Each
row is one buddy-opt run on the same input:

| passes | Total Execution Time (s) |
|---|---:|
| `-eliminate-empty-tensors` | 1.153 |
| `-one-shot-bufferize=bufferize-function-boundaries` | 1.040 |
| `-one-shot-bufferize` (no function boundaries; rc 0) | **0.0055** |
| both, as in the pipeline | 2.087 |

The input is small. It is 57 KB, holding one function body and 6 private kernel declarations,
with 141 `func.call`, 30 `linalg.generic`, and 56 KV-cache operands of type
`tensor<1x8x1024x128xf32>` marked `bufferization.access = "read-write"`. So the cost does not come
from IR size. It comes from **One-Shot *Module* (interprocedural, function-boundary) analysis**,
which both passes run. The same passes on subgraph_prefill take 0.27 s for the whole stage.

Without `perf` in the container (§6), which internal function dominates is **not verified**.
A likely suspect is the conflict and aliasing analysis over the many call operands. The
practical lever is visible from the timing alone: `EmptyTensorEliminationPass` repeats the
analysis that `OneShotBufferizePass` runs (two runs of about 1 s each), and the module-mode
analysis is what blows up.

**Model-wide MLIR ranking.** This sums the list-JSON timers of all 14 buddy-opt / mlir-opt
invocations. Container rows (`root`, `Total`, `'func.func' Pipeline`, `Pipeline Collection`) are
excluded so that nothing is counted twice:

| pass | total (s) | % of 2.882 s |
|---|---:|---:|
| OneShotBufferizePass (4 invocations) | 1.120 | 38.9 |
| EmptyTensorEliminationPass (4) | 1.076 | 37.3 |
| Output (14) | 0.113 | 3.9 |
| Parser (14) | 0.064 | 2.2 |
| ConvertOpenMPToLLVMPass (6) | 0.050 | 1.7 |
| ConvertMathToLibmPass (6) | 0.047 | 1.6 |
| ArithToLLVMConversionPass (6) | 0.044 | 1.5 |

`mlir-translate -mlir-timing` produces a single timer, `Translate MLIR to LLVMIR`. It ranges from
0.050 s (k3_kernels) to 0.143 s (subgraph_prefill), 0.41 s in total.

### 2.6 LLVM codegen: llc `-time-passes` and `--time-trace`

| entry | llc process wall (s) | top 3 passes (wall s) |
|---|---:|---|
| subgraph_prefill | 1.244 | RISC-V DAG->DAG ISel 0.386; Greedy RA #2 0.377; Machine Instruction Scheduler 0.262 |
| subgraph_decode | 0.893 | Greedy RA #2 0.296; RISC-V ISel 0.271; MachineScheduler 0.212 |
| forward_decode | 0.821 | MachineScheduler 0.302; RISC-V ISel 0.234; Greedy RA #2 0.201 |
| forward_prefill | 0.818 | MachineScheduler 0.301; RISC-V ISel 0.236; Greedy RA #2 0.199 |
| k3_kernels | 0.322 | RISC-V ISel 0.108; MachineScheduler 0.032; Greedy RA #2 0.031 |
| k3_kernels_ime | 0.072 | RISC-V ISel 0.015; Greedy RA #2 0.008; LSR 0.007 |

Model-wide, summed over the 6 llc runs, with the `#N` instances merged. The total is 4.00 s of pass
timers:

| pass | total (s) | % |
|---|---:|---:|
| RISC-V DAG->DAG Pattern Instruction Selection | 1.250 | 31.2 |
| Greedy Register Allocator | 1.161 | 29.0 |
| Machine Instruction Scheduler | 1.115 | 27.9 |
| Stack Slot Coloring | 0.106 | 2.6 |
| others | < 0.031 each | |

The nested timer groups for subgraph_decode are reported separately, because they are *inside*
the passes above and must not be added to them. ISel group: Instruction Scheduling 0.106 s, DAG
Combining 1 0.090 s. Register Allocation group: **Evict 0.196 s** of the 0.296 s spent in RA.

The `--time-trace` files (granularity 50 µs) are merged into `artifacts/buddy/llc_all.trace.json.gz`,
one Perfetto process per entry.

### 2.7 Threading semantics (k3_kernels buddy-opt, 26 `func.func`)

| mode | Total (s) | `'func.func' Pipeline` (LLVMRequestCWrappersPass) |
|---|---:|---|
| default (threaded) | 0.119 | user **4.9 ms**, wall **0.6 ms**. User time is summed over worker threads. |
| `-mlir-disable-threading` | 0.160 | wall 2.3 ms, and there is no User column |

Only passes anchored on `func.func` get a nested pipeline that MLIR can run in parallel.
Buddy's pipelines pass everything else as top-level CLI flags, so those passes run once on
`builtin.module`. As a result, `-mlir-disable-threading` does not change the hot invocation:
2.22 s against a median of 2.18 s, since it has a single function. The 0.119 s against 0.160 s gap for
k3_kernels is mostly noise, because the nested part is only a few ms.

---

## 3. Pipeline 2: Triton-RISCV kernel compile

### 3.1 How the backend compiles

Source: `backend/compiler.py`, `CPUBackend.add_stages`.

| Triton stage | what runs | process |
|---|---|---|
| `ttir` | Triton passes on an `ir.pass_manager`: inliner, canonicalize, combine, reorder-broadcast, CSE, LICM, symbol-dce, loop-unroll | in-process (libtriton) |
| `ttsharedir` | `triton-shared-opt tt.mlir --triton-to-linalg-experimental=structured-ldst-mode=tensor-first-vector-cpu --mlir-print-debuginfo` | subprocess |
| `llir` | `buddy-opt` (fuse, bufferize, `--matmul-vectorization=vector-size=4`, VIR for RISC-V, lower to loops / CF), then `triton-shared-opt --expand-float8-conversions --canonicalize`, then `buddy-opt` (→ LLVM dialect), then `mlir-translate --mlir-to-llvmir`, then `opt -O3 -mtriple=riscv64… -mattr=+m,+a,+f,+d,+c,+v,+zfh,+zvfh,+zba,+zbb,+zvfbfmin` (host: `-mcpu=native`) | 5 subprocesses |
| `obj` | `buddy-llc kernel.ll -O3 -filetype=obj -mtriple=riscv64-unknown-linux-gnu -mattr=…` (host: `-mcpu=native`) | subprocess |
| first launch, host only | the driver builds a C++ launcher `.so` with `g++` | subprocess |

The backend gives no hook for passing timing flags to these tools. `scripts/triton_compile_profile.py`
therefore wraps `subprocess.check_call` inside the backend's `compiler` and `driver` modules. It
records each tool's argv and wall time, copies the temporary input and output files to a capture
directory, and wraps every stage function to time it. It also registers
`knobs.compilation.listener`. The Triton checkout is not modified. `scripts/triton_replay.py` then
re-runs every recorded command with `-mlir-timing` or `-time-passes --time-trace`.

The kernels are the `matmul_kernel` of `python/examples/test_matmul.py` (fp32, BLOCK 32×64×16,
GROUP 8, 256³) and `softmax_kernel` of `test_softmax.py` (512×781, BLOCK 1024). Each was compiled
two ways: (a) `kernel.warmup(..., target_triple=riscv64-unknown-linux-gnu,
target_features=DEFAULT_LLC_FEATURES)`, which produces a RISC-V object, and (b) a normal host-x86
launch, checked against torch (matmul max |err| 4.2e-5, softmax 6e-8).

### 3.2 Cold compile vs cache hit (listener `CompileTimes`, median of 3 processes)

Cold means a fresh `TRITON_CACHE_DIR`. Warm means a new process on the filled cache. Loadavg was
183–205.

| kernel | cache | ir_init (ms) | ttir | ttsharedir | llir | obj | store | `compile()` total (ms) | Python call (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| matmul → rv64 .o | cold | **395.9** | 3.1 | 23.4 | **126.3** | 34.5 | 1.1 | **585.2** | 626.8 |
| softmax → rv64 .o | cold | 8.6 | 1.5 | 18.5 | 82.3 | 18.8 | 0.6 | 132.0 | 133.0 |
| matmul, host x86 | cold | 12.1 | 3.1 | 20.1 | 123.7 | 39.3 | 1.0 | 197.8 | **657.8** |
| softmax, host x86 | cold | 5.9 | 1.6 | 19.0 | 83.3 | 32.0 | 0.9 | 141.8 | **590.1** |
| matmul → rv64 .o | **hit** | **381.4** | – | – | – | – | 0.0 | 381.4 | 420.5 |
| softmax → rv64 .o | hit | 1.0 | – | – | – | – | 0.0 | 1.0 | 1.4 |
| matmul, host x86 | hit | 0.7 | – | – | – | – | 0.0 | 0.7 | 4.8 |
| softmax, host x86 | hit | 0.7 | – | – | – | – | 0.0 | 0.7 | 1.6 |
| second call, same process (in-memory JIT cache) | – | – | – | – | – | – | – | no `compile()` | 0.04–1.1 |

What these numbers show:

* **A cache hit is not free.** The first `compile()` in a process spends about 380–396 ms in
  `ir_initialization`, whether or not the cache hits. A cProfile of a warm run shows where:
  `get_cache_key → triton_key()` takes 0.381 s, of which 0.312 s is `_hashlib.update`. The
  function SHA-256-hashes the Python sources and the **483.6 MB `libtriton.so`**. It is
  `lru_cache`d, so it is paid once per process (`artifacts/triton/warm_cprofile_top.txt`).
* **The host first launch is dominated by the launcher C++ build.** The driver's `g++` takes
  446–450 ms, against 140–200 ms for the kernel compile itself.
* **In a cold compile**, `llir` (5 tool processes) is 60–65 % of the lowering time.

The time per external tool in a cold compile is shown below (median, ms). triton-shared-opt and
buddy-opt run twice each.

| kernel | triton-shared-opt | buddy-opt | mlir-translate | opt | buddy-llc | sum of tools | launcher g++ |
|---|---:|---:|---:|---:|---:|---:|---:|
| matmul → rv64 | 37.2 | 56.4 | 13.4 | 34.6 | 30.0 | 170.1 | – |
| softmax → rv64 | 31.7 | 38.0 | 9.6 | 16.7 | 16.7 | 111.9 | – |
| matmul, x86 | 34.0 | 50.9 | 12.4 | 40.1 | 35.3 | 171.6 | 450.4 |
| softmax, x86 | 30.0 | 34.6 | 8.0 | 22.8 | 28.2 | 123.5 | 445.5 |

### 3.3 Pass level: replay of each tool invocation (matmul → rv64)

The table compares four times for each tool. "Process" is the median of 5 plain re-runs. "Floor"
is the same tool on an empty module. "Timers" is the tool's own `Total Execution Time`.
Loadavg was 85–90.

| # | tool | process (ms) | floor (ms) | timers (ms) | top passes (ms) |
|---|---|---:|---:|---:|---|
| 0 | triton-shared-opt | 17.7 | 11.5 | 6.6 | TritonToLinalgExperimental 4.9; Canonicalizer 1.4; TritonPtrToMemref 1.0 |
| 1 | buddy-opt | 25.7 | 9.2 | 15.1 | Canonicalizer 1.6; Parser 1.3; LowerDeallocations 0.9; ConvertLinalgToAffineLoops 0.9 |
| 2 | triton-shared-opt | 16.3 | 11.5 | 5.2 | Parser 2.0; Canonicalizer 1.5; ExpandFloat8Conversions 0.9 |
| 3 | buddy-opt | 29.9 | 9.2 | 19.3 | ArithToLLVMConversion 2.8; Parser 2.0; FinalizeMemRefToLLVM 1.7 |
| 4 | mlir-translate | 13.6 | 5.1 | 8.2 | Translate MLIR to LLVMIR 8.0 |
| 5 | opt -O3 (riscv64) | 36.6 | 7.0 | 24.5 | InstCombine 5.6; SLPVectorizer 2.7; IndVarSimplify 1.6; LoopVectorize 1.5 |
| 6 | buddy-llc (riscv64) | 30.4 | 5.1 | 22.7 | RISC-V DAG->DAG ISel 6.5; LoopStrengthReduce 3.6; Greedy RA 2.3; MachineScheduler 1.8 |
| | **sum** | **170.3** | **58.6 (34 %)** | **101.6** | |

For these kernel sizes no single pass dominates: the largest is 6.5 ms. Tool start-up
(dynamic loading, dialect and pass registration, context creation) costs as much as about half
of the real pass work. Parsing and printing of the textual IR between the 7 processes (`Parser`
and `Output` rows) is visible in every MLIR tool. Because `MLIR_ENABLE_TIMING` only reaches the
in-process TTIR pipeline, the 2–3 ms TTIR stage is the only part a user can time without the
wrapper.

### 3.4 Upstream Triton debug environment variables (`artifacts/triton/env_checks.txt`)

| variable | effect in this backend (riscv64, 2 kernels, fresh cache) |
|---|---|
| `MLIR_ENABLE_TIMING=1` | 2 `Execution time report` blocks, one per compile, **TTIR pass manager only**: Inliner 1.1 ms, `'tt.func' Pipeline` 0.7 ms, … Total 2.4 ms. The report shows a **negative `Rest` (−15.6 %)** (see §6). |
| `MLIR_ENABLE_DUMP=1` | 34 IR dumps, all TTIR passes (Inliner, Canonicalizer, CSE, SymbolDCE, TritonCombineOps, TritonLoopInvariantCodeMotion, TritonLoopUnroll, TritonReorderBroadcast, TritonRewriteTensorDescriptorToPointer). **No dump from triton-shared-opt or buddy-opt.** |
| `LLVM_ENABLE_TIMING=1` | **0 reports**. The variable is read only in `python/src/llvm.cc` (`translate_to_asm`), which this backend does not call. |
| `TRITON_KERNEL_DUMP=1` + `TRITON_DUMP_DIR` | per kernel: `.ttir`, `.ttsharedir`, `.llir`, `.obj` |
| `TRITON_SHARED_DUMP_PATH` (backend-specific) | `tt.mlir ttshared.mlir ll.mlir ll.ir kernel-opt.ll`. Files are copied by basename, so the second kernel **overwrites** the first. Intermediate files such as `pre-llvm.mlir` are not dumped. |

---

## 4. Perfetto `trace_processor` SQL on the compiler traces

`scripts/perfetto_sql.py` uses the `perfetto` Python package 0.59.1, whose `trace_processor_shell`
is downloaded on first use. It loads six traces, each in 1 s or less, runs SQL on each, and writes
`artifacts/perfetto/perfetto_sql.md` plus one CSV per query. Every trace loads unchanged in
ui.perfetto.dev.

**Ranking llc passes from `--time-trace`** (`llc_all.trace.json.gz`, 6 llc runs, 2180 slices):

```sql
SELECT EXTRACT_ARG(arg_set_id, 'args.detail') AS pass, COUNT(*) AS n,
       ROUND(SUM(dur) / 1e6, 2) AS total_ms, ROUND(MAX(dur) / 1e6, 2) AS max_ms
FROM slice WHERE name = 'RunPass' GROUP BY pass ORDER BY total_ms DESC LIMIT 12
```

| pass | n | total_ms | max_ms |
|---|---:|---:|---:|
| RISC-V DAG->DAG Pattern Instruction Selection | 169 | 1251.6 | 162.3 |
| Greedy Register Allocator | 167 | 1158.9 | 287.9 |
| Machine Instruction Scheduler | 165 | 1115.3 | 152.9 |
| Stack Slot Coloring | 18 | 106.4 | 35.2 |
| Loop Pass Manager | 109 | 44.5 | 5.5 |

This agrees with the `-time-passes` totals in §2.6 (1.250, 1.161 and 1.115 s), which were taken
in the same run.

**Ranking MLIR passes from the action profile** (`mlir_actions_all.trace.json.gz`, 14 MLIR runs,
44 192 slices). Here the pass name has to be parsed out of the action description:

```sql
SELECT STR_SPLIT(EXTRACT_ARG(arg_set_id, 'args.desc'), '`', 3) AS pass,
       COUNT(*) AS n, ROUND(SUM(dur) / 1e6, 2) AS total_ms
FROM slice WHERE name = 'pass-execution' GROUP BY pass ORDER BY total_ms DESC LIMIT 10
```

| pass | n | total_ms |
|---|---:|---:|
| EmptyTensorEliminationPass | 4 | 1099.0 |
| OneShotBufferizePass | 4 | 1091.5 |
| mlir::detail::OpToOpPassAdaptor (nested-pipeline container) | 21 | 76.7 |
| ExpandStridedMetadataPass | 8 | 55.4 |
| CanonicalizerPass | 7 | 39.9 |

The same trace answers further questions:

* **Which invocation?** Joined through `thread_track → thread → process`: subgraph_decode
  buddy-opt 2153 ms, subgraph_prefill 233 ms, k3_kernels 103 ms.
* **How is self time split?** A sub-query on `parent_id` gives pass-execution 2348 ms,
  `apply-pattern` 140 ms (43 546 events), and `apply-conversion` 107 ms.
* **Which patterns are most expensive?** `LinalgRewritePattern<AffineForOp>` 16.4 ms
  (8274 applications), `FuncOpConversion` 9.1 ms, `CallOpLowering` 7.2 ms.

Pattern-level granularity is available only from the action profiler, not from `-mlir-timing`.

**The other traces:**

* Ninja build (`ninja_trace.json.gz`): `.buddy_import_done` 123.89 s ranks first, Stage 2 3.78 s,
  and the runtime C++ objects about 3.4 s each.
* Triton cold compile (`cold1.trace.json.gz`, three tracks: python call, backend stage, external
  tool). The query attributing each call's time to tools and to Python gives: matmul → rv64
  633.6 ms total = 170.1 ms tools + **463.5 ms Python** (`triton_key`); matmul on x86 651.3 ms =
  613.0 ms tools (`g++` 446 ms) + 38.2 ms Python.
* Triton opt and llc time traces: by self time, InstCombinePass 16.3 ms (48 slices),
  X86 ISel 13.2 ms, RISC-V ISel 8.7 ms, LoopVectorize 7.0 ms, SLPVectorizer 6.3 ms.
* Buddy frontend, py-spy Chrome trace (10 388 slices): by self time, `quantize_q4` 73.9 s.

---

## 5. Hotspots per pipeline

| pipeline | hotspot | evidence | suggested direction (not implemented) |
|---|---|---|---|
| Buddy model build | Python frontend `k3_w4`. Quantizing and packing 282 weight matrices on one thread takes 93 s, out of a 131 s build. | ninja log, `[import][time]`, cProfile, py-spy | Vectorize along the contiguous axis, run in parallel over matrices or layers, or cache the quantized weights. Correctness has to be re-checked. |
| Buddy model build | Dynamo capture (`compile_graphs`), 18 s | `[import][time]`, py-spy | A smaller share. |
| Buddy Stage 2, MLIR | One-Shot Module Bufferization, about 1 s, run **twice** (EmptyTensorElimination and OneShotBufferize) on subgraph_decode only | `-mlir-timing`, action trace, ablation | Find why the interprocedural analysis is slow on 141 calls with 56 in-place KV operands. The tool to use is `perf` on a machine that allows it. |
| Buddy Stage 2, LLVM | llc: ISel, Greedy RA (mostly Evict) and MachineScheduler, about 1.1–1.25 s each in total | `-time-passes`, `--time-trace` | Expected cost for VLEN-1024 RVV code at `-O3`. Since the build runs the 6 files in parallel, llc is not on the critical path. |
| Triton-RISCV | Per process: `triton_key()` hashing the 484 MB `libtriton.so` (≈ 380 ms on the first compile, **including cache hits**) | listener, cProfile | Strip or split `libtriton.so`, or key the hash on file size and mtime. |
| Triton-RISCV | Per kernel: 7 tool processes (≈ 110–170 ms, about 1/3 fixed start-up) plus a `g++` launcher on x86 (450 ms) | subprocess wrapper, replay, empty-input floor | Run the passes in process through the Python bindings, as upstream Triton backends do, and pre-build or cache the launcher. |

---

## 6. Limitations

* **Noise.** The host is shared, with loadavg 63–205 on 192 CPUs. Results were stabilised with
  medians of 3 (Stage 2, MLIR pass timers, Triton) or 5 (Triton replay). The single-threaded
  numpy frontend still varied from 43.6 to 147 s for `k3_w4` across 5 runs. Percentages are
  stable; absolute seconds are not.
* **No link back to PyTorch ops.** MLIR pass timing is per pass, aggregated over the operations
  that the pass anchors on. The Buddy frontend emits MLIR with **no source locations**: 0
  `loc(...)` attributes in `subgraph0_decode-w4g32.mlir`, so `--mlir-print-debuginfo` shows only
  `file.mlir:line:col`. A pass hotspot therefore cannot be traced back to a layer or op. The
  action profile names the anchor op (`on Operation builtin.module`) but not its origin. Triton
  TTIR does carry Python `file:line` locations through `--mlir-print-debuginfo`, but the timers
  do not use them.
* **Nested pass managers and double counting.**
  * The list display and the JSON include container rows (`'func.func' Pipeline`,
    `Pipeline Collection : ['func.func']`, `root`, `Total`). The action profile includes
    `OpToOpPassAdaptor` slices. All of these must be removed, or self time used, before summing.
  * llc's `-time-passes` prints nested timer groups (ISel, Register Allocation) whose timers run
    inside passes that are already counted.
  * The list display also merges passes that share a name, such as `ArithToLLVMConversionPass`,
    which runs twice.
* **Parallel timing semantics.**
  * With threading, nested pipelines report `User Time` summed across threads: 4.9 ms user
    against 0.6 ms wall for 26 functions.
  * `-mlir-disable-threading` removes the user column and serializes the work.
  * Triton's TTIR report showed a negative `Rest` (−15.6 %). This is an accounting artifact of
    the timing manager, consistent with child timers that overlap in the nested `tt.func`
    pipeline. We did not investigate it further.
  * Because Buddy passes are given as top-level flags, most of them run on the module with no
    parallelism. `-mlir-disable-threading` therefore changes almost nothing for the hot
    invocation.
* **Process boundaries.** In-tool timers miss process start-up, dynamic loading and dialect
  registration, which is 5–11.5 ms for each Triton tool. Our Stage-2 table is sequential,
  file-to-file, one tool at a time. The real build streams through pipes and runs 6 entries in
  parallel, with a wall of 3.78 s against our sequential sum of 7.81 s. The outputs are
  byte-identical.
* **Statistics.** `-mlir-pass-statistics` and `llc -stats` need an assertions build or
  `LLVM_FORCE_ENABLE_STATS`. In this release build the report is empty.
* **No `perf`.** `perf_event_open` is denied in the container, so the One-Shot analysis cost
  cannot be broken down by function. The explanation in §2.5 remains a hypothesis.
* **Profiler artifacts.**
  * py-spy samples Python stacks at 25 Hz with no native frames. numpy C time is charged to the
    calling Python function.
  * cProfile adds overhead (218 s against 134 s wall for the frontend) and attributes some
    deep `torch._dynamo` frames oddly.
  * The `--time-trace-granularity` setting drops short passes: we used 50 µs for Buddy and 10 µs
    for Triton; the default is 500 µs.
  * The MLIR JSON timing format has no timestamps, so it cannot be shown as a timeline. Only
    `--profile-actions-to` gives a timeline.
* **Scope.** All compilation ran on the x86 host. Native compile times on the RISC-V board were
  not measured, and a native compile there would run on much slower cores.

---

## 7. Verified here / Not verified (documented only)

**Verified here, on the x86 host, by running the tools:**

- Stage breakdown of the actual Buddy model build, from `.ninja_log`, converted to a Chrome trace
  and queried in Perfetto.
- Per-tool re-run of Buddy Stage 2 with the build's own `build_stages()`, producing objects
  byte-identical to the build.
- `-mlir-timing` in tree, list and `--mlir-output-format=json` (list and tree) on buddy-opt,
  mlir-opt, triton-shared-opt and mlir-translate.
- `-mlir-disable-threading` and its effect on the report.
- `--profile-actions-to`, which produces a Chrome trace that Perfetto loads.
- `-mlir-pass-statistics` gives an empty report in this build.
- `llc` and `opt` `-time-passes`, `--time-trace`, `--time-trace-file` and
  `--time-trace-granularity`.
- The ablation that isolates the One-Shot Module analysis as the MLIR hotspot.
- py-spy (`record -f chrometrace`, works in the container) and cProfile on `import_model.py`.
- Triton's `knobs.compilation.listener` (CompileTimes, `cache_hit`), cold against cache-hit
  times, and the in-memory JIT cache.
- `triton_key()` as the cost of the first `compile()` (cProfile).
- `MLIR_ENABLE_TIMING`, `MLIR_ENABLE_DUMP` (TTIR only), `LLVM_ENABLE_TIMING` (no effect),
  `TRITON_KERNEL_DUMP` and `TRITON_SHARED_DUMP_PATH`.
- Perfetto `trace_processor` 0.59.1 SQL over 6 compiler traces, including the self-time and
  join queries.

**Not verified (documented or inferred only):**

- *Why* One-Shot Module analysis is slow on subgraph_decode. This needs a `perf` or Tracy build
  of buddy-opt, and `perf` is not permitted in the container.
- `llc -stats` and MLIR pass-statistics content; both need an assertions or force-stats build.
- `LLVM_ENABLE_TIMING` on the upstream NVIDIA and AMD paths. It is read in
  `python/src/llvm.cc:411`; this is from reading the source only.
- Opening the traces in ui.perfetto.dev by hand. We loaded the same files with
  `trace_processor`, which shares its importer with the UI, but no screenshots were taken.
- Overhead of `--profile-actions-to` and `--time-trace` themselves. It was not quantified,
  because process walls with and without them are within the noise at this load.
- Compile times on the SpacemiT K3 (native RISC-V compile).
- The suggested fixes in §5 (quantize_q4 vectorization, `triton_key` caching, in-process passes).
  None of them was implemented or measured.

---

## 8. Reproduce

Run on the x86 host. The script only reads the existing builds; outputs go to `out/`, and small
copies with `$HOME` replaced by `~` go to `artifacts/`.

```bash
rsync -a expB_compiler/ host:<work dir>/
ssh host 'cd <work dir> && bash run_all.sh'        # ~8 min; SKIP_FRONTEND=1 skips ~6 min
```

The steps, with the exact commands in `run_all.sh`:

1. `env_info.sh`: versions and load.
2. Copy the MLIR inputs, `config.json` and `.ninja_log` from `build/models/deepseek_r1`.
3. `ninja_log_to_trace.py`: build stage table and Chrome trace.
4. `buddy_stages.py --repeat 3`: per-tool Stage 2, with `commands.sh` holding the exact
   command lines.
5. `buddy_pass_profile.py --repeat 3`: MLIR timing (tree, list, JSON, no-threads, statistics),
   action traces, ablation, `mlir-translate -mlir-timing`, `llc -time-passes --time-trace`.
6. `buddy_frontend_profile.sh`: `py-spy record -r 25 -f chrometrace -- python import_model.py …`
   and `python -m cProfile …` into a scratch dir, with the 2.9 GB weights deleted afterwards.
7. `triton_compile_profile.py`: 3 cold runs, 3 warm runs, 1 warm run under cProfile, and the
   env-var runs. Then `triton_summary.py`, and `triton_replay.py --repeat 5`, which replays
   every captured tool with `-mlir-timing` / `-time-passes --time-trace` and measures the
   empty-input floor.
8. `perfetto_sql.py`: SQL over 6 traces.

A few representative commands:

```bash
# MLIR pass timing on the hot Buddy invocation (from commands.sh)
buddy-opt s1_mlir-opt.mlir <passes…> -o s2.mlir -mlir-timing -mlir-timing-display=tree
buddy-opt s1_mlir-opt.mlir <passes…> -o s2.mlir -mlir-timing -mlir-timing-display=list --mlir-output-format=json
buddy-opt s1_mlir-opt.mlir <passes…> -o s2.mlir --profile-actions-to=actions.json      # Chrome trace
# LLVM codegen timing
llc s4_llvm-as.bc <llc-attrs> -code-model=large -filetype=obj -relocation-model=pic -O3 -o s5.o \
    -time-passes --time-trace --time-trace-file=llc.json --time-trace-granularity=50
# Triton: stage timing from the official listener
python -c "from triton import knobs; knobs.compilation.listener = lambda **kw: print(kw['times'], kw['cache_hit'])"
MLIR_ENABLE_TIMING=1 python …          # TTIR stage only in this backend
```

---

## 9. Files

`expB_compiler/`

* `run_all.sh`: reproduces everything.
* `RESULTS.md`: this file.
* `scripts/`:
  * `env_info.sh`
  * `ninja_log_to_trace.py`
  * `buddy_stages.py`
  * `buddy_pass_profile.py`
  * `buddy_frontend_profile.sh`
  * `triton_compile_profile.py`
  * `triton_summary.py`
  * `triton_replay.py`
  * `perfetto_sql.py`
* `artifacts/` (2.2 MB, 134 files in total; every file is under 0.4 MB):
  * `env.txt`, `run_all.log`
  * `buddy/`:
    * `build_qwen3_log_excerpt.txt`: original build log, timing lines only
    * `ninja_stage_table.md`, `ninja_trace.json.gz`
    * `stages_table.md`, `stages.json`, `commands.sh`, `stages_trace.json.gz`
    * `objects_vs_build.txt`
    * `pass_profile.md`
    * `*_buddy-opt.timing_list.json` / `*.timing_tree.{txt,json}` / `*.timing_list*.txt` /
      `*.pass_statistics.txt` / `*.ablation.txt`
    * `k3_kernels_s0_buddy-opt.timing_tree_{threaded,disable-threading}.txt`
    * `*_mlir-translate.timing.txt`, `*_llc.time_passes.txt`
    * `mlir_actions_all.trace.json.gz`, `subgraph_decode_s2_buddy-opt.actions.trace.json.gz`,
      `llc_all.trace.json.gz`
    * `frontend_pyspy.trace.json.gz`, `frontend_cprofile_top.txt`, `pyspy.log`, `cprofile.log`
  * `triton/`:
    * `summary.md`
    * `cold{1,2,3}.{json,log}`, `warm{1,2,3}.{json,log}`, `warm_cprofile.{json,log}`,
      `warm_cprofile_top.txt`
    * `cold1.trace.json.gz`
    * `env_checks.txt`, `env_MLIR_ENABLE_TIMING.excerpt.txt`
    * `replay.md`, `replay.log`
    * `*_{triton-shared-opt,buddy-opt,mlir-translate}.timing*.txt`, `*_{opt,buddy-llc}.timing.txt`
    * `triton_llvm_all.trace.json.gz`
    * `capture_matmul_rv/`: every intermediate file of the matmul → riscv64 compile
  * `perfetto/`: `perfetto_sql.md` and one CSV per query.

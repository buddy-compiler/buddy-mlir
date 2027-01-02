# Experiment B (RISC-V half): profiling Buddy Compiler's C++ runtime on a SpacemiT K3 with Linux perf

> The `artifacts/` paths below refer to the outputs of our run. They are not committed (several files exceed the 1 MB limit of the repository); they are in `buddy-profiling-artifacts.tar.gz`, linked from the pull request, and `run_all.sh` regenerates them.

Part of the survey for buddy-compiler/buddy-mlir issue #1036 ("Experiment B: Compiler or Runtime
Profiling"). Here we profile a C/C++ inference runtime on real RISC-V hardware: Buddy's `buddy-cli`
running Qwen3-1.7B (int4, w4g32 RAX package) on the 8 "AI" cores of a SpacemiT K3. We cover function-level
hotspots, PMU counters per phase, FlameGraphs, a comparison with Buddy's built-in thread-pool profile,
and profiler overhead. A stretch part checks that a timeline tracer (the Perfetto SDK) works on riscv64.
Section 10 separates what we verified on the board from what we only took from documentation.

**Summary.** All numbers below were measured on the board in this experiment unless marked otherwise.

* **PMU.**
  * One SBI `cpu` PMU covers both core types.
  * `cycles`, `instructions`, `branches` and `branch-misses` are exact in user space on X100 and A100.
  * 15 generic cache/TLB/stall events count on X100. 5 of them always read 0 on A100, and 7 are
    unsupported on both.
  * At least 12 counters run without multiplexing.
  * Raw codes 0x01-0x3f are accepted, but their meaning differs per core and has no names. We found no
    event for the IME matrix unit.
  * Overflow sampling (`perf record -e cycles:u`) works on both core types.
  * The `rvtrace` hardware branch trace records and partly decodes **without root**, but only for short
    windows (256 KB buffer limit, FIFO overruns).
* **Phases.** Over the inference window, prefill runs at IPC **0.282** and decode at **0.214**. Decode
  moves about 1.33 GB of L1D-miss traffic per token, about **30 GB/s**, i.e. it is DRAM-bound. Decode takes
  79% of the inference cycles.
* **Hotspots.**
  * The decode gate+up int4 GEMV `k3_q4_glu_m1_k2048_n6144_rms` takes **26-29%** of the cycles.
  * The LM head has the lowest IPC (0.17).
  * Thread-pool spin loops (`__kmpc_barrier`, `worker`) take about **11%**.
  * In the prefill IME step, the matrix instructions (`smt.vmadot.hp`) get about 6% of the samples, and
    the operand loads get most of the rest.
  * Over the whole process, the tokenizer (`std::_Hash_bytes`, about 20 s on one thread) is the biggest
    wall-clock hotspot.
* **Symbols.** The compiled model kernels **resolve to names**:
  * Why: the RAX loader extracts the model `.so` to `~/.buddy/rax_payload/<hash>/` as a regular,
    unstripped file, and perf reads its `.symtab`. The codegen names encode op, shape and IME use.
  * Gaps: the `.so` has no build-id and no debug info. perf.data is therefore not portable, and with the
    payload gone (`--symfs`) samples become raw offsets.
  * Call chains: frame-pointer chains are only good for one frame (`ra`), and `--call-graph dwarf` fails on
    riscv64 with this perf build.
* **Correlation.** Per-kernel shares from perf agree with Buddy's `BUDDY_THREAD_POOL_PROFILE` within
  **2.1 pp** (mean 0.8 pp).
  * Only perf sees PMU data, IPC and instruction-level hot spots, and code outside the thread pool.
  * Only the TP profile measures per-region barrier waits exactly.
  * Neither gives per-layer attribution.
* **Overhead** on decode tok/s: `perf stat` -0.8%, `perf record -F 499 -g` **-3.7%**, TP profile -0.8%.
  Sampling also inflates the measured barrier spin (3.2% of cycles at 99 Hz vs 6.3% at 1999 Hz with `-g`).
* **Stretch.** The Perfetto C++ SDK builds natively on the K3 and records a multi-threaded trace with
  per-slice PMU args. trace_processor reads it with SQL, and it also imports perf's `perf script` text
  directly. Tracy was not tried.

---

## 1. Environment

| Item | Value |
|---|---|
| Board | SpacemiT K3 Pico ITX, 31 GB RAM, 16 harts. CPUs 0-7: SpacemiT **X100** (marchid 0x8000000058000002, 2.4 GHz, VLEN 256), where processes run by default. CPUs 8-15: SpacemiT **A100** "AI cores" (marchid 0x8000000041000002, 2.0 GHz nominal, VLEN 1024, IME matrix extension). The ISA string of both includes `sscofpmf` (counter overflow interrupts and mode filtering) and `zihpm`. |
| OS, kernel | Bianbu 4.0.1, Linux 6.18.3-generic (riscv64) |
| perf | 6.18.3 (linux-tools 6.18.3-generic). Built with libdw DWARF unwinding, libpfm4 and auxtrace; without libunwind, libpython or libperl. FlameGraph at commit 41fee1f. |
| Permissions | Normal user, no root. `perf_event_paranoid=2`, so only user-space events of our own processes are allowed (perf adds `:u` to every event). `kptr_restrict=1`. |
| Workload | `buddy-cli-0.1.7.riscv64`: Buddy-MLIR release v0.1.7 (a848378) runtime, cross-compiled. Model: `qwen3_1p7b_k3_w4g32.rax` (Qwen3-1.7B, int4 weights with group size 32, prefill on the IME matrix unit, built with a local 31-line patch that adds dense Qwen3 to the w4g32 path). Greedy decoding on 8 A100 threads. |
| Prompt | `prompts/buddy_458.txt`: exactly 458 buddy-cli tokens, chat template included. `--max-tokens 586` gives 128 decode steps, and `--max-tokens 459` gives the prefill plus 1 step. |
| Load | The board is shared by about 9 users. Before and after every run we log the 1-min load average and every process above 5% CPU (`state.log` in each step's directory). During our runs the load average was 3-6. This number counts our own 8 spinning pool threads (Buddy's pool threads busy-wait). No other user's process was above 5% CPU in any snapshot. |

### How the workload is run and gated

* **A100 cores.** A process can run on the A100 cores only after it writes `0` to
  `/proc/set_ai_thread` and then calls exec. Without this, the VLEN mismatch causes stack smashing. We run
  `perf ... -- ./ai_exec.sh buddy-cli ...` (`ai_exec.sh` = `echo 0 > /proc/set_ai_thread && exec "$@"`).
  This puts only the workload on CPUs 8-15, while perf itself stays on the X100 cores.
  `perf report --sort cpu` on `--sample-cpu` recordings confirms that all samples come from CPUs 8-15
  (`artifacts/sweep/report_cpu_*.txt`). The alternative, `ai perf record ...`, makes perf an AI process
  too. Section 7 compares the two.
* **Inference window.** One buddy-cli run takes 25-35 s. Weight loading takes 2-6 s, depending on the
  page cache. The tokenizer then takes about **20 s** of single-threaded time for the 458-token prompt
  (see 4.1), and prefill + decode take only about 7.6 s after that. For steps 2-5 the scripts therefore
  start perf with its events disabled (`-D -1 --control fifo:ctl`). They enable the events when buddy-cli
  gets its second thread, because the Buddy thread pool starts at the first parallel region, i.e. at the
  start of the prefill. They disable the events when buddy-cli prints `[Total time]` (`gated()` in
  `scripts/common.sh`). Our first attempt enabled on the `KV cache:` log line instead. That line is printed
  before the tokenizer, so the counters included the 20 s of tokenization. The gate misses about 0.2 s of
  single-threaded prefill setup that runs before the first parallel region: buddy-cli reports 1.76 s of
  prefill, while the parallel part is about 1.55 s.

---

## 2. Step 1: PMU discovery, X100 vs A100 (`scripts/pmu_discover.sh`, `artifacts/pmu/`)

The K3 exposes **one** `cpu` PMU (type 4, the SBI PMU driver) for all 16 harts. Its format is
`event=config:0-55` (raw event) and `firmware=config:62-63` (SBI firmware events). It also exposes
`rvtrace` (type 9), plus the usual `software`, `tracepoint`, `kprobe` and `breakpoint`. Because both core
types share one PMU, perf cannot tell that X100 and A100 are different microarchitectures. The same event
code is programmed on whichever core the task runs on, so results must be read per core type. `perf list`
shows the generic hardware and cache events and no vendor events: perf has no pmu-events JSON for these
cpuids (`0x710-0x8000000058000002-*` and `0x710-0x8000000041000002-*`).

Calibration program: `scripts/pmu_test.c`. It has three modes:
* `alu`: a loop of 6 instructions with 1 branch, checked with objdump.
* `stream`: a 256 MiB memset, then a sweep with a 64 B stride (4.19 M cache lines).
* `branch`: a random 50/50 branch driven by a xorshift.

Each event was counted alone (`perf stat -e <ev>:u`) under `taskset -c 0` (X100) and
`ai taskset -c 8` (A100).

| event (`:u`) | X100 alu (50 M iter) | X100 stream | X100 branch (20 M) | A100 alu | A100 stream | A100 branch | verdict |
|---|---|---|---|---|---|---|---|
| cycles | 150,217,426 | 107,482,695 | 226,663,226 | 200,292,698 | 220,816,023 | 220,312,199 | **works on both**. The alu loop gives IPC 2.00 on X100 and 1.50 on A100. |
| instructions | 300,102,553 | 63,083,120 | 220,102,631 | 300,101,607 | 31,624,861 | 220,101,677 | **exact on both** (expected 6 x 50 M = 300 M) |
| branches | 50,016,046 | 12,598,971 | 40,016,042 | 50,015,889 | 6,307,365 | 40,015,894 | **exact on both** |
| branch-misses | 1,891 | 2,000 | 10,070,819 | 2,877 | 2,846 | 10,003,089 | **works on both** (50% of the 20 M random branches) |
| stalled-cycles-frontend | 75,156,607 | 82,178,180 | 19,626,000 | 78,235 | 969,131 | 21,530,691 | counts, but semantics differ by core (X100: 50% "frontend stall" in a loop running at IPC 2) |
| stalled-cycles-backend | 113,372,915 | 8,105,331 | 166,901,675 | 138,092 | 193,389,344 | 20,127,757 | counts. On A100 it looks plausible (88% for the DRAM stream); on X100 it does not. |
| L1-dcache-loads | 31,103 | 16,808,391 | 106,021 | 28,785 | 67,136,978 | 32,432 | counts on both. The meaning of vector accesses is unknown. |
| L1-dcache-load-misses | 1,934 | 5,073 | 1,813 | 1,246 | **4,195,588** | 1,237 | A100: exactly 1 per 64 B line of the stream. X100: about 0, because its L1 prefetcher covers the stream (see the next rows). |
| L1-dcache-stores | 14,466 | 17,315,781 | 103,454 | 11,373 | 6,621,063 | 16,241 | counts on both |
| L1-dcache-store-misses | 198 | 272 | 194 | 361 | 417 | 395 | counts (low for the memset; semantics unknown) |
| L1-dcache-prefetches / -prefetch-misses | 593 / 518 | **4,193,160 / 4,193,256** | 613 / 552 | 0 / 0 | 0 / 0 | 0 / 0 | **X100 only** (1 prefetch per line); always 0 on A100 |
| L1-icache-loads / -load-misses | 113.3 M / 1,007 | 94.8 M / 1,132 | 208.6 M / 1,023 | 150.2 M / 1,268 | 27.7 M / 1,412 | 208.5 M / 1,260 | count on both |
| dTLB-loads, dTLB-stores, iTLB-loads | 31 K, 14 K, 150 M | 16.8 M, 17.3 M, 106 M | | **0, 0, 0** | **0, 0, 0** | **0, 0, 0** | X100 only. On X100, dTLB-loads equals L1-dcache-loads and iTLB-loads is close to cycles, which suggests aliased mappings. |
| dTLB-store-misses / iTLB-load-misses | 77 / 137 | 158,693 / 152 | 92 / 126 | 96 / 394 | 196,705 / 66,034 | 138 / 403 | count on both |
| cache-references, cache-misses, LLC-loads, LLC-load-misses, dTLB-load-misses, bus-cycles, ref-cycles | n/s | n/s | n/s | n/s | n/s | n/s | **not supported** ("The cache-misses:u event is not supported") |

Other PMU facts (verified):
* **Counters.** A group of `cycles`, `instructions` and 9 programmable events was always fully counted on
  both core types. 12 events without a group showed no multiplexing (100% enabled time). So at least 12
  counters can run at once, which is enough to count all 13 events of step 2 in one run without
  multiplexing (step 2 logged 100% counting time).
* **Raw events.** We scanned `r1`..`rff` with `:u`. Codes 0x01-0x3f are accepted on both cores (50 of them;
  0x0d-0x0f, 0x1d, 0x23, 0x2a, 0x2c, 0x2e-0x31, 0x39 and 0x3e are refused), and 0x40-0xff always print
  `<not counted>` (the firmware refuses them). 42 codes are non-zero on X100 and 32 on A100, and many
  differ between the cores:
  * r1 = branches and r1f = instructions on both.
  * r1c = about cycles on X100 but 0 on A100.
  * r3c = about branches on A100 but about 0 on X100.
  * r24 = about cycles on A100 (alu) but small on X100.

  Without vendor documentation the raw codes have no names. In particular, **none of them can be
  identified as an IME (matrix) or vector event** (`artifacts/pmu/raw_scan.csv`).
* **SBI firmware events** (`cpu/firmware=2,event=N/u`) work on both core types. Event 4 (illegal
  instruction traps) counts 1 per run of the test program; the others are 0.
* **Sampling** (overflow interrupt, `sscofpmf`) works for hardware events on both core types.
  * `cycles:u -c 1000003` gave 600 samples on X100 and 800 on A100. Both match cycles/period, and all
    samples are in `main`.
  * `instructions:u`, `branch-misses:u`, `L1-dcache-loads:u` and `L1-dcache-load-misses:u` also produce
    samples. The A100 L1D-miss case gave 4 K samples at a period of 1009.
  * The software `cpu-clock:u` timer works too (`artifacts/pmu/sampling.txt`).
  * So `perf record -e cycles:u` gives real PMU-based sampling on both core types. The user-only
    restriction is the main limitation.
* **rvtrace** is the hardware instruction trace. Each hart has a `riscv,trace-encoder`. Funnels,
  ATB bridges and CoreSight TMC ETF/ETR sinks (`tmc_etf0`, `tmc_etr0`) are attached. The encoder runs in
  `instmode btm` (branch trace messages), and its perf format fields (`cycacc`, `timestamp`, `retstack`,
  `branch_broadcast`, `contextid`, `sinkid`, `configid`) mirror ARM CoreSight ETM.
  * The task brief expected a permission error. **There was none**: as a normal user,
    `perf record -e rvtrace//u -- ./pmu_test alu 1000` recorded a 128 KB AUX buffer, flagged as truncated.
  * `perf report -D` shows the encoder messages, e.g. `DirectBranch TCODE[6]=3 SRC[12]=0x7 ICNT[6]=0x8`.
  * `perf script` decodes them into branch samples (`branches:u: 3f9f039fea => 3f9f039ff4` in
    `ld-linux-riscv64-lp64d.so.1`). Many `RISC-V Trace: A FIFO overrun ...` and
    `Message must start from MSEO='00'` errors appear, and only the start of the dynamic loader fits in
    the buffer.
  * `perf stat -e rvtrace//u` prints `<not counted>`, which is expected for an AUX-only PMU.
  * So collection and a partial decode work without root on this kernel. A follow-up with a larger buffer
    and an address filter is in section 8.3.

---

## 3. Step 2: perf stat, whole inference and per phase (`scripts/perf_stat_phases.sh`, `artifacts/stat/`)

Command (gated as described in section 1; perf runs on the X100 cores):

```sh
perf stat -D -1 --control fifo:ctl -x, -o stat_586_1.csv \
  -e task-clock,cycles:u,instructions:u,branches:u,branch-misses:u,L1-dcache-loads:u,L1-dcache-load-misses:u,\
L1-dcache-stores:u,L1-icache-load-misses:u,iTLB-load-misses:u,dTLB-store-misses:u,stalled-cycles-frontend:u,\
stalled-cycles-backend:u -- ./ai_exec.sh buddy-cli --model qwen3_1p7b_k3_w4g32.rax --prompt "$(cat prompts/buddy_458.txt)" --max-tokens 586
```

The phase split comes from two runs each of `--max-tokens 459` (prefill + 1 step) and `586`
(prefill + 128 steps), alternating. Prefill is taken as the 459 run, and decode as 586 minus 459, i.e.
127 steps. All 13 events were counted 100% of the time (no multiplexing). The two repeats of each
configuration differ by:
* at most 1% in cycles, instructions and the L1D events;
* 1-2% in branches;
* 3-6% in frontend stalls and icache misses;
* up to 89% in iTLB misses, which are unstable.

`phase_ipc.py` computes the table (`stat_*.csv`):

| per phase (sum over the 8 pool threads) | prefill (458 tokens) | decode (127 steps) | whole inference |
|---|---|---|---|
| task-clock (thread-s) | 13.63 | 44.60 | 58.23 |
| cycles:u | 23.74 G | 79.60 G | 103.35 G |
| instructions:u | 6.70 G | 17.01 G | 23.71 G |
| **IPC** | **0.282** | **0.214** | **0.229** |
| cycles / task-clock | 1.74 GHz | 1.78 GHz | 1.77 GHz |
| branch-miss rate | 0.17% | 0.04% | 0.07% |
| L1-dcache-load-misses per 1000 instr. | 81.4 | 155.0 | 134.2 |
| L1-dcache load miss ratio | 44.5% | 40.1% | 40.8% |
| stalled-cycles-backend / cycle | 0.756 | 0.816 | 0.802 |
| stalled-cycles-frontend / cycle | 0.016 | 0.016 | 0.016 |
| iTLB-load-misses (unstable) / dTLB-store-misses | 1.37 M / 1.76 M | 0.85 M / 0.17 M | 2.22 M / 1.93 M |

Interval mode (`perf stat -I 100`, same gate) shows the time course (`artifacts/stat/interval_timeline.svg`
and `.png`):
* All 8 threads are busy the whole time (8.0 CPUs). Buddy's pool threads spin instead of sleeping.
* IPC starts at about 0.30-0.36 and falls to about 0.22 during prefill, while L1D misses per k-instruction
  rise from about 50 to 90. Later prefill chunks spend more time in attention over a longer KV context.
* Decode is flat at IPC about 0.21. The interval run (5 events) reads about 135 L1D misses per
  k-instruction. The two 13-event runs read 155 and agree to 0.0%. We did not resolve whether the event set
  or the run causes this 13% difference.

Reading the numbers:
* **Decode is memory-bound.** 2.64 G L1D load misses in 127 steps is 20.8 M per step. At 64 B per line that
  is 1.33 GB per step. The 1.33 GB is close to the weight + KV bytes a step must read: about 0.97 GB of
  int4 weights including the 175 MB LM head, plus about 0.1 GB of f32 KV cache. At 43.9 ms per step this
  is **about 30 GB/s**. That is the DRAM read ceiling we measured on this board in an earlier bandwidth test
  (not part of this deliverable). This
  conversion assumes that the A100 `L1-dcache-load-misses` event counts 64 B line refills. The stream test
  in section 2 supports this (exactly 1 miss per line), but vector-load semantics are not documented.
* **Spin loops inflate IPC.** IPC is the IPC of everything the 8 threads execute, including the pool spin
  loops (`worker` at IPC 0.40, `__kmpc_barrier` at 0.24). Per-symbol IPC from leader sampling (section 5.3)
  is the useful number.
* **Prefill on the IME unit is not compute-bound either.** IPC is 0.28, backend stalls are 76% of cycles
  and the L1D misses are high. This agrees with an earlier experiment on this board (not part of this
  deliverable) that found prefill using only 3-7% of the IME int8 peak.

---

## 4. Step 3: perf record, hotspots (`scripts/perf_record.sh`, `artifacts/record/`)

Main recording (gated; perf on the X100 cores):

```sh
perf record -D -1 --control fifo:ctl -e cycles:u -F 499 -g --sample-cpu -o fp.data -- \
  ./ai_exec.sh buddy-cli --model qwen3_1p7b_k3_w4g32.rax --prompt "$(cat prompts/buddy_458.txt)" --max-tokens 586
perf report -i fp.data --stdio --no-children --sort dso,sym -n
```

This gave 29,472 samples over 7.54 s (499 Hz x 8 threads), 2.4 MB of perf.data. `--sort cpu` puts
every sample on CPUs 8-15, about 12.5% each (`report_fp_cpu.txt`). Weighted by period:

| # | share of cycles:u | symbol | what it is |
|---|---|---|---|
| 1 | 26.3% | `k3_q4_glu_m1_k2048_n6144_rms__tile` | decode gate+up projection (int4 GEMV, RMSNorm fused), RVV `vwmacc` |
| 2 | 10.4% | `k3_attn_m1_h16_kv8_d128_c1024_qkn..omp_par` | decode attention (16 heads, 8 KV heads, f32 KV) |
| 3 | 10.4% | `k3_q4_plain_m1_k2048_n151936_rms__tile` | decode LM head (N = 151,936) |
| 4 | 9.3% | `k3_q4_plain_m1_k6144_n2048_res__tile` | decode down projection (+ residual) |
| 5 | 8.9% | `k3_ime_hp_step` | prefill IME matrix step (called by every `*_m64_*_ime*__tile`) |
| 6 | 7.6% | `k3_q4_multi_m1_k2048_n2048_1024_1024_rms__tile` | decode fused QKV projection |
| 7 | 5.6% | `__kmpc_barrier` | Buddy thread pool: barrier spin |
| 8 | 5.1% | `worker` | Buddy thread pool: idle spin (between regions, and after a thread's share is done) |
| 9 | 2.7% | `k3_q4_plain_m1_k2048_n2048_res__tile` | decode o-projection (+ residual) |
| 10 | 2.1% | `k3_attn_m64_..._ime..omp_par.5` | prefill attention (IME), one of its regions |
| 11-13 | 1.4 / 1.3 / 1.0% | `k3_q4_glu_m64_..._ime_rms__tile`, `k3_attn_ime_qk`, `k3_attn_ime_pv` | prefill GEMM tile and IME attention helpers |
| | 0.9% | (no user frame) | samples with an empty user call chain |
| | 0.5% / 0.4% | `expf` (libm), libc | softmax exp, memcpy etc. |

By DSO: `deepseek_r1_model.so` (the compiled model) 97.95%, libm 0.46%, libc 0.38%, ld.so 0.17%
(`__tls_get_addr`), runner `.so` 0.08%, libstdc++ 0.02%. By phase, decode is 78.6% of the cycles in the
window and prefill 21.4%. By category (`analysis_fp.md`):

| category | prefill | decode | all |
|---|---|---|---|
| kernel compute (incl. IME helpers, expf) | 91.8% | 86.1% | 87.3% |
| pool barrier spin (`__kmpc_barrier`) | 5.6% | 5.6% | 5.6% |
| pool idle / tail spin (`worker`) | 1.7% | 6.1% | 5.1% |
| pool join (`__kmpc_fork_call`, thread 0) + other pool | 0.2% | 0.1% | 0.2% |
| serial graph code, libc/libm/ld.so, no frame | 0.6% | 2.0% | 1.8% |

The cross-checks agree:
* The software timer (`-e cpu-clock:u -F 499`, `report_clk_dso_sym.txt`) gives the same ranking within
  about 1 pp: glu 24.5%, down 11.4%, LM head 10.8%, IME step 9.2%, attention 8.5%, barrier 6.2%,
  worker 5.9%.
* The DWARF recording at 49 Hz (2,859 samples) does too: 26.1 / 12.0 / 10.8 / 9.5 / 9.0%.

### 4.1 Whole process, not gated: the tokenizer is the biggest wall-clock hotspot

`perf record -e cycles:u -F 99 -g` over the whole 30.4 s run (`report_whole_dso_sym.txt`,
`flame_whole.svg`) puts **`std::_Hash_bytes` (libstdc++) first with 21.4%** of all user cycles of the
process, plus 3.4% in `std::_Hashtable<std::string, ...>::find` in `deepseek_r1_runner.so` (its `ra`
caller). These are the vocabulary lookups of the tokenizer. `Text::tokenizeDeepSeekR1`, which Qwen3 reuses,
tries every substring. It runs for about 20 s on one thread, between the `KV cache:` log line and the first
parallel region. That is longer than prefill and decode together (7.4 s), and buddy-cli's own `[Prefill]`
timer does not include it. The weight loading (2-6 s) is mostly kernel I/O and page faults, which
`:u`-only sampling cannot see.

---

## 5. Symbols, call graphs, IPC per symbol, instruction level, FlameGraphs

### 5.1 Do the compiled model kernels resolve to symbol names? Yes, and here is why

All Buddy codegen kernels appear by name in `perf report`, for example
`k3_q4_glu_m1_k2048_n6144_rms__tile`, `k3_attn_m1_h16_kv8_d128_c1024_qkn..omp_par` and
`k3_ime_hp_step`. So do the thread-pool functions (`worker`, `__kmpc_barrier`, `__kmpc_fork_call`).
The chain that makes the names work:

1. **The RAX loader extracts to a real file.** A `.rax` package embeds the model `.so`, the runner plugin,
   the MLIR runtime libraries and the weights as payload entries. `ModelManifest::loadFromRax`
   (`runtime/include/buddy/runtime/core/ModelManifest.h`) writes them once to a per-user cache,
   `$HOME/.buddy/rax_payload/<std::hash(rax path : size : mtime)>/`. `BUDDY_RAX_PAYLOAD_DIR` overrides the
   location, and the cache is reused while size and mtime match. The runtime then `dlopen()`s
   `deepseek_r1_model.so` from there. The Qwen3 package reuses the DeepSeek-R1 runner, which explains the
   file name. Because this is a regular file and not a memfd or an anonymous JIT buffer, perf records a
   normal `PERF_RECORD_MMAP2` with the path, and `perf report` can open the file later.
2. **The model `.so` is not stripped.** It keeps a `.symtab` with 218 defined symbols, 173 of them
   functions:
   * the kernel entry points `k3_*`;
   * their outlined bodies (`*__tile`, plus `*..omp_par[.N]`, the OpenMP-outlined regions that Buddy's
     thread pool runs; one kernel can have several numbered regions);
   * the graph functions `forward_prefill`, `forward_decode`, `subgraph0_*`;
   * the thread pool.

   It also has 167 RISC-V ISA mapping symbols (`$xrv64i2p1_m2p0_..._xsmtvdotii1p0`). perf ignores
   these, as it should; `nm` users have to filter them out.
3. **Kernel names carry semantics.** The codegen names each kernel after its op, its shapes and its fused
   epilogue. For example, `k3_q4_glu_m1_k2048_n6144_rms` is an int4 gate+up projection with M=1, K=2048,
   N=6144 and a fused RMSNorm; `_ime` marks the IME (matrix unit) variant. So a perf symbol already says
   which operator, which shape and whether the matrix unit was used, without any extra mapping.

What is missing, and the consequences we checked:

* **No GNU build-id.** Neither the model `.so` nor the runner `.so` has a build-id note (`readelf -n` prints
  nothing). buddy-cli and the system libraries do have one. `perf buildid-list` therefore prints an empty
  id for the two Buddy libraries (`artifacts/record/buildids_fp.txt`). Without a build-id,
  `perf buildid-cache`, `perf archive` and debuginfod cannot store or look up these libraries. perf then
  resolves symbols only through the recorded path.
* **Analysis on another machine, or after the cache is gone, loses the names.** We re-ran `perf report`
  with `--symfs=/nonexistent` to simulate a missing payload. Every model sample then shows as a raw offset,
  e.g. `deepseek_r1_model.so [.] 0x00000000000a3e12` (`artifacts/record/report_fp_nosymfs.txt`). The
  payload directory also changes whenever the `.rax` is re-packed (new mtime gives a new hash). Old
  perf.data files need the old directory.
* **No debug info** (no `.debug_*`). So there is no source line or MLIR location for a hot instruction.
  `perf annotate` still works at the instruction level through objdump (5.4).
* **Not stripped by luck, not by policy.**
  * Exported (`T`, also in `.dynsym`): 61 functions, the kernel entry points and most `__tile` bodies.
  * Local (`t`): 112 functions, among them every `..omp_par` region (e.g. the decode attention, 10% of
    the cycles) and the thread-pool functions (`worker`, `__kmpc_barrier`: 11%).
  * `strip` would remove the local names. Nothing in the package build guarantees that the symbols
    stay.

Fixes, in order of effort. Only the first is verified here; the rest come from documentation and have not
been tried:
* (a) Keep the payload directory, or point `perf report --symfs=<dir>` at a copy with the same absolute
  layout. Verified by the negative test above.
* (b) Link the model and runner `.so` with `-Wl,--build-id` (supported by ld.lld and GNU ld). With a
  build-id, `perf buildid-cache -a deepseek_r1_model.so` / `perf archive` make perf.data self-contained
  across machines and repackaging.
* (c) Emit line tables (`-gline-tables-only`, or LLVM debug info from MLIR locations) so `perf annotate`
  and `perf report --sort srcline` can point at the generating op.
* (d) For a JIT path (MLIR `ExecutionEngine`), which Buddy's AOT RAX flow does not use, perf needs
  `/tmp/perf-<pid>.map` or jitdump. LLVM's `PerfJITEventListener` / MLIR's
  `ExecutionEngineOptions::enablePerfNotificationListener` provide this.
* (e) Give the thread-pool region (`..omp_par`) the name of its kernel in a perf map or a trace event, so
  that any tool can join region, kernel and layer. See section 6.

### 5.2 Call graphs: frame pointers mislead, DWARF unwinding fails, one frame (ra) is usable

* **`-g` (frame pointers).** The MLIR/LLVM-generated kernels and the thread pool do not keep a frame
  pointer chain. perf's riscv user unwinder takes the sample pc, then the `ra` register, then follows
  `s0`/fp. The result is a mix:
  * The 2nd frame, from `ra`, is the real caller **when the sampled function is a leaf**, for example
    `k3_ime_hp_step` called from `k3_q4_glu_m64_k2048_n6144_ime_rms__tile` and the other IME tiles.
  * Deeper frames are garbage. The FP FlameGraph `flame_fp.svg` shows `expf` as the parent of the
    attention region and `[unknown]` / `[deepseek_r1_model.so]` roots.

  The depth histogram of the 29.5 K samples: 50% have only the leaf, 30% have 2 frames and 20% have
  3-4 frames. `perf report --children` therefore credits `expf` with 10.8% and
  `_mlir_ciface_buddy_spacemit_tcm_here` with 5.9% as "parents" (`report_fp_callgraph.txt`).
* **`--call-graph dwarf,16384`** records the user stacks fine: 45.7 MB for 2.9 K samples at 49 Hz. The
  model `.so` also has `.eh_frame` (5.2 KB). But **every** sample fails to unwind with
  `Fail to find SP register for arch riscv64, returns 0` / `Fail to find IP register for arch riscv64,
  returns 0` (19,676 + 2,859 messages in `report_dwarf.warn`, not copied). Only leaf frames are left, the
  same as without call graphs. The message comes from perf's arch register lookup for the libdw unwinder,
  and this perf build has no libunwind. We did not check whether a perf built with `LIBUNWIND=1`, or a
  newer perf, unwinds riscv64 correctly.
* **Workaround used in `analyze_perf.py`:**
  * Leaf helpers (`k3_ime_hp_step`, `k3_attn_ime_qk/pv`, `expf`, `sincosf`) are attributed to the kernel
    in their `ra` frame.
  * Pool spin samples (`__kmpc_barrier`, `__kmpc_fork_call`, `worker`) are attributed **by time**. All 8
    pool threads run the same parallel region, so a spin sample at time t belongs to the kernel of the
    nearest-in-time kernel sample on any thread (window 1 ms). At 499 Hz x 8 threads there is a kernel
    sample about every 0.25 ms. Regions shorter than that (the 0.09 ms o-projection, for example) are
    blurred with their neighbours.
  * This reconstruction is what makes the per-kernel table in section 6 possible. A Buddy build with
    `-fno-omit-frame-pointer` (LLVM `"frame-pointer"="all"`) would make `-g` exact. We did not verify
    that.

### 5.3 IPC per symbol (leader sampling)

`perf record -e '{cycles:u,instructions:u}:S' -F 499` samples on cycles and reads the instruction count at
each sample, which gives IPC per symbol (`report_ipc_group.txt`, `analysis_fp.md`). Overall IPC in the
window is 0.248.

| symbol | cycles | instr. | IPC |
|---|---|---|---|
| `k3_q4_glu_m1_k2048_n6144_rms__tile` (decode gate+up) | 25.3% | 24.4% | 0.238 |
| `k3_q4_plain_m1_k2048_n151936_rms__tile` (LM head) | 10.7% | 7.1% | **0.166** |
| `k3_q4_plain_m1_k6144_n2048_res__tile` (down) | 9.8% | 9.5% | 0.240 |
| `k3_attn_m1_..._qkn..omp_par` (decode attention) | 9.5% | 9.8% | 0.254 |
| `k3_ime_hp_step` (prefill IME) | 9.0% | 10.5% | 0.290 |
| `k3_q4_multi_m1_..._rms__tile` (QKV) | 7.8% | 7.9% | 0.250 |
| `__kmpc_barrier` (spin) | 6.6% | 6.5% | 0.242 |
| `worker` (spin) | 5.5% | 8.9% | **0.397** |
| `k3_attn_ime_qk` / `k3_attn_ime_pv` (prefill attention, IME) | 1.2% / 0.9% | 0.7% / 0.4% | 0.137 / 0.104 |

All decode GEMVs run at IPC 0.24-0.25, which is what a DRAM-bound stream looks like. The LM head is lower
(0.17): it is the largest single weight stream, 175 MB per token. The idle spin loop has the highest IPC,
so whole-program IPC is not a measure of useful work. The IME attention helpers run at about 0.1-0.14.

### 5.4 Instruction level (`perf annotate`, `annotate_*.txt`)

perf annotate uses the board's objdump, which decodes the SpacemiT IME extension.
* **`k3_ime_hp_step`**:
  * The matrix instructions appear as `smt.vmadot.hp v30,v18,v5,v1,0,i8`. Each takes only 0.6-1.6% of the
    function's samples, about 5-6% together.
  * The biggest shares sit right after vector loads: 22% + 13% on the `vmv1r.v` instructions after
    `vle8.v`, 22% on the `vsetvli` after `vl4re16.v`, and 10% after `vl8r.v`. Samples skid onto the instruction after a
    stalled one.
  * So the IME step waits on its operand loads, not on the matrix unit. This is consistent with the low
    IME utilization of the prefill.
* **`k3_q4_glu_m1_k2048_n6144_rms__tile`** (decode):
  * The loop is a `vwmacc.vx` (vector x scalar) multiply-accumulate fed by scalar `lb` loads.
  * Two `lb` instructions carry 12.5% and 11.6% of the samples; each `vwmacc.vx` carries 2-5%.
  * The samples gather at loads, as expected for a memory-bound kernel.

This is the level where perf separates IME code from RVV code. Sampling cannot say how busy the matrix unit
is: no PMU event for it is known (section 2).

### 5.5 FlameGraphs (`artifacts/record/*.svg`)

* `flame_kernels.svg` (**the useful one**): `phase > kernel > leaf symbol`. The kernel level is
  reconstructed with the ra/time attribution of 5.2. Generated with
  `analyze_perf.py --folded-prefix` and `flamegraph.pl --countname cycles`.
* `flame_fp.svg`: from `perf script | stackcollapse-perf.pl` with the frame-pointer chains as perf unwound
  them. It shows the false parents described in 5.2 and is kept as evidence.
* `flame_dwarf.svg`: DWARF recording, leaf frames only.
* `flame_whole.svg`: the whole process, not gated, with the tokenizer's `std::_Hash_bytes` tower.
* Folded stacks: `*.folded`. Raw samples: `script_fp.txt.gz` (custom fields with period),
  `script_fp_default.txt.gz` (default `perf script` format), `script_ipc.txt.gz`, `script_dwarf.txt.gz`.
  The perf.data files are not copied. The DWARF one is 45.7 MB; fp.data is 2.4 MB and can be regenerated
  with `perf_record.sh`.

---

## 6. Step 5: perf vs Buddy's thread-pool profile (`analyze_perf.py`, `artifacts/analysis_fp.md`)

`BUDDY_THREAD_POOL_PROFILE=1` makes `BuddyThreadPool.c`, which is linked into the model `.so`, time every
parallel region. For each region function it records wall time on thread 0, the call count, the gap since
the previous region, and the barrier-wait time summed over threads. It prints these as `.so+0xOFF` when the
library is unloaded. We name the offsets with `nm` of the extracted `.so` (they are exactly the
`*..omp_par[.N]` symbols) and merge the numbered regions of one kernel. The perf side is `fp.data` from
section 4, with pool spin samples attributed to kernels by time (5.2). The two come from different runs of
the same workload.

TP profile run: prefill 1.749 s, decode 22.73 tok/s. Header: `7.214 s from the first region to the last,
6.831 s in regions, 0.383 s in the gaps between them, 1.342 thread-s barrier waits`.

| kernel (shape-named by the codegen) | phase | calls | TP wall ms | **TP share** of region time | TP barrier / (8 x wall) | **perf share** (kernel + its spin) | perf spin share: barrier+join / idle-tail |
|---|---|---|---|---|---|---|---|
| `k3_q4_glu_m1_k2048_n6144_rms` | decode | 3584 | 1920.1 | **28.1%** | 2% | **29.0%** | 5% / 4% |
| `k3_q4_plain_m1_k6144_n2048_res` (down) | decode | 3584 | 908.1 | **13.3%** | 2% | **11.2%** | 9% / 6% |
| `k3_q4_plain_m1_k2048_n151936_rms` (LM head) | decode | 128 | 811.3 | **11.9%** | 1% | **11.1%** | 1% / 5% |
| `k3_attn_m1_h16_kv8_d128_c1024_qkn` | decode | 3584 | 723.0 | **10.6%** | 5% | **12.4%** | 6% / 7% |
| `k3_q4_multi_m1_k2048_n2048_1024_1024_rms` (QKV) | decode | 3584 | 612.3 | **9.0%** | 2% | **9.2%** | 7% / 9% |
| `k3_q4_glu_m64_k2048_n6144_ime_rms` | prefill | 672 | 455.1 | **6.7%** | 2% | **6.3%** | 3% / 1% |
| `k3_attn_m64_h16_kv8_d128_c1024_qkn_ime` | prefill | 672 | 452.7 | **6.6%** | 2% | **5.4%** | 4% / 1% |
| `k3_q4_plain_m1_k2048_n2048_res` (o-proj) | decode | 3584 | 318.5 | **4.7%** | 3% | **3.4%** | 12% / 7% |
| `k3_q4_plain_m64_k6144_n2048_ime` | prefill | 672 | 271.1 | **4.0%** | 4% | **3.6%** | 8% / 1% |
| `k3_q4_multi_m64_k2048_n2048_1024_1024_ime_rms` | prefill | 672 | 168.8 | **2.5%** | 4% | **2.5%** | 7% / 2% |
| `k3_q4_plain_m64_k2048_n2048_ime` | prefill | 672 | 102.6 | **1.5%** | 5% | **1.9%** | 10% / 2% |
| `subgraph0_prefill` (graph-level regions) | prefill | 520 | 80.8 | **1.2%** | 2% | **1.5%** | 10% / 13% |

**Agreement.**
* The per-kernel shares agree within 2.1 pp (mean absolute difference 0.8 pp).
* The order of the top kernels is the same, except within the 10-13% group (down, LM head, attention).
  That is where the time attribution blurs short neighbouring regions: the decode o-projection takes
  0.09 ms per call and attention 0.20 ms, close to the 0.25 ms spacing of the samples.
* `calls` also checks the structure: 3584 = 28 layers x 128 decode steps; 128 LM-head calls; 672 prefill
  calls = 28 layers x 8 chunks x 3 regions per kernel.
* Both tools rank the decode gate+up GEMV first, with 28-29% of the inference.

**Disagreement: barrier time.**
* TP measures 1.34 thread-s of barrier waits, 2.3% of the 57.7 thread-s window.
* perf finds `__kmpc_barrier` in 5.6% of the cycles at 499 Hz.
* The sampling-rate sweep in section 7 shows that much of the difference is caused by perf itself.

What each source sees, and what it misses:

| | perf (sampling + PMU) | Buddy thread-pool profile |
|---|---|---|
| Scope | Everything in user space: kernels, pool, graph code, tokenizer, sampler, libc. No kernel mode under `paranoid=2`. | Only the parallel regions, plus the gaps between them as one number. |
| Naming | Symbol names straight from the `.so` (section 5.1). | `.so+offset`; needs `nm` to name, `..omp_par.N` to merge. |
| Accuracy | Statistical (0.25 ms between samples at 499 Hz x 8). Exact counts only with `perf stat`. | Exact wall time per region (`clock_gettime`). |
| Waits | Spin loops appear as ordinary hot code (`__kmpc_barrier`, `worker`). Attributing a wait to its region needs call chains, which are broken here, or time correlation. Sampling inflates the waits (section 7). | Barrier time per region and per thread 0. The join at region end (workers back in `worker`, thread 0 in `__kmpc_fork_call`) is inside `wall` but not separated. |
| Hardware | Cycles, instructions and IPC per symbol; L1D/TLB/branch events per phase. Instruction-level hot spots separate IME `smt.vmadot` from RVV `vwmacc` code. No PMU event for IME busy/idle is known. | None. |
| Time | Timestamped samples: phase split, timelines, `perf script` -> Perfetto (section 8). | Aggregates only, no timeline. |
| Per layer | No. All 28 layers call the same kernel symbol. | No. Aggregated by region function. |
| Overhead | 0.8% (stat) to 3.7% decode (record 499 Hz -g). | 0.3-0.8%. |

Per-layer, per-token attribution needs a timeline tracer in the runtime: a slice per region with
kernel name, layer and step, plus optional PMU deltas. Section 8.1 demonstrates exactly that pattern with
the Perfetto SDK on the K3.

---

## 7. Step 6: overhead (`scripts/overhead.sh`, `artifacts/overhead/`)

Each configuration ran 3 times, round-robin (none, stat, rec, rec_ai, tpprof) x 3. Every run is a full,
ungated buddy-cli run, and the metrics are the `[Prefill]` and `[Decode]` lines that buddy-cli prints.
The 1-min load average was 4.7-5.8, including our own threads.

| configuration | prefill s, mean (min-max) | decode tok/s, mean (min-max) | prefill | decode |
|---|---|---|---|---|
| none | 1.742 (1.739-1.745) | 23.02 (22.97-23.06) | | |
| `perf stat` with the 13 events of step 2 | 1.756 (1.749-1.766) | 22.84 (22.78-22.91) | +0.8% | -0.8% |
| `perf record -e cycles:u -F 499 -g`, perf on X100 (`perf record -- ./ai_exec.sh buddy-cli`) | 1.773 (1.772-1.774) | 22.17 (22.04-22.24) | +1.8% | **-3.7%** |
| same, perf on A100 too (`ai perf record -- buddy-cli`) | 1.770 (1.767-1.773) | 22.21 (22.09-22.38) | +1.6% | -3.5% |
| `BUDDY_THREAD_POOL_PROFILE=1` | 1.746 (1.743-1.749) | 22.84 (22.75-22.89) | +0.3% | -0.8% |

**Observer effect** (`scripts/perf_freq_sweep.sh`, `artifacts/sweep/`; gated, one run each):

| perf record | samples | `__kmpc_barrier` share | `worker` share | decode tok/s |
|---|---|---|---|---|
| `-F 99` | 5 K | 3.20% | 5.12% | 22.59 |
| `-F 499` | 29 K | 5.07% | 5.11% | 22.24 |
| `-F 1999` | 118 K | 5.54% | 5.81% | 22.18 |
| `-F 1999 -g` | 119 K | 6.28% | 5.64% | 22.05 |

* The barrier-spin share and the slowdown both grow with the sampling rate and with call chains.
* At 99 Hz perf sees 3.2% of the cycles in the barrier, close to the 2.3% that the thread-pool profile
  measures.
* The mechanism (inferred, not measured directly): every sample interrupt stops one pinned pool thread
  while the kernel handles the sample, and the other 7 then wait for it at the next barrier. A region of 0.1-0.5 ms is long enough to catch many such
  delays.
* Where perf's own user-space process runs (X100 or A100) makes no measurable difference
  (-3.7% vs -3.5%). The cost lies in the in-kernel sample handling on the sampled core.
* Practical rules for this runtime:
  * Use `perf stat` (0.8%) or ≤ 99 Hz sampling when the question is about synchronization.
  * Read barrier and spin shares from high-rate perf profiles as upper bounds.
  * Use ≥ 499 Hz when the question is which kernel is hot. The kernel shares barely move.

---

## 8. Stretch: timeline tracing on riscv64 (`scripts/perfetto_demo/`, `artifacts/perfetto/`, `artifacts/rvtrace/`)

### 8.1 Perfetto SDK, built and run natively on the K3

* **Build.** `build_run.sh` downloads the Perfetto C++ SDK amalgamation v59.1 (`perfetto-cpp-sdk-src.zip`
  release asset: `perfetto.h` + `perfetto.cc`). It compiles natively with the board's g++ 15.2:
  `perfetto.cc` at `-O1` takes 183 s (cc1plus used at least 2.5 GB RSS, sampled with ps), and
  `trace_demo.cc` with the link takes 70 s.
* **Program.** `trace_demo.cc` is a toy runtime shaped like Buddy's: a pool of 8 threads on the A100
  cores (not pinned individually) runs parallel GEMV "kernels" separated by barriers. The main thread emits
  `prefill` > `prefill_chunk` and `decode_step` slices and a `decode tok/s` counter. **Every kernel slice
  carries the thread's user-space cycles and instructions** for that slice. They are read from per-thread
  `perf_event_open()` counters (self-monitoring works under `perf_event_paranoid=2`) and attached as debug
  annotations.
* **Output.** The in-process backend wrote a 209 KB `trace_demo.pftrace`.
* **Read-back.** We loaded the trace with Perfetto **trace_processor** (Python package `perfetto` 0.59.1 on
  the x86 dev box; its prebuilt shell needs glibc ≥ 2.34, which the local machine lacks). `pf_query.py`
  runs SQL against it (`pf_query_demo.txt`):
  * 8 threads.
  * 1920 kernel slices: `k_glu_gemv` 640 x 3.80 ms, `k_qkv_gemv` 640 x 2.54 ms, `k_down_gemv`
    640 x 1.28 ms.
  * 1920 `barrier_wait` slices (11-15 ms per thread).
  * Nesting depth 0-2.
  * The counter track: 16 values, 28.5-32.5 tok/s.
  * **IPC per kernel from the slice args: 0.096 for all three GEMVs.** This is a scalar float GEMV that
    streams from DRAM.
* **Plot.** `trace_demo_timeline.png` draws two decode steps from the SQL export
  (`pf_export_slices.py` + `plot_slices.py`). The same file opens in ui.perfetto.dev. We have no
  screenshot of the web UI: the board and the dev box are headless.

This is the pattern a Buddy integration would need: one slice per thread-pool region (in
`__kmpc_fork_call`/`invoke`), named after the kernel, with layer, step and PMU deltas as args. It runs
on riscv64 today, needs no root, and gives per-layer timelines that neither perf nor the TP profile can
give.

### 8.2 perf samples into Perfetto

trace_processor v59.1 has a `perf script` text importer.
* The default-format `perf script` output of `fp.data` (`script_fp_default.txt.gz`) loads directly:
  **29,197 of 29,472 samples** with symbolized leaf frames and 8 threads. The difference is about the
  0.9% of samples that have no user frame.
* Queries over `cpu_profile_stack_sample` reproduce the perf ranking: `k3_q4_glu_m1_k2048_n6144_rms__tile`
  7,766 samples first, then attention, LM head and down (`pf_query_perf.txt`).
* Our first attempt used custom `-F` fields. The importer rejected it with
  `Perf text parser: unable to parse sample line`, so keep the default fields.
* No conversion tool is needed. Firefox Profiler also documents `perf script` import; we did not test it.

### 8.3 Hardware trace (`rvtrace`): works without root, but only for short windows

See `scripts/rvtrace_probe.sh` and `artifacts/rvtrace/rvtrace_probe.txt`.
* **Buffer limit.** An 8 MB AUX buffer fails with `Permission error mapping pages. Consider increasing
  /proc/sys/kernel/perf_event_mlock_kb`. The per-user limit is 516 KB, and we left it as it was.
  256 KB works.
* **Decode.** On the X100, `perf record -e rvtrace//u -m ,256K -- ./pmu_test alu 1000000` decodes to
  33,728 branch samples in `main`, with symbols. A sample looks like
  `2aafecf7d0 main => 2aafecf7da main`. There is also some ld.so/libc. But the buffer fills
  (`flags 0x1 [T]`), the encoder reports 1,471 `FIFO overrun` messages, and the decoder logs 419
  `failed to get insn info`.
* **Address filter.** `--filter "filter main @ ./pmu_test"` is accepted (the PMU has 8 address
  filters). The decoded output still contained ld.so and libc branches, so we could not confirm that the
  filter has any effect.
* **A100.** The same recording on the A100 cores works (9,926 branch samples in `main`).
* **Message format.** The raw messages are Nexus-style: `ProgTraceSync`, `Ownership`,
  `IndirectBranch ... ICNT ... UADDR`, `DirectBranch`.
* **Verdict.** Instruction-flow tracing exists on this SoC and perf can decode it. With the unprivileged
  buffer limit and the FIFO overruns, it covers milliseconds of a tight loop, not a 7 s inference.

### 8.4 Not attempted in the timebox

* Tracy: client and capture tool on riscv64.
* A screenshot of the Perfetto web UI.
* Instrumenting Buddy itself. That would mean rebuilding the model `.so`, and we do not modify the Buddy
  tree.

---

## 9. Limitations

* **User space only.** With `perf_event_paranoid=2` there are no kernel samples, no system-wide or
  per-CPU mode and no tracepoints. Page faults and I/O during weight loading, scheduler effects and
  interrupt cost are invisible. That cost does show up indirectly, as spin time in user space.
* **One PMU for two core types.** Generic cache and TLB events are mapped by the SBI firmware and mean
  different things on X100 and A100. Several always read 0 on A100. Raw events have no names. We found
  no event for IME (matrix-unit) activity or for vector work. The cache numbers above are therefore
  "plausible" (one miss per 64 B line in a calibrated stream), not "documented".
* **Call chains.** Frame-pointer chains are unreliable beyond the `ra` frame, and DWARF unwinding fails in
  this perf build. Kernel attribution of spin samples is reconstructed by time, which blurs regions
  shorter than about 0.25 ms.
* **Observer effect.** Sampling inflates the barrier waits of this spin-synchronized runtime: decode
  -3.7% at 499 Hz with `-g`, and the barrier share rises from 3.2% to 6.3% as the rate goes up.
* **Gate.** The inference window starts at the first parallel region. About 0.2 s of single-threaded
  prefill setup is outside it. The window ends at `[Total time]`.
* **Different runs.** perf, perf stat and the TP profile come from separate runs. Run-to-run noise is about
  ±0.5% for tok/s, and barrier waits vary more (the decode-attention barrier was 5% in this TP run and 11%
  in an earlier one).
* **Shared board.** No other user's process was above 5% CPU in any snapshot. The 1-min load average
  (3.6-6.2 during our runs) is dominated by our own 8 spinning threads. One snapshot showed a short-lived
  `python3` of our own user at 70%.
* **Model package.** The Qwen3 RAX includes a local w4g32 patch on top of v0.1.7. It reuses the
  DeepSeek-R1 runner and file names (`deepseek_r1_model.so`).

---

## 10. Verified here vs not verified (documented only)

**Verified on <k3-board> in this experiment** (commands in `scripts/`, outputs in `artifacts/`):
1. **Basic hardware events.** `cycles`, `instructions`, `branches` and `branch-misses` count exactly in
   user space on both X100 and A100. At least 12 counters run without multiplexing.
2. **Other generic events.** 15 more generic events count on X100. 5 of them (L1D prefetch and
   prefetch-miss, dTLB-loads, dTLB-stores, iTLB-loads) always read 0 on A100. 7 are unsupported on both.
   Raw codes 0x01-0x3f are accepted and 0x40-0xff refused. SBI firmware events count.
3. **Overflow sampling.** Works with hardware events on both core types (`sscofpmf`), as does `cpu-clock`.
4. **`rvtrace`.** Branch-trace capture and partial decode work as a normal user (256 KB buffer limit;
   FIFO overruns).
5. **Gated `perf stat` on buddy-cli.** Prefill IPC 0.282, decode 0.214. Decode L1D-miss traffic is about
   1.33 GB per step, about 30 GB/s.
6. **`perf record` symbols.** All Buddy codegen kernels resolve by name, because the RAX payload is
   extracted to a regular, unstripped `.so`. Without the payload (`--symfs`) the names are lost. The model
   and runner `.so` have no build-id.
7. **Call chains.** Frame-pointer chains are unreliable beyond `ra`. `--call-graph dwarf` fails to unwind
   on riscv64 in this perf build (19,676 + 2,859 "Fail to find SP/IP register" messages).
8. **Hotspots.** The decode gate+up GEMV is 26-29% of the inference cycles. Pool spin is about 11%. IPC
   per kernel comes from leader sampling. `perf annotate` shows IME `smt.vmadot.hp` and RVV code, with the
   samples at loads. The tokenizer (`std::_Hash_bytes`) is the top whole-process hotspot (21%, about 20 s).
9. **FlameGraph.** SVGs from `perf script` (raw chains, DWARF, whole process) and a kernel-attributed one.
10. **perf vs thread-pool profile.** Per-kernel shares agree within 2.1 pp (mean 0.8 pp). The sampling-rate
    sweep explains most of the barrier-time gap: at 99 Hz, perf's barrier share (3.2%) is close to the TP
    profile's 2.3%.
11. **Overhead.** perf stat 0.8%, perf record 499 Hz `-g` 3.7% decode / 1.8% prefill, TP profile 0.3-0.8%.
    perf's own placement (X100 or A100) does not matter.
12. **Perfetto.** The SDK builds natively on riscv64 and produces a `.pftrace` with slices, counters and
    PMU args. trace_processor reads it with SQL and also imports `perf script` text directly.

**Not verified (documentation or reasoning only):**
1. **Event semantics.** The names and meanings of the raw PMU events and the generic cache events on
   X100/A100, including whether L1D events count vector and IME loads per line. Any IME or matrix-unit
   utilization counter.
2. **Unwinding.** Correct riscv64 unwinding with a libunwind-enabled or newer perf, or with a model `.so`
   built with frame pointers.
3. **Model `.so` metadata.** `-Wl,--build-id` plus `perf buildid-cache`/`perf archive` for the model `.so`.
   Line tables from MLIR locations (`perf annotate`/`srcline` back to MLIR ops). MLIR `ExecutionEngine`
   perf/jitdump listeners.
4. **Privileged features.** Kernel-mode or system-wide profiling, `perf trace` and tracepoints (all need
   `paranoid` ≤ 1 or root). Larger rvtrace buffers, cycle-accurate rvtrace, and whether the rvtrace
   address filter or `:u` actually restrict the trace.
5. **Other tools.** Tracy on riscv64. Perfetto UI rendering (only trace_processor was used). Firefox
   Profiler import of `perf script`.
6. **Per-layer attribution in Buddy.** It would need instrumentation in the thread pool; it is shown only
   with the toy runtime in 8.1.
7. **Second runtime.** llama.cpp as a comparison was optional and was not profiled in this experiment.

---

## 11. Reproduce

```sh
rsync -a scripts/ <k3-board>:<work dir>/        # all scripts incl. pmu_test.c
ssh <k3-board> 'cd <work dir> && OUT=$PWD/out ./run_all.sh'   # steps 1-6 + rvtrace probe, ~25 min, no root
ssh <k3-board> 'cd <work dir>/perfetto_demo && ./build_run.sh' # stretch: Perfetto SDK (~4 min build)
# on any x86-64 box with glibc >= 2.34:  pip install perfetto
python3 scripts/perfetto_demo/pf_query.py demo artifacts/perfetto/trace_demo.pftrace
zcat artifacts/record/script_fp_default.txt.gz > /tmp/fp.txt && python3 scripts/perfetto_demo/pf_query.py perf /tmp/fp.txt
python3 scripts/plot_interval.py artifacts/stat/interval_586.csv artifacts/stat/err_interval.txt timeline.svg
```

The artifacts in this directory come from one complete `run_all.sh` run on 2026-11-25 (17:27-17:47).
Three things were run afterwards: `rvtrace_probe.sh`, which was added to `run_all.sh` later; the two
`perf annotate` lines of `perf_record.sh`, run by hand on the same `fp.data`; and the Perfetto build.
`environment.txt` was regenerated with the final `run_all.sh` snippet. An earlier full round, used
while developing the scripts, gave the same picture: glu 25%, barrier 6.4%, worker 5.4%, decode
-3.6% under `perf record`. In the copied text files the remote user name in
paths is replaced by `user`.

**Files**
* `scripts/`
  * `run_all.sh`: driver for steps 1-6.
  * `common.sh`: paths, the `ai` wrapper, `state()`, the inference-window gate.
  * `ai_exec.sh`: makes the workload an AI process (A100 cores).
  * `pmu_test.c`: PMU calibration program.
  * `pmu_discover.sh` (step 1), `perf_stat_phases.sh` + `phase_ipc.py` + `plot_interval.py` (step 2),
    `perf_record.sh` (steps 3-4), `perf_freq_sweep.sh` (observer effect), `tp_profile.sh` +
    `analyze_perf.py` (step 5), `overhead.sh` (step 6), `rvtrace_probe.sh`.
  * `perfetto_demo/`: `trace_demo.cc`, `build_run.sh`, `pf_query.py`, `pf_export_slices.py`,
    `plot_slices.py`.
* `artifacts/environment.txt`: uname, perf version and build options, paranoid, cpuinfo.
* `artifacts/pmu/`: `perf_list.txt`, `event_sources.txt`, `events_x100_a100.csv` (the table in
  section 2), `groups.txt`, `raw_scan.csv`, `firmware_events.txt`, `sampling.txt`, `rvtrace.txt`.
* `artifacts/stat/`: `stat_{459,586}_{1,2}.csv`, `phase_ipc.txt` (table in section 3),
  `interval_586.csv`, `interval_timeline.{svg,png}`, buddy-cli stderr logs.
* `artifacts/record/`:
  * `report_*.txt`: perf report for fp / cpu-clock / dwarf / whole / IPC group / per CPU / per thread /
    call graphs / `--symfs` test.
  * `annotate_*.txt`, `buildids_fp.txt`, `header_fp.txt`.
  * `flame_{kernels,fp,dwarf,whole}.svg` and `*.folded`.
  * `script_*.txt.gz`: gzipped `perf script` samples, 0.04-0.7 MB each.

  perf.data files are not copied (fp 2.4 MB, ipc 3.1 MB, dwarf 45.7 MB, whole 0.6 MB; they stay on the
  board and can be regenerated). The dwarf report's 1.2 MB of identical unwind warnings is summarized in
  section 5.2 instead of copied.
* `artifacts/analysis_fp.md`: output of `analyze_perf.py`: top symbols, categories per phase, per kernel,
  per thread, IPC per symbol, and the TP join (section 6).
* `artifacts/tpprof/`: `tp_profile.txt` (`BUDDY_THREAD_POOL_PROFILE=1` stderr), `model_so.nm`,
  `model_so.sections`, `model_so.notes` (empty: no notes, so no build-id), `files.txt`.
* `artifacts/sweep/`: `sweep.csv`, `report_F*.txt`, `report_cpu_F*.txt` (all samples on CPUs 8-15).
* `artifacts/overhead/`: `overhead.csv`, `overhead_summary.txt` (section 7), per-run stderr and
  `perf stat` outputs.
* `artifacts/rvtrace/rvtrace_probe.txt`: section 8.3.
* `artifacts/perfetto/`: `trace_demo.pftrace`, `build_run.log`, `pf_query_demo.txt`,
  `pf_query_perf.txt`, `trace_demo_slices.csv`, `trace_demo_timeline.png`.

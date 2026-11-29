# Kimi-Audio W8A16 packed weights on x86

Measured on Intel Xeon Platinum 8575C with eight threads pinned to CPUs 0–7.
The working tree is based on `0fa93b60` and includes the existing W8A16 GEMV
and GQA optimizations. Both variants use static prefill length 64, cache
length 128, the prompt `The capital of France is`, and 24 generated tokens
(23 timed decode steps). Measurements alternate baseline and candidate.

Three runs per variant give these medians and ranges.

| Measurement | Original layout | Packed layout |
| --- | --- | --- |
| Decode throughput median | 5.0008 token/s | 5.4949 token/s |
| Decode throughput range | 4.9344–5.1915 token/s | 5.2864–5.8438 token/s |
| Decode latency median | 200.0 ms/token | 182.0 ms/token |
| Prefill latency median | 4.3739 s | 2.9753 s |
| Prefill latency range | 4.1652–4.6138 s | 2.9733–3.1806 s |

Throughput improves by 9.9% and prefill latency decreases by 32.0% in this
comparison. Earlier screening reached 6.64–6.66 token/s with the same decode
object. The final measurements above include observed machine variability.
A direct run of the packaged artifact produced 5.7407 token/s.

Weights use `[N / 64, K, 64]` INT8 panels, with scales kept in output-channel
order. The 240 matrices occupy 9,130,999,808 bytes. Packing and unpacking
reproduce the original bytes exactly. Prefill and decode share one weight
payload. The pack stage consumes existing exported weights.

A single-panel decode kernel was slower than the baseline by about 3% in
its initial alternating comparison. The selected kernel processes four
independent panels together for large projections, sharing activation
loads and exposing independent accumulator chains. Small projections retain
one panel per work item to provide enough parallel work.

The independent `dequant-matmul-vectorization-packed` prefill pass uses
four-row microkernels and 16-column vectors. It retains the baseline's
128-element FP16 reduction blocks and its separate multiply/add behavior
for incomplete eight-row groups. An initial implementation using FMA for
those groups changed first-step logits and was corrected.

Three prompts, including English, Chinese and a longer explanatory prompt,
produced bit-identical full text/audio logits and generated tokens. They
cover 113 inference positions, including three prefill outputs and 110
decode outputs. Kernel checks include M=1, M=5, M=64, grouped panels and a
nonzero weight offset. The full regression run passed 497 tests and 238
examples, with six unsupported cases. Additional packed conversion tests
cover untouched unmarked operations and rejected invalid layouts.

Enable the feature with `BUDDY_KIMI_AUDIO_X86_PACKED_WEIGHTS=ON` in an existing
native x86 W8A16 build. The build configuration, generated graphs and package
manifest select the same layout. The default remains OFF for new builds.

## Follow-up profile: packed weights and fused decode GQA

Reused the existing model/compiler build trees.
`ninja -C build-models/kimi_audio-w8a16 kimi_audio_rax` reported no work.
No production implementation or weights changed. Profiling artifacts are in
`build-models/kimi_audio-w8a16/packed-profile` (commands, hashes, logs,
OMPT source and raw per-region timings, disassembly and analysis scripts).
Hardware/options/prompt match above. Two uninstrumented runs alternated with
two OMPT runs; each has 23 timed decode steps. Output token hashes match.
Uninstrumented decode: 5.8220 / 5.9063 token/s; prefill: 4.1743 / 4.1712 s.
OMPT decode: 5.8199 / 5.8754 token/s; prefill: 4.4139 / 4.4088 s.
Thus decode instrumentation changes aggregate timing by <=1%, but prefill
has approximately 6% instrumentation cost; prefill shares are indicative.

Representative OMPT decode (171.82 ms/token):
- FFN up/gate: 64.24 ms (37.39%).
- FFN down: 33.07 ms (19.24%).
- Q/O: 13.35 ms (7.77%).
- K/V: 2.86 ms (1.67%).
- Both LM heads: 15.65 ms (9.11%).
- 34 fused GQA regions: 1.065 ms (0.62%).
- Outside these parallel regions: 41.58 ms (24.20%).
The runner times only the compiled decode call; external argmax and cache
updates are excluded. Residual is NOT proven to be all elementwise or all
runtime overhead. Second profile reproduces these shares. A 49-token prompt
(versus 5) gives GQA 1.163 ms, 0.67%; this is not a long-context benchmark.

Same-thread packed-file warm sequential scan: 76.327–76.847 GB/s.
9,130,999,808 bytes / this rate = 118.82–119.63 ms per complete weight scan.
Measured weight-region total is 129.17 ms/token, effective 70.69 GB/s.
Replacing weight-region time by this empirical scan bound saves about
9.5–10.4 ms/token (5.6–6.0%, ~1.06x speedup), assuming all other costs fixed.
This is a conditional estimate, not a universal hardware ceiling: shared
load, cache and NUMA placement vary. Earlier scans varied substantially.
Removing GQA entirely would save only 0.62%. Halving the whole residual
would save 12.1% (~1.14x); this is a scenario, not a demonstrated achievable gain.

Prefill has 240 weight and 2165 other top-level OpenMP regions. Other regions
consume 1.573 s / 4.414 s (35.6%); they contain real computation, not just
launch overhead. Several hottest non-weight regions (~8.4 ms each) contain
expf and two levels of nested outlined parallel functions. Static nested
fork sites are confirmed; dynamic team sizes have not been measured.

PMU and perf software events are permission-blocked. Supplemental ~1 ms
main-thread signal sampling identifies scalar FP16->FP32 conversions and
scalar divide in decode main, plus expf/memrefCopy/runtime activity. It is
NOT an all-thread CPU profile; the mapped run was strongly perturbed/shared
load affected and its latency must not be used as a performance comparison.

Possible follow-up experiment: assess existing
SiLU fusion plus elementwise fusion/vectorization and removal of redundant
nested parallelism. `models/kimi_audio/codegen/lower_to_obj.sh` currently
omits `silu-fusion` on native x86 although other branches use it. Candidate
implementation is `midend/lib/Conversion/TosaElementwiseFusion/SiLUFusion.cpp`.
Inspect matching and rounding first; simply enabling the pass is not proof
of a gain or bit equality. Preserve scalar-exp semantics initially; approximate
vector exp requires separate numerical validation/approval. Profile the
residual more narrowly before attributing its full 24% to this candidate.
Continue incremental model builds without reimporting weights. Keep existing
packed GEMM/GEMV and GQA as baseline; deprioritize further short-context GQA.

## Frontend integration cleanup

The model-local `fuse_decode_gqa.py`, `decode_gqa_pattern.mlir`, and
`pack_kimi_weights.py` described by the historical experiments have been
removed. GQA now uses the shared graph transform (shape-derived explicit
attention matcher); W8A16 packing is a shared graph transform in
`pack_decode_weights.py`. The importer applies these before MLIR export,
checks the expected GQA layer count, and exports one shared packed payload.
The linalg lowering propagates the explicit panel attribute to the existing
GEMV/GEMM passes. The model's effective spec drives import and packaging.
No changes to the numerical kernels or K3 tuning are part of this cleanup.

Validation of the frontend migration:
- The 240 packed INT8 matrices reproduce the prior payload SHA-256 exactly.
- All 34 decode layers fuse at graph import; zero/partial fusion is an error.
- Prefill imported MLIR is byte-identical to the former post-export packed IR.
- Both generated kernel objects and the linked model library match the prior
  SHA-256 values. This is an integration change with unchanged machine code.
- Three prompts (English, Chinese, and a longer English prompt), with 64/32/32
  token limits, produce 113 output positions in total. Full FP32 logits and
  both text/audio token streams are bit-identical to the pre-migration model.
- 501 compiler tests and 238 examples pass; six unsupported tests are unchanged.
- Added tests cover alternate attention dimensions, shared producers,
  unsupported reductions, shared INT8 bytes, invalid layout/consumers, fresh
  model import, cached graph rebuild, and stale parameter-map rejection.

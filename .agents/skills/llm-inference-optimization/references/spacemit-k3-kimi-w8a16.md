# SpacemiT K3 Kimi-Audio W8A16 packed weights

Measured on 2026-11-26, eight A100 cores at 1.8 GHz, userspace governor,
OpenMP 8 threads with close binding, AI-thread registration, RVV VLEN 1024.
LLVM revision: 163d6a753b58. Baseline: restored Kimi W8A16 implementation
on feat/kimi-audio-k3 (base 0fa93b60fe96), before enabling packed weights
on K3. Both baseline and candidate include uncommitted model integration.

## Implementation

Prefill and Decode share 9,130,999,808 bytes of INT8 weights in
[N / 64, K, 64] layout. Decode reuses the packed RVV GEMV path.
The existing independent packed GEMM pass gains a100-ime=true:
238 multi-row operations dequantize K x 32 panels per worker and reuse
ime.pack_b_f16 / ime.gemm_f16 with FP32 accumulation. Two single-row
Prefill heads retain full-K FP16 FMA. No full FP16 weight matrices are
materialized. The shared matcher optionally recognizes fused cast/scale
producers. K3 GQA fusion is not enabled by this change.

Enable BUDDY_KIMI_AUDIO_PACKED_WEIGHTS with specs/w8a16_k3.json in the
existing model cross-build. Reuse the existing compiler, RISC-V toolchain,
Python environment and exported weights; build kimi_audio_rax incrementally.

## Alternating model-level A/B

Prompt: "The capital of France is" (5 tokens); static Prefill 64 positions,
max-tokens 16, hence 15 Decode steps. Normal CLI timing, separate processes,
baseline/candidate/baseline/candidate after warmup. Page-cache state is not
guaranteed identical: the larger baseline allocation can evict cached data.
These Prefill times include faults occurring within inference.

| Run | Prefill seconds | Decode seconds / 15 steps | Decode tokens/s | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| Baseline 1 | 24.3525 | 53.1606 | 0.2822 | 25272.8359 |
| Packed 1 | 10.4877 | 12.1625 | 1.2333 | 9426.4492 |
| Baseline 2 | 24.1840 | 53.3927 | 0.2809 | 25040.4062 |
| Packed 2 | 10.4021 | 12.1006 | 1.2396 | 9426.4219 |

Decode improves 4.37–4.41x; Prefill improves 2.32x. Peak RSS falls about 62.5%.
These results cover short contexts, not a long-context performance claim.
The current spec has static Prefill 64 and cache length 128.

## Correctness and checks

Three prompts cover English completion (32 positions), Chinese introduction
(16), and a longer memory-bandwidth explanation (16). At all 64 output
positions, both complete 168448-element FP32 text/audio logits are
bit-identical to baseline and finite. This is empirical equivalence for
these cases, not a proof for every input. Both A/B rounds emit identical IDs.

Compiler tests: 501 passed, 4 unsupported. Examples: 238 passed,
2 unsupported. Packed-pass tests cover A100 routing, fused producers,
single-row heads and invalid M. Formatting and diff checks pass.
Final incremental model build reports no work remaining.

## Profile and remaining opportunities

A separate cycles:u profile at 499 Hz with 24 output tokens finds GEMV
symbols account for 94.0% of Decode computation samples (baseline 99.2%).
This denominator excludes runtime waits and loading; it is not wall time.
The remaining priority is packed GEMV conversion/load/scheduling efficiency.
Attention fusion needs its own correctness and longer-context measurements.

An eight-thread 512 MiB RVV read/checksum probe measures 18.19–18.68 GB/s.
Dividing the 9.131 GB INT8 linear-weight payload by that rate gives about
0.49–0.50 seconds per scan. This excludes scales, activations, conversion,
arithmetic and synchronization, so it is only a conditional bandwidth
estimate, not a demonstrated Decode limit.

## Rejected numerical change

Reusing the x86 128-term FP16 head reduction changes first-position logits
(maximum absolute difference 0.265625 in the tested prompt), despite identical
token IDs. K3 baseline heads use full-K FP16 FMA; preserve that reduction
order. With the corrected packed head, full tested logits are bit-identical.

Profiling binaries, dumps, logs and temporary microbenchmarks remain under
the existing model build directory, not model source directories.

## GQA integration follow-up (2026-11-27)

Added the opt-in BUDDY_KIMI_AUDIO_DECODE_GQA option for K3 A100 and native
x86, preserving the older x86-only option. The imported graph contains 34
fused attention regions. K3 lowering now converts their affine.parallel
loops before OpenMP conversion. Weight packing and GEMV are unchanged. Incremental cross-compilation and
RAX packaging succeed; all 501 compiler tests and 238 examples pass. The
INT8 payload SHA-256 is unchanged from the previous packed build.

This is a numerics-changing candidate: shared GQA uses FP32 attention
intermediates and online softmax. The previous bit-identical validation
above applies only to packed weights without GQA. Board SSH timed out
during this follow-up; runtime correctness, fixed-token accuracy/PPL and
alternating A/B measurements remain pending. Do not report a GQA speedup.

The previous packed GEMV assembly switches between e16/m1 integer
conversion and e32/m2 FMA for each of four independent panels. A temporary
microkernel experiment converts INT8 to exactly representable FP16 before
extension, allowing LLVM to select widening FP32 FMA. Both real FFN shapes
compile to four vfwmacc instructions in the reduction body. This experiment
remains in the model build directory and is not integrated into the compiler:
board timing and output comparisons are required first.

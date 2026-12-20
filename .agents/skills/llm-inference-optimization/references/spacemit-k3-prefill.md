# SpacemiT K3: prefill of DeepSeek-R1-Distill-Qwen-1.5B (`w4g32`)

Spec `models/deepseek_r1/specs/k3_w4g32.json` (`prefill_chunk` 64,
`prefill_ime`), 8 A100 cores. Measured October 2026. Details of the kernels:
`docs/K3DeepSeekR1.md`.

## History (seconds)

| Change | 64 tokens | 458 tokens | 900 tokens |
| --- | --- | --- | --- |
| RVV tiles | 2.40 | 9.6 | 17.7 |
| IME tiles (#960) | 0.70 | 2.58 | 5.03 |
| IME prefill attention (#961) | 0.69 | 2.30 | 4.28 |
| No bufferization copies of kernel arguments, prefaulted arena (#962) | 0.42 | 1.60 | 3.09 |
| IME tiles read activations from the pair's TCM (#963) | 0.34 | 1.27 | 2.48 |
| LM head only for the last chunk (#964) | | ~1.24 | |
| llama.cpp 0.1.9 Q4_0 (`llama-bench -p`) | | 1.96 | |

The IME tiles compute products in fp16 and use f16 activation scales: the
text departs from the RVV path's after 100-330 characters (numerics change,
accepted; largest kernel error 3e-4 of the largest output).

## Where a prefill goes now (458 tokens)

| Part | Share |
| --- | --- |
| `k3_ime_hp_step` (IME inner loop) | ~55% |
| IME tile overhead (accumulators, write-back) and copying activations to TCM | ~14% |
| Pool synchronization (`__kmpc_barrier`, `worker`) | ~11% |
| Attention (IME) | ~9% |
| Rest | ~10% |

The step runs ~82M groups (8 columns x 32 rows x 32 K) in 5.14 core-seconds:
62.8 ns per group, close to its single-core 59 ns. It is latency-bound on
the in-order core (three ~10 ns loads, unpack, 8 `vmadot.hp`, 4 widening
fmas), not bandwidth-bound. Compiled with `-mcpu=spacemit-a100
-misched-prera-direction=topdown` (pipeline `kernels_ime`); bottom-up
scheduling sank the loads next to their uses: 75 ns per group on one
core.

## Open options (not done)

- One step for 2 or 4 column blocks: A (1 KiB) and S (512 B) loaded once for
  all of them, 2 loads per block-group instead of 3. Estimated 5-6% of
  prefill; bit-identical. Microbenchmark first.
- Accumulator traffic between K chunks of the k 8960 projection and tile
  balance (24 tiles on 8 threads): a few percent.

## ColBERTv2 FP16 IME normalization

On SpacemiT K3 (A100 CPUs 8–15, 1.8 GHz, 8 threads, close binding), start with
the packed model, row balancing, small scalar maps on the caller and vector
exp/erf. For a query and a 180-position document, sample 32 requests with
`perf record -e cycles:u -F 1499` and keep the first through last model
kernel samples. OpenMP helpers outside the two wait functions took 1.65%.
Only 200 pairs of 1,129 generated regions were directly adjacent in SCF.
We did not try merging regions. Waiting includes imbalance and serial work.

The normalization loops with scalar square root or division took 11.55%
of samples. Enabling `prefill_vectorize_div_rsqrt` brought those same
functions to 4.89%. The generated code used 50 vector square roots and 74
vector reverse divides in place of scalar instructions. The two encoders
produced byte-identical FP32 outputs for 11 synthetic inputs. All 50 CLI
scores and the boundary cases matched.

Alternate the two versions of `models/colbertv2/specs/f16_k3_ime.json`
three times with buddy-cli. For each length discard the first of four
requests per run. Median query + document + MaxSim times in milliseconds,
with the observed range across the nine timed requests in parentheses:

| Document positions | Disabled | Enabled |
| --- | ---: | ---: |
| 10 | 61.96 (61.24–62.45) | 58.32 (58.04–58.54) |
| 32 | 61.67 (61.16–62.17) | 58.18 (58.02–58.82) |
| 33 | 204.82 (203.76–205.69) | 190.64 (189.86–193.67) |
| 180 | 205.33 (203.57–206.38) | 190.34 (189.83–191.22) |

A fresh process scoring ten long documents took 3.321 s vs 3.447 s.
The two OpenMP wait functions rose from 12.98% to 13.73% of samples as
the total computation shrank. This change targets arithmetic alone.

## ColBERTv2 IME GEMM initialization

Keep FP32 normalization vectorization enabled and toggle only
`ime_prefill_fold_zero_init`. On the same K3 setup, 12,009 of 76,350
inference-window samples were in the 8x32 GEMM initialization sequence,
mostly on conversions consuming indexed loads. PC attribution includes
stalls. In an eight-core microbenchmark at row stride 768, four indexed
reads plus widening took a median 2,454 ns per tile. Clearing the four
FP32 accumulator groups took 8.89 ns. The 32 + 184 position pair uses
70,092 tiles, suggesting about 21.4 ms savings from avoiding those reads.

The 146 selected GEMMs each had a fresh output initialized by a copy of
a private, constant positive-zero splat. Fold those copies and start the
accumulators at positive zero. The linked model lost all 584 indexed
output reads and retained 584 indexed stores. On the 180-position sample,
the same IME functions accounted for 38.39% before and 32.33% after,
about 75.69 and 55.69 ms with profiling. The K reduction was unchanged.
Five generated projection tests including nonzero and negative-zero
initial values, the two encoders, and the CLI fixtures matched byte for
byte.

Median milliseconds (min–max), same alternating protocol as above:

| Document positions | Disabled | Enabled |
| --- | ---: | ---: |
| 10 | 58.50 (58.01–58.97) | 50.43 (50.03–51.29) |
| 32 | 58.65 (58.17–58.95) | 50.26 (50.10–50.59) |
| 33 | 191.14 (190.75–193.10) | 166.30 (165.79–168.01) |
| 180 | 191.61 (190.98–192.31) | 166.35 (165.93–168.87) |

Including startup and tokenization, one query and ten long documents
took 3.103 s vs 3.314 s. Nine short and one long took 2.079 s vs 2.152 s.

## ColBERTv2 IME GEMM row pairing

Keep zero folding enabled and toggle only `ime_prefill_pair_rows`. On SpacemiT K3
with eight A100 cores at 1.8 GHz, two independent 8x32 output blocks can
reuse four B vectors per K8 iteration. Load A into v2 and v6, keep B in
v8/v10/v12/v14 and accumulate into v16–v23 and v24–v31. The second packed
A block starts 16*K bytes later. Preserve K order and write each half
once. The 32-row query and 184-row document need 13 full pairs and one
8x32 tail instead of 27 separate blocks. This reduces B vector loads by
48.15% and combined A/B load bytes by 38.52% in those loops. DRAM traffic
depends on cache residency.

The linked model had 146 paired loops and 73 single-block tails. Each
paired iteration issued six vector loads and eight dot instructions,
with no stack access. Seven alternating hot-cache measurements gave
43.42 vs 22.26 ns per four dots. Repeated generated projections, including
packing A and allocating the result, took 25.4–32.0% less time across
five shapes. These tests repeatedly access the same weights. For the
complete model, the same 146 outlined GEMM functions took 32.20% vs
29.28% of inference-window samples on long documents, about 55.51 vs
47.55 ms with profiling. OpenMP wait accounted for 22.41 vs 21.92 ms.
The five projection correctness cases, 11 encoder outputs and CLI scores
matched byte for byte.

Median milliseconds (min–max), three alternating process pairs with
three measured repetitions per length after warmup in each process:

| Document positions | 8x32 | 16x32 with 8x32 tail | Latency reduction |
| --- | ---: | ---: | ---: |
| 10 | 50.35 (49.75–50.44) | 46.69 (46.07–47.04) | 7.27% |
| 32 | 50.29 (50.03–50.43) | 46.67 (46.45–47.26) | 7.19% |
| 33 | 165.73 (165.11–167.07) | 155.91 (155.10–157.85) | 5.93% |
| 180 | 166.28 (165.25–169.42) | 156.41 (155.33–156.80) | 5.93% |

With startup and tokenization, the median of three process pairs fell
from 3.127 to 3.027 s for ten long documents and from 2.084 to 2.050 s
for nine short and one long document.

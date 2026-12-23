# DeepSeek R1 on the SpacemiT K3 (variant `w4g32`)

The `w4g32` variant of DeepSeek-R1-Distill-Qwen-1.5B runs on the 8 A100 cores
of a SpacemiT K3 (riscv64, RVV 1.0 with VLEN 1024). Every Linear layer is an
int4 matrix with one f16 scale per 32 rows, and the layers and the attention
are calls to kernels that `import_model.py` generates per shape as MLIR; the
prefill tiles run on the matrix engine (IME) of the A100 cores. It is
cross-compiled on an x86 host into one `.rax` file for `buddy-cli`. The same
variant with kernels for VLEN 128 runs on the Zhihe A210
([A210DeepSeekR1.md](A210DeepSeekR1.md)), and on the K3 the variant also
runs a mixture-of-experts model, Qwen3-VL-30B-A3B
([K3Qwen3VLMoE.md](K3Qwen3VLMoE.md)).

## Build

Prepare the cross-compilation inputs as in
[CrossCompilingRaxFile.md](CrossCompilingRaxFile.md) (a RISC-V GNU toolchain,
the riscv64 OpenMP and `mlir_c_runner_utils` libraries, a cross-compiled LLVM
build), then:

```bash
python3 tools/buddy-codegen/build_model.py \
  --spec models/deepseek_r1/specs/k3_w4g32.json \
  --build-dir build \
  --target deepseek_r1_rax \
  --cmake-args=-DBUDDY_RISCV_VLEN=1024 \
  --cmake-args=-DBUDDY_RISCV_ENABLE_ZFH_ZVFH=ON \
  --is-rvv-crosscompile \
  --riscv-gnu-toolchain ${BUILD_RISCV_GNU_TOOLCHAIN_DIR} \
  --riscv-mlir-c-runner-utils ${RISCV_MLIR_C_RUNNER_UTILS} \
  --riscv-llvm-build-dir ${RISCV_LLVM_BUILD_DIR} \
  --buddy-mlir-build-dir ${BUDDY_MLIR_BUILD_DIR}
# -> build/models/deepseek_r1/deepseek_r1.rax (2.5 GB, payload embedded)
```

- `BUDDY_RISCV_VLEN=1024` is the exact VLEN of the build, its one VLEN
  setting (`tools/buddy-codegen/cmake/buddy_rvv_vlen.cmake`): it gives llc
  V and the exact VLEN (`+v,+zvl1024b`, `-riscv-v-vector-bits-max=1024`;
  llc options of a model, `LLC_ATTRS`, must not set one), so that a weight
  tile is one e8 register and a 512-byte load is one `vl4r`; the VIR
  lowering, the checks
  below and the VLEN check of the model library at load follow it. The
  decode attention (VIR dialect, below) is compiled for this VLEN and runs on
  it only. `prefill_ime` (the A100 code) needs `BUDDY_RISCV_VLEN=1024`.
  Without an exact VLEN (a generic RVV build), the decode attention of the
  `kernels` pipeline does not compile: no code of it is valid on every VLEN.
- `BUDDY_RISCV_ENABLE_ZFH_ZVFH=ON`: the weight scales are f16 vectors.

The spec (`models/deepseek_r1/specs/k3_w4g32.json`):

```json
{
  "variant": "w4g32",
  "max_token_len": 1024,
  "num_threads": 8,
  "prefill_chunk": 64,
  "arena": true,
  "hugepages": true,
  "thread_pool": true,
  "prefill_ime": true
}
```

`w4g32` needs `prefill_chunk` ([ChunkedPrefill.md](ChunkedPrefill.md)): the
prefill graph is traced like decode with 64 tokens per call, and both graphs
use the same kernels with 64 rows and one row. `arena` and `hugepages` are the
memory options of [ModelMemoryOptions.md](ModelMemoryOptions.md); with
`thread_pool` ([ModelThreadPool.md](ModelThreadPool.md)) the parallel loops run
on a pinned pool of threads instead of libomp, so `--riscv-omp-shared` is not
needed. With `prefill_ime`, the prefill tiles of the layers and the prefill
attention run on the matrix engine of the A100 cores, the tiles reading
their activations from the TCM of the core pairs (below); it needs a
`prefill_chunk` that is a multiple of 64 (a larger chunk runs its tiles in
blocks of 64 rows, and its attention on the RVV kernel) and a RISC-V
target, and gives each layer's weights a second copy in the IME layout (the
LM head, which prefill computes for one row, has none): 1.74 instead of
0.87 GB of int4 weights. The variant
supports Qwen2 models (`Qwen2ForCausalLM`, untied embeddings) whose Linear
layers are `[K, N]` with K a multiple of 32 and N a multiple of 128;
`gen_config.py` checks this and computes the weight buffer sizes from the
HuggingFace config.

## Run

The K3 kernel only lets "AI" threads run on the A100 cores: make the process
one (`/proc/set_ai_thread`) before `buddy-cli` starts, so that all its threads
run there. The model library checks the VLEN of the CPU when it loads
(`runtime/rvv/BuddyRvvVlen.c`, in every RISC-V model built for an exact VLEN):
started on the X100 cores (VLEN 256), it stops with a message instead of
computing wrong results. It checks the core of the thread that loads the
library, once: a last guard, not a check of every thread, which the AI
process mode keeps on the A100 cores.

```bash
sh -c 'echo 0 > /proc/set_ai_thread && exec buddy-cli --model deepseek_r1.rax --prompt "..."'
```

## How it works

| Piece | Where |
| --- | --- |
| Variant `w4g32`: f32 parameters and int4 tiles in two weight buffers, sized from the HF config | `gen_config.py` (`w4g32_param_counts`) |
| Graph rewrite: every Linear becomes a kernel call; q / k / v share one call, gate / up / SiLU / mul one call; the RMSNorm in front of a kernel is computed by it; RoPE, the KV cache update and attention over the cache become one call that visits the positions up to the current one | `frontend/Python/graph/transform/k3_w4.py` (`k3_w4_rewrite`), `import_model.py` (`apply_k3_w4`) |
| Kernels built per shape with the MLIR Python bindings (scf / vector / memref, `scf.parallel` over the threads), written to `k3_kernels-w4g32.mlir` | `k3_w4.py` (`build_kernels`) |
| Their compilation, linked into the model library | `compile_pipeline.py` (pipeline `kernels`), `buddy_model.cmake` |
| One-row (decode) matmuls: with fewer tiles than threads, the tiles split into parts of K over the threads (and K 4096 tiles in halves); a long row quantized in slices over the threads; matmuls of 16 tiles and more on 6 threads, which stream more than 8 on the K3 | `k3_w4.py` (`_ksplit`, `_tiles_ksplit`, `DECODE_BW_THREADS`) |
| With `prefill_ime`, the kernels compiled for the in-order A100 too (`-mcpu=spacemit-a100 -misched-prera-direction=topdown`), and the decode attention computing the heads of a KV group that share a thread together, the keys of a block in loops (no spills) | `compile_pipeline.py` (pipeline `kernels_a100`), `gen_config.py`, `k3_w4.py` (`_attn_decode_fn`, `_decode_heads_per_item`) |
| The KV caches of a prefill chunk updated in place (`-eliminate-memref-copy`, as for decode) | `compile_pipeline.py` |
| The LM head of a prefill chunk computes its row only for the last chunk, whose logits the session uses: a kernel of its own (`_prefill_logits`) that does nothing while `buddy_set_prefill_logits(0)` is in effect | `k3_w4.py` (`rewrite_plain`, `_prefill_logits_flag`), `gen_session.py` |
| The kernel calls say which arguments they write (`CallExternalOp.written_args`: none, or the attention's KV caches); their declarations carry `bufferization.access`, so one-shot bufferization copies no argument | `k3_w4.py`, `graph.py` (`_generate_external_func_decl`) |
| `prefill_ime`: the IME weight layout, the prefill tiles on the matrix engine (`ime.intr.vmadot.hp` of the IME dialect) and their step, in a module of their own | `k3_w4.py` (`pack_ime`, `_ime_tile_fn`, `_ime_step_fn`, `build_kernels(..., "ime")`) |
| `prefill_ime`: the activations of the IME tiles copied into the TCM of every core pair (`/dev/tcm`), in passes over K that fit in it | `k3_w4.py` (`_ime_stage`, `_ime_pass_groups`), `runtime/spacemit/BuddySpacemitTcm.c` |
| `prefill_ime`: the prefill attention with Q K^T and P V on the matrix engine (`ime.intr.vfmadot`, fp16); its two matrix loops are in the IME module | `k3_w4.py` (`_attn_prefill_ime_fn`, `_attn_mma_fns`) |
| Its compilation for the A100 (`-lower-ime target=k3`, `buddy-translate`, `llc` with the build's options and `-mattr=+xsmtvdotii -mcpu=spacemit-a100 -misched-prera-direction=topdown`: the build's VLEN must be the A100's, `BUDDY_RISCV_VLEN=1024`, or the build is refused) | `compile_pipeline.py` (pipeline `kernels_ime`, `a100_llc_args`) |

Weight layout: the columns of a weight `[K, N]` are split into tiles of 128
(one e8 register at VLEN 1024), each one contiguous block, group by group:
16 rows of 128 bytes (two int4 rows per byte) and the 128 f16 scales of the
group. The scale of a group is its signed maximum / -8 and the values are in
[-8, 7], as llama.cpp Q4_0 rounds them. A thread streams its tiles linearly.
The activations are quantized to int8 per 32 elements on the fly; the products
of a group accumulate exactly in int16 (`vwmacc`) and are scaled into f32 once
per group. A decoded token reads 868 MB of weights.

The attention kernel reads q / k / v as the `[rows, heads * 128]` outputs of
the q / k / v kernel and writes the `[rows, heads * 128]` input of the o
projection, so that no head views and no copies are left between the kernels.

Prefill tiles on the matrix engine (`prefill_ime`): the activations are
quantized into the A operands of `smt.vmadot` (int8, per row block of 8) with
their scales in f16. The IME layout stores, per block of 8 columns and per
group of 32 rows, the two 8 x 16 int4 B operands in 128 bytes and the 8 f16
column scales. A tile covers 64 columns (GLU: 32 of gate and 32 of up) of the
64 rows; its step, `k3_ime_hp_step`, multiplies one 8-column block by 32 rows
over a run of groups with three vector loads per group (A100 vector loads cost
~10 ns each whatever their size): the 144-byte block, 1 KiB of activations,
512 bytes of activation scales. The f32 accumulators of a tile live on its
stack between K chunks; for K = 8960, K is chunked so that the activations of
a chunk stay in L1. llc schedules the A100 code top down, which issues the
weight load of a step first and unpacks it while the activations load (59
instead of 75 ns per group on one A100 core).

The activations come from the TCM (tightly coupled memory) of the core pair a
tile runs on. Each pair of A100 cores (CPUs 8-9, 10-11, 12-13, 14-15) has 768
KiB of it, which the K3 kernel exposes as `/dev/tcm`. A core loads 1 KiB from
its pair's TCM in ~9 ns whatever the other cores do; cached loads share a path
per cluster of 4 cores and take ~40 ns per KiB when 3 or 4 of them load, which
bounded the step (8 cores: 102 ns per group from memory, 61 with the
activations in the TCM and the weights still streamed from memory). After
quantizing, an IME call copies the activations and their scales into the TCM
of each pair, one half per core of the pair (`_ime_stage`), and the tiles of a
pair read that copy (`runtime/spacemit/BuddySpacemitTcm.c`, specific to
SpacemiT's `/dev/tcm`, maps the TCM and gives each CPU its pair's). A copy
must fit in 768 KiB: K = 1536 takes one pass of 144 KiB; K = 8960 two passes
of 140 groups (420 KiB), the second one resuming the sums of the first from
the output, so that the results are those of one pass, bit for bit. Without
the TCM (another process holds it, or `BUDDY_SPACEMIT_TCM=0`) the tiles read
the activations from memory, with the same results. Programs that use the TCM
otherwise, such as SpacemiT's spine runtime, must not run at the same time as
the model.

Prefill attention on the matrix engine (`prefill_ime`, head_dim a multiple
of 64 and a KV cache length a multiple of 64; otherwise the RVV kernel):
`smt.vfwmadot` multiplies two 8 x 8 fp16 blocks into f32. The f32 KV caches
stay what decode reads; a prefill call first packs the keys up to the last
row of the chunk into fp16 B operands, K by 8-dimension chunks and V by
blocks of 8 keys. A work item is 8 query rows of a head: RoPE, the scale and
fp16 give the A operands of Q; `k3_attn_ime_qk` computes S = Q K^T for 8 key
blocks per call (one Q and one K load per 8 dimensions, 8 `vfwmadot`); the
causal softmax runs on the vector units in f32 and writes P in fp16, which
is already the A layout of P V; `k3_attn_ime_pv` computes 64 dimensions of
O = P V per call, scaled by 1 / l into the output. The two matrix loops are
functions of the IME module; the host tests define them without the IME
(`build_kernels(..., emulate_ime=True)`).

## Results

SpacemiT K3, 8 A100 cores, `buddy-cli`, greedy:

| | prefill, 458 tokens | decode after 458 tokens | decode from a short context |
| --- | --- | --- | --- |
| buddy-mlir `w4g32` | 1.24 s (370 tok/s) | 23.6 tok/s | 26.8 tok/s |
| llama.cpp-tools-spacemit 0.1.9, Q4_0, Q4_0 LM head | 1.95 s (pp458: 235 tok/s) | 24.8 tok/s (tg128 @ d458) | 26.6 tok/s (tg128) |
| the same, Q6_K LM head (`llama-quantize` default for Q4_0) | 1.95 s (234 tok/s) | | 24.5 tok/s |

The one-row matmul changes (K split, sliced quantization, 6 threads for the
streaming ones) raised decode from 26.52 to 27.36 tok/s (275 generated
tokens, `--max-tokens 768`, 3 runs each); the K split changes the
summation order, wikitext-2 perplexity 43.52 -> 43.55 (40 chunks of 512).

llama.cpp was measured on the same board, run as an ordinary process (it
places its threads on the A100 cores itself). `w4g32` quantizes every Linear
weight like Q4_0, the LM head included, while llama.cpp's Q4_0 files keep the
LM head in Q6_K: 191 instead of 131 MB read per decoded token. The fair
comparison is with a Q4_0 LM head (`llama-quantize --output-tensor-type
q4_0`): prefill is 1.58 times faster; decode is on par from a short context
and slower after long prompts (900 tokens: 21.3 against 23.3 tok/s), where
the decode attention kernel (one work item per head: 12 heads on 8 threads,
the K / V of a KV head read by each of its 6 heads) and the f32 KV cache cost
more than llama.cpp's. Decode streams the weights from DRAM (868 MB per
token). Prefill runs the layers' matmuls on the matrix engine,
3.4 to 3.7 times faster than with the RVV tiles (64 tokens: 2.40 -> 0.70 s,
458: 9.6 -> 2.58 s, 900: 17.7 -> 5.03 s), and its attention too, which saves
more the longer the prompt (64 tokens: 0.70 -> 0.69 s, 458: 2.57 -> 2.30 s,
900: 5.02 -> 4.28 s): the attention of a chunk at position 960 takes 1.8
instead of 4.4 ms per layer. The kernels are declared as reading their
arguments (only the attention writes, its KV caches), so bufferization no
longer copies the arguments of each kernel call (five single-threaded copies
per layer), and the arena faults its pages in when the model is loaded: 64
tokens 0.69 -> 0.42 s, 458: 2.29 -> 1.60 s, 900: 4.28 -> 3.09 s, faster
than llama.cpp. The tiles reading their activations from the TCM take the
IME kernels of a layer from 5.3 to 4.0 ms (64 tokens 0.42 -> 0.34 s, 458:
1.59 -> 1.27 s, 900: 3.08 -> 2.48 s), with the same text; without the TCM
(`BUDDY_SPACEMIT_TCM=0`) 458 tokens take 1.65 s. The chunks whose logits are
unused skip the LM head (458: 1.27 -> 1.24 s, 900: 2.48 -> 2.40 s).

Perplexity on wikitext-2 (test set, chunks of 512 tokens, 40 chunks, the
second half of each scored; the same token ids for both: `buddy-cli
--perplexity`, see `docs/Runtime.md`, and `llama-perplexity -c 512 --chunks
40`):

| | perplexity |
| --- | --- |
| llama.cpp, f16 weights | 40.03 |
| llama.cpp Q4_0, Q6_K LM head | 43.19 |
| llama.cpp Q4_0, Q4_0 LM head | 43.86 |
| llama.cpp Q4_0, Q4_0 LM head, one token per call (`-ub 1`) | 45.24 |
| buddy-mlir `w4g32` (decode path) | 42.89 |

With the same weight format, `w4g32` scores slightly better than llama.cpp; a
Q6_K LM head would lower llama.cpp's by 1.5%. `buddy-cli --perplexity` runs
the decode kernels; the matrix-engine prefill kernels are not scored.

The matrix engine computes the products of a group in fp16 and the activation
scales are f16, so the logits differ slightly from those of the RVV tiles,
and greedy decoding departs from the RVV text after a few dozen tokens (the
three prompts above: after 116 to 328 characters), with an equally coherent
text. Each IME kernel was run on a board against a numpy reference of the
exact int8 x int4 products: largest error 3e-4 relative to the largest
output, while int4 weights are 8% (RMS) off the float products. The IME
attention rounds Q, K, V and the probabilities to fp16: against a float
reference on a board, largest error 6e-4 relative to the largest output; its
text departs from that of the RVV attention after 95 to 328 characters.

The kernels also run on other targets, more slowly: on x86 (48 threads of a
Xeon Platinum 8575C) the same build prefills the 458 tokens in 1.7 s and
decodes 68-81 tok/s.

Decode attention: for each key, a head reduces 128 products to a score
(`vfredusum`, ~28 ns at LMUL 4) and the A100 waits for it in order; at
position 900 it took 332 us per layer, 9.4 ms per token. Scheduled for the
A100 (`kernels_a100`), the independent work of a key block is issued while a
reduction runs (284 us), and with the 12 heads computed two per work item
(6 items for 8 threads instead of 12, the key and value rows loaded once for
both) 261 us. Each head computes exactly what it did before: the same text.
Decode after 458 tokens 23.5 -> 24.7 tok/s, after 900 tokens 21.2 -> 22.7
tok/s; from a short context unchanged.

The unrolled key block then spilled vector registers (46 stores and 55
reloads of 512 bytes per block of 16 keys and two heads) and broadcast each
probability to the 128 lanes with a `vrgather.vi` (18 ns at LMUL 4, four
times an fma). The keys of a block are now loops: the scores go through a
stack buffer into the vector of the block, and each value row is scaled by
its probability read back as a scalar (`vfmacc.vf`). The operations and
their order are the same, and so are the results: at position 900 the
attention takes 146 instead of 253 us per layer, 19 instead of 26 us at
position 63. Decode after a short prompt 27.0 -> 27.6 tok/s, after 458
tokens 25.2 -> 26.5, after 900 tokens 23.3 -> 25.1, with the same text.

In decode, the residual adds after the o and down projections are computed
by those kernels (`fuse_residual`, [K3Qwen3VLMoE.md](K3Qwen3VLMoE.md)) instead
of a serial loop between them; the sums are the same, and so is the text.
3 alternating runs: decode after a short prompt 27.05 -> 27.18 tok/s, after
458 tokens 25.61 -> 25.77, after 900 tokens 24.30 -> 24.40.

## Decode attention in the VIR dialect

The decode attention is `_attn_decode_vir_fn` (`k3_w4.py`), written in the
VIR dialect ([DynamicVector.md](DynamicVector.md)) with its Python bindings
(`buddy_mlir.dialects.vir`), after the vector kernel `_attn_decode_fn` (which
the A210 kernels still use). The attention of a work item is one `vir.set_vl`
region of d / 2 = 64 lanes in which a head is its two RoPE halves, a
`!vir.vec<2x?xf32>`, and which yields the (max, sum) of each head:

- q is loaded, rotated (rotate_half is `vir.shuffle %neg_q, %q [1, 2]`,
  i.e. `[-q[1], q[0]]`, with cos / sin stored as two equal rows) and scaled
  in the region;
- the accumulators and the key and value rows are dynamic vectors, a score
  is a `vir.reduce` (with `reassoc`, i.e. `vfredusum`), the products with
  the values `vir.fma`;
- the online softmax over the 16 scores of a block is the vector code of the
  vector kernel, in the same order;
- with q / k norms (Qwen3), a region of its own sums the squares of the
  halves of each head first, as the vector kernel does.

`-vir-schedule` first orders the ops of each `set_vl` region for fewer
vectors live at once. The checked decode-attention kernels keep their
existing order. Then `-lower-vir-to-vector` sizes the vectors of a `set_vl` with
results for the target, whose options `compile_pipeline.kernels_lower_vir`
derives from the llc options of the kernels pipeline, so that they agree
(VLEN options that disagree are an error; `compile_pipeline.kernels_vir_passes`
gives both passes):

| Target (llc options) | VIR lowering |
| --- | --- |
| RVV of an exact VLEN (`+zvlVb` and `-riscv-v-vector-bits-max=V`, from `BUDDY_RISCV_VLEN`; the A100 pipelines: 1024 only) | scalable vectors for that VLEN (`rvv-vlen=V use-scalable=true`), valid on it only |
| RVV of no exact VLEN | scalable vectors for any VLEN (`use-scalable=true`, no `rvv-vlen`): strip-mined regions valid on any VLEN, a `set_vl` with results rejected |
| x86, Arm NEON, SVE (not sized by the pass yet), the host tests | fixed vectors for the host's registers |

On the A100 the two rows of a head (row-flattened) are one `vector<[8]xf32>`
of 128 lanes, LMUL 4, and `rotate_half` takes each row (`vector<[4]xf32>`)
and puts it in place: register moves.

The results are those of the vector kernel bit for bit, with and without
q / k norms (host tests). In the parallel body of the DeepSeek-R1 attention
(12 heads, 2 per work item), the key and value loops have the same
instructions as the vector kernel's (a reload of a spilled register sits
elsewhere in two blocks); the rotation of q per work item is
`vfneg` and register moves on one LMUL 4 group instead of arithmetic on two
LMUL 2 halves (178 vector instructions in both bodies). Decode, `buddy-cli`
greedy, three alternating runs, the same text:

| decode, tok/s | vector kernel | VIR kernel |
| --- | --- | --- |
| after 63 tokens | 28.26-28.49 | 28.10-28.58 |
| after 458 tokens | 26.82-27.13 | 27.02-27.04 |
| after 900 tokens | 25.37-25.41 | 25.29-25.77 |

With the scalable vectors (VLEN 1024) instead of the fixed ones, the
kernels are the same instructions but the rotation of q (4 `vmv2r` instead
of 8 `vmv1r`); decode, three alternating runs, the same text:

| decode, tok/s | fixed vectors | scalable vectors |
| --- | --- | --- |
| after 63 tokens | 27.06-27.19 | 27.53-27.66 |
| after 458 tokens | 25.86-26.03 | 26.18-26.34 |
| after 900 tokens | 24.37-24.68 | 24.59-25.06 |

Two builds with the same code differ by up to 2% in either direction, so a
difference below that is not one of the kernels. A first version made of
`set_vl` regions without results (strip-mined loops, nothing carried out but
through memory) had the accumulators, q and the scores of each block of 16
keys go through stack buffers and was 2-5% slower (one call at position 900:
150.7 instead of 147.0 us).

## Tests

- `tests/Python/test_k3_w4_kernels.py`: the kernels, compiled for the host by
  the `kernels` pipeline and run against numpy references (int4 matmuls
  plain / with bias / with RMSNorm / q, k, v / gate, up; one row and several;
  attention for decode and for a prefill chunk, KV cache update included;
  the `prefill_ime` attention with its two matrix loops emulated, against a
  reference rounded to fp16 like it; the decode attention, with and
  without q / k norms, also against the bits of the vector kernel).
- `tests/Python/test_compile_pipeline_vir.py`: the VIR lowering the kernels
  pipelines choose for each target, errors for VLEN options that disagree,
  and the decode attention lowered for the A100 (no masks) and rejected for
  a generic RVV build.
- `tests/Python/test_k3_w4_import.py`: a tiny random Qwen2 through the import:
  no Linear or attention op left, the kernels generated, the weight buffers of
  the sizes `gen_config.py` computed; and the same with `prefill_ime`.
- `tests/Python/test_k3_w4_ime.py`: the IME weight layout read back, the two
  kernel modules (IME tiles and attention loops), the passes over K of the
  TCM copies, and the `kernels_ime`
  pipeline down to the IME intrinsics and a riscv64 object. The host cannot
  run the IME instructions: the kernels' results are checked on a board, as
  above. `tests/Python/test_k3_w4_kernels.py` runs the IME tiles with their
  step emulated in scalar arithmetic (`build_kernels(..., emulate_ime=True)`:
  fp16 sums, no TCM), for one IME call and for chunks of several (in blocks
  of 64 rows, or `ime_direct` for a small K).

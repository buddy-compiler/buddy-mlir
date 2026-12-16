# BGE-Reranker-v2-M3

Score query/document pairs with the [BAAI checkpoint](https://huggingface.co/BAAI/bge-reranker-v2-m3).
The RAX runs the 24-layer XLM-RoBERTa encoder and its trained classification
head. Each output line is a raw relevance logit. Larger scores indicate greater
predicted relevance for a given query. The pair tokenizer uses this checkpoint's
`tokenizer.json`, the XLM-R separator sequence `</s></s>`, longest-first
truncation, and right padding.

## Build on x86 Linux

Use a configured Buddy checkout with its Python frontend, PyTorch, Transformers
and a local copy of the checkpoint. The optimized spec also requires OpenBLAS
headers and its shared library. Set `MODEL_DIR` to the checkpoint directory.
From the repository root run

```bash
python tools/buddy-codegen/build_model.py \
  --spec models/bge_reranker/specs/f32_x86.json \
  --build-dir build-models/bge_reranker-x86 \
  --local-model "$MODEL_DIR" \
  --cmake-args=-DBUDDY_MLIR_BUILD_DIR="$PWD/build" \
  --cmake-args=-DLLVM_DIR="$PWD/llvm/build/lib/cmake/llvm" \
  --cmake-args=-DMLIR_DIR="$PWD/llvm/build/lib/cmake/mlir" \
  --cmake-args=-DBUDDY_RAX_EMBED_PAYLOAD=OFF
```

The FP32 baseline uses `specs/f32.json`. The optimized spec transposes eligible
weights offline and lowers compatible FP32 matrix multiplies to CBLAS. Both
use the same checkpoint. Set the integer fields `batch_size` and `max_seq_len`
in a copy of the spec to compile a different shape. Sequence length includes
four special tokens. Keep each deployed RAX alongside its matching weight
file, tokenizer, runner, kernels and runtime libraries.

## Cross-compile for SpacemiT K3 A100

Use the same checkpoint as the x86 build. The K3 spec uses one FP16 weight
file, FP32 accumulation in IME GEMMs, and FP32 output logits. It scores one
pair at a time with a padded length of 128 tokens. For longer documents,
increase `max_seq_len` and rebuild. IME requires the product of batch size
and padded length to be divisible by eight. The default Flash Attention kernel
requires batch size one, 16 heads of dimension 64, and a padded length
divisible by 64. Input pairs may have any valid length up to that limit.

With a configured host build and RISC-V toolchain, run

```bash
CMAKE_GENERATOR=Ninja python tools/buddy-codegen/build_model.py \
  --spec models/bge_reranker/specs/f16_k3.json \
  --build-dir build-riscv/bge_reranker-k3 --target bge_reranker_rax \
  --local-model "$MODEL_DIR" --is-rvv-crosscompile \
  --riscv-gnu-toolchain "$RISCV_INSTALL" \
  --riscv-mlir-c-runner-utils "$RISCV_INSTALL/lib/libmlir_c_runner_utils.so" \
  --riscv-llvm-build-dir "$RISCV_MLIR_BUILD" \
  --buddy-mlir-build-dir "$BUDDY_BUILD" \
  --cmake-args=-DLLVM_DIR="$LLVM_BUILD/lib/cmake/llvm" \
  --cmake-args=-DMLIR_DIR="$LLVM_BUILD/lib/cmake/mlir" \
  --cmake-args=-DBUDDY_RISCV_VLEN=1024 \
  --cmake-args=-DBUDDY_RISCV_ENABLE_ZFH_ZVFH=ON \
  --cmake-args=-DBUDDY_RAX_EMBED_PAYLOAD=OFF
```

Copy the RAX, shared libraries, tokenizer and `arg0.data` from the model
build directory to the board alongside the RISC-V `buddy-cli`. On K3
systems with AI thread registration and A100 cores 8–15, run

```bash
echo "$$" > /proc/set_ai_thread
LD_LIBRARY_PATH="$PWD" OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=threads \
  taskset -c 8-15 ./buddy-cli --model ./bge_reranker.rax \
  --prompt '["What is the capital of France?", "Paris is the capital of France."]'
```

### FP16 compilation

The K3 spec selects the shared prefill pipeline with VLEN 1024, vector
width 64 and 32-column IME panels. `derive_encoder_optimizations` validates
`ime_prefill_packing` with the same rules as Qwen3. The extra
`prepack_ime_weights` flag opts into offline packing for this encoder.
The frontend packs 144 single-use projections into
`[N/32, K/8, 4, 8, 8]` panels. The pooler keeps its ordinary weights
even though its matrix has the same shape as several projections.

The importer exports the ordinary TOSA and Linalg graph. The shared
`subgraph` pipeline runs `-fuse-encoder` before TOSA lowering, then
`-lower-encoder` after bufferization and before OpenMP conversion.
The compiler checks the fusion counts and the number of prepacked GEMMs.
The generated functions are private to the subgraph. Deploy the model
library, RAX and `arg0.data` from the same build. Rebuild and replace
the weights if packing changes.

With the eight-thread K3 pool, each worker stages prepacked weights in
a private slot in its core pair's tightly coupled memory (TCM). For a
1024-wide reduction, one 32-column panel occupies 64 KiB. At 512 or more
rows the worker stages two adjacent panels (128 KiB) and processes both
for each 16-row input tile. This reuses 32 KiB of packed activations
before moving to the next tile. For the FFN down projection each slot
holds one 256 KiB panel. Q, K and V reuse the same packed input.

Set `BUDDY_SPACEMIT_TCM=0` to disable staging at run time. If TCM is
disabled, unavailable or too small, the workers read the original panels.
For the 4096 by 1024 FFN down projection each pair then shares a quarter
of the columns and writes alternating 16-row tiles. Other shapes and
incomplete tile pairs keep the column-parallel schedule. Both schedules
use the same checkpoint.

### Mid-end passes

The shared encoder passes fold projection biases into their consumers,
keep the feed-forward GELU at rank two and reuse the existing elementwise
fusion and vector math passes. With `fuse_gelu_pack`, the IME lowering
writes each 32-value result directly into four groups of eight for the
down projection. The `vectorize_single_row` option preserves the FP16
rounding of the original BLIS tail for the pooler.

With `fuse_layer_norm`, the TOSA pass combines the three embedding
lookups and the initial normalization when all type IDs are zero.
Position IDs and padding handling stay in the graph. The same pass
matches the other 48 residual normalizations.
The generated MLIR uses FP16 additions followed by ordered FP32
reductions. It preserves the offsets of views into the weight file.

With Flash Attention, the TOSA pass checks and replaces all 24 bidirectional
attention patterns. The fused kernel reads Q, K and V directly from the
projection outputs in token order. Each worker adds biases while packing
one head at a time, then writes the merged output in token order. This
eliminates five whole-tensor transposes per layer. The kernel processes
eight queries and 64 keys at a time. It applies the additive padding mask
and skips trailing tiles that contain only padding.

Both attention products use the same 8-by-64 IME tile lowering.
QK computes eight queries against 64 keys. PV multiplies the FP16
probabilities by V across all active keys. Both accumulate in FP32. BGE retains its bidirectional padding mask
and does not apply RoPE, a causal mask or a decoder KV cache.

Each worker packs the active K and V of a head into its TCM slot once
and reuses them for all query tiles. The slot needs 256 bytes per active
token rounded up to a 64-key tile. When the slot is unavailable or too
small the same computation uses thread-local stack storage. The eight
query rows keep the IME block order across softmax. The kernel reduces
maxima and sums within each row, interleaves two vector exponentials,
and feeds the packed probabilities directly to the PV kernel. Each tile
uses scratch space for eight rows at the compiled sequence length.

The generated softmax skips mask arithmetic when all active keys are
visible. It retains a fully masked row to preserve the finite additive
mask semantics. To compile the unfused graph, set `flash_attention` to
`false`. The fused implementation uses both IME products together.

## Run

```bash
rax=build-models/bge_reranker-x86/models/bge_reranker/bge_reranker.rax
OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 build/bin/buddy-cli \
  --model "$rax" --prompt '["What is the capital of France?", "Paris is the capital of France."]'
```

For several pairs, pass `--prompt-file pairs.jsonl` with one JSON array per
line. The runner processes successive batches, pads a final partial batch, and
prints one score per real pair in input order. `--no-stats` suppresses timing
output. Without it, stderr reports non-padding tokens, forward latency, and
tokenization plus forward latency for each batch. Model loading is outside
those per-batch measurements.

The initial RAX interface was informed by [Buddy-MLIR PR 854](https://github.com/buddy-compiler/buddy-mlir/pull/854).

For a repeatable comparison with Transformers, run
`benchmarks/ModelBench/BgeReranker/compare.py` with `--model-dir`, `--rax`,
`--buddy-cli`, and the compiled `--length` and `--batch-size`. Pin the process
to the same physical cores for each configuration. The default is two warmups
and the median of three measured batches at eight threads. The script checks
the effective token counts and FP32 logits (absolute tolerance 0.001).

## x86 verification

The FP32 RAX was compiled and tested on an Intel Xeon Platinum 8575C. The
checkpoint SHA-256 was `d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286`.
All six Chinese and English query groups retained the Transformers ordering
across 18 scored pairs. Maximum absolute logit error was 0.000026.
Token IDs and attention masks matched on 48 cases.

The table gives median forward latency for a full batch in milliseconds.
Each process used eight threads on the same eight physical cores. Measurements
used two warmup batches and three timed batches on a shared host.

| Batch | Tokens per pair | Buddy FP32 baseline | Buddy FP32 optimized | Transformers FP32 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 1154.3 | 325.1 | 80.4 |
| 4 | 128 | 10316.5 | 3775.0 | 444.9 |
| 1 | 512 | 15582.6 | 4904.9 | 467.2 |

In a separate 512-token profile, the 24 intervals between attention-score
and attention-value products took 1.53 s in total. The intervals between
the feed-forward expansion and contraction took another 1.47 s. Together
they accounted for 65% of the 4.60 s forward pass. They include softmax
and GELU respectively, along with adjacent data movement.

## K3 end-to-end pair scoring

These measurements use the full BGE reranker through `buddy-cli` on K3
with eight A100 cores and batch size one. Each build uses the same FP16
checkpoint and the same packed weights. The inputs and run counts follow
the Buddy implementation in
`benchmarks/ModelBench/BgeReranker/compare.py`. The FP32 comparison against
Transformers in that script is separate from this K3 timing.

For each compiled length, set `length` to 128 or 512 and run the following
from the deployment directory.

```bash
length=128
python3 - "$length" > pairs.jsonl <<'PYTHON'
import json, sys
pair = ["Where is Paris?", "Paris is in France. " * int(sys.argv[1])]
for _ in range(5):
    print(json.dumps(pair))
PYTHON
echo "$$" > /proc/set_ai_thread
LD_LIBRARY_PATH="$PWD" OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=threads \
  taskset -c 8-15 ./buddy-cli --model ./bge_reranker.rax --prompt-file pairs.jsonl
```

Discard the first two requests and take the median `pair_scoring_ms` for
the next three. This includes parsing the pair, tokenization and inference.
It excludes model loading.

### Mid-end pass comparison

Both K3 FP16 builds use the same packed weights and eight A100 cores.
The baseline generated separate attention and normalization functions
in Python. The new build lowers these operations in the subgraph with
`-fuse-encoder` and `-lower-encoder`.

The two builds ran alternately for three rounds at each compiled length.
The table shows the median of the three run medians in milliseconds,
with the range of run medians in parentheses.

| Tokens | Previous FP16 | Mid-end FP16 | Latency change |
| ---: | ---: | ---: | ---: |
| 128 | 93.23 (91.58–94.35) | 92.84 (92.44–92.93) | -0.41% |
| 512 | 326.27 (324.46–327.17) | 323.82 (321.86–326.94) | -0.75% |

The run ranges overlap at both lengths. All 72 scores printed by
`buddy-cli` matched, including 48 closely ranked candidates.
All 20 query groups retained their ordering. This comparison checks
agreement between the two FP16 implementations on this sample.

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

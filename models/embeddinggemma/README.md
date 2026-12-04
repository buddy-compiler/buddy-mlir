# EmbeddingGemma

Buddy compiles [google/embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m)
into a fixed-shape `.rax` for `buddy-cli`. One forward runs the Gemma3 encoder,
masked mean pooling, two dense layers, and L2 normalization. It returns one
768-dimensional embedding per input.

## Build and run

Start with a configured Buddy build with Python packages enabled. Use its Python
environment with `torch`, `transformers`, and `sentence_transformers`, and a
local Hugging Face snapshot of the model. See the [Buddy build instructions](../../README.md).
Run the following commands from the repository root:

```bash
export EMBEDDINGGEMMA_MODEL_PATH=/path/to/embeddinggemma-300m
cmake --build build --target python-package-buddy-mlir
python3 tools/buddy-codegen/build_model.py \
  --spec models/embeddinggemma/specs/f32.json \
  --build-dir build --local-model "$EMBEDDINGGEMMA_MODEL_PATH"
cmake --build build --target buddy-cli

./build/bin/buddy-cli \
  --model ./build/models/embeddinggemma/embeddinggemma.rax \
  --prompt "The quick brown fox jumps over the lazy dog"
```

The RAX package includes the runner, compiled model, weights, and tokenizer.
Use `buddy-cli --model` with the `.rax` package, which supplies the compiled
shape and weight metadata required by the runner. Inference needs no Python.
Rebuild older RAX packages to include the weight layout tag.

## Configuration

[The default F32 spec](specs/f32.json) compiles batch size 1 and sequence length
128. Change `batch_size` / `max_seq_len` and rebuild with `--spec` for another
shape. Use integers with `batch_size >= 1` and `max_seq_len >= 2`. For direct
CMake builds, select the spec with `BUDDY_EMBEDDINGGEMMA_SPEC` and build
`embeddinggemma_rax`.

For a compiled batch of size B, pass `--prompt-file` with exactly B input
lines and `--batch-size B`. Use `--no-stats` for JSON output only.

Both checked-in specs compile the model's OpenMP regions for four threads.
Update `num_threads` in the spec and rebuild to change this count. CMake uses
one thread if the field is omitted.

## SpacemiT K3

Use the [cross-compilation setup](../../docs/CrossCompilingRaxFile.md) and the
standard model target:

```bash
make riscv-model-embeddinggemma-k3_fp16_comp3 \
  RISCV_MODEL_LOCAL="$EMBEDDINGGEMMA_MODEL_PATH"
make riscv-cli
```

The default outputs are
`build-riscv/embeddinggemma-k3_fp16_comp3/models/embeddinggemma/embeddinggemma.rax`
and `build-cross-rv/bin/buddy-cli`. Copy both to the board, then run:

```bash
OMP_PROC_BIND=FALSE sh -c \
  'echo 0 > /proc/set_ai_thread &&
   exec taskset -c 8,10,12,14 ./buddy-cli \
     --model embeddinggemma.rax --prompt "hello world"'
```

Adjust the CPU mask to the assigned A100 cores. For direct CMake builds,
select [the IME spec](specs/k3_fp16_comp3.json), set
`BUDDY_RISCV_ENABLE_ZFH_ZVFH=ON` and `BUDDY_RISCV_VLEN=1024`.
IME requires `batch_size * max_seq_len` divisible by 8. An F32 spec may set
`"target_cpu": "spacemit-a100"` to select A100 LLVM scheduling.

## Implementation

- **IME.** All 168 encoder attention and feed-forward Linear projections use
  compensated FP16 `high*high + 2^-11 * (low*high + high*low)` with F32
  accumulation and output. Weights are packed offline. Use the model library and
  weights from the same build because F32 and IME have different weight layouts.
- **RVV and lowering.** Use BLIS-style MatMul and RVV attention BatchMatMul,
  fold transposes, and release temporary buffers after their last use. The
  default F32 spec uses standard math lowering. The K3 spec adds fused encoder
  RMSNorm, `linalg-flatten-elementwise`, and vectorized GELU and Softmax using
  `polynomial-approximate-math=ops=tanh` and `approximate-vector-exp`.
  Attention QK/PV, pooling, both final dense layers, and final L2 normalization
  remain F32.
- **Runner.** Integer-ID BPE looks up symbol pairs while preserving vocabulary
  IDs and merge order. A read-only `mmap` of `arg0.data` avoids the heap copy.
  The importer publishes weights atomically. The runner checks the weight
  layout tag, file size, and the library's compiled shape before inference.
  The manifest's `params_size` counts the four-byte tag as one extra slot.
  The spec's `params_size` counts the parameters sent to the compiled model.

`embeddinggemma_ime.py` implements the compensated operand split, scaling,
correction, and packed layout. It reuses the shared A100 MMA and F32 RMSNorm
emitters and MLIR kernel builders. The shared `kernels_ime` pipeline lowers
the generated module for A100.

## Recorded K3 results

The final comparison covered batches 1, 2, and 4 at 128, 256, and 512 tokens on
four A100 cores with four threads. Each configuration had three measured runs
per shape with warm weight pages and a fresh process per run. First-forward
latency excludes tokenization and model setup. Peak RSS covers the whole
process.

The optimized RAX (`51b8ba5a`, `fp16_comp3`) was 23.24–38.24× faster on the
first forward than the F32 RAX baseline (`9c8e15c7`) and 7.11–19.03× faster
than native HF F32. Peak process RSS fell 71.6–93.5% relative to the RAX
baseline. All 81 measured runs met the HF F32 accuracy gate of cosine
similarity > 0.99 and maximum absolute error < 1e-5. The optimized RAX reached
a maximum absolute error of 5.66e-7 and a minimum cosine similarity of
0.9999999999976.
These speedups include a change in precision. Full workload tables and
profiling are in [PR #1070](https://github.com/buddy-compiler/buddy-mlir/pull/1070).

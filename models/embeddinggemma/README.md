# EmbeddingGemma

Buddy compiles `google/embeddinggemma-300m` into a fixed-shape `.rax` for
`buddy-cli`. The Gemma3 encoder, masked mean pooling, two dense layers, and
L2 normalization produce one 768-dimensional embedding per input.

## Build and run

Run the build commands from the repository root with `torch`, `transformers`,
and `sentence_transformers` in the build's Python environment. Use a local
model snapshot. To download one, accept the access terms on the
[Hugging Face model page](https://huggingface.co/google/embeddinggemma-300m).

### Host F32

Use a configured build with Python packages enabled. See the
[Buddy build instructions](../../README.md).

```bash
cmake --build build --target python-package-buddy-mlir
python3 tools/buddy-codegen/build_model.py \
  --spec models/embeddinggemma/specs/f32.json \
  --build-dir build --local-model /path/to/embeddinggemma-300m
cmake --build build --target buddy-cli

./build/bin/buddy-cli \
  --model ./build/models/embeddinggemma/embeddinggemma.rax \
  --prompt "The quick brown fox jumps over the lazy dog"
```

### SpacemiT K3

The Make targets build the cross-compilation dependencies and select VLEN
1024 and Zfh/Zvfh for the K3 model.

```bash
make riscv-model-embeddinggemma-k3_fp16_comp3 \
  RISCV_MODEL_LOCAL=/path/to/embeddinggemma-300m
make riscv-cli
```

Copy the default outputs to the board.

- `build-riscv/embeddinggemma-k3_fp16_comp3/models/embeddinggemma/embeddinggemma.rax`
- `build-cross-rv/bin/buddy-cli`

The default `.rax` embeds the model, weights, tokenizer, runner, and runtime
libraries. With `BUDDY_RAX_EMBED_PAYLOAD=OFF`, also copy the referenced files
from the same build and preserve their paths relative to the `.rax`.

On the board, use the assigned A100 cores in the `taskset` mask.

```bash
OMP_PROC_BIND=FALSE sh -c \
  'echo 0 > /proc/set_ai_thread &&
   exec taskset -c 8,10,12,14 ./buddy-cli \
     --model embeddinggemma.rax --prompt "hello world"'
```

## Configuration

Both checked-in specs compile batch size 1, sequence length 128, and four
OpenMP threads. Set `batch_size`, `max_seq_len`, or `num_threads` in the spec
and rebuild. Batch size and thread count default to 1 when omitted. Use at
least two tokens for BOS and EOS, within the checkpoint's 2048-token limit.
The K3 IME spec requires `batch_size * max_seq_len` divisible by 8.

Pass exactly one line per batch row with `--prompt-file`. The optional
`--batch-size` checks the compiled batch size. A single `--prompt` is used
for every row. Supply task prefixes explicitly when comparing with HF
`encode_query` or `encode_document`. Use `--no-stats` to suppress run logs.

For direct CMake builds, set `BUDDY_BUILD_EMBEDDINGGEMMA_MODEL=ON` and
`BUDDY_EMBEDDINGGEMMA_MODEL_PATH`, select the spec with
`BUDDY_EMBEDDINGGEMMA_SPEC`, and build `embeddinggemma_rax`. When
cross-compiling the K3 spec, set `IS_RVV_CROSSCOMPILE=ON`,
`BUDDY_RISCV_ENABLE_ZFH_ZVFH=ON`, and `BUDDY_RISCV_VLEN=1024`.

## Implementation

The K3 spec uses compensated FP16 operands for all 168 encoder Linear
projections, with offline weight packing and F32 accumulation and output.
It reuses the shared A100 MMA and `kernels_ime` pipeline, with fused F32
RMSNorm and shared passes for elementwise flattening and vectorized GELU
and Softmax. Attention QK/PV, pooling, both final dense layers, and L2
normalization stay F32. The default F32 spec uses standard math lowering.

The runner uses C++ BPE and read-only weight mapping. It checks the weight
layout, file size, and compiled shape before inference. Inference needs no
Python.

## Recorded K3 results

The measurements cover batches 1, 2, and 4 at 128, 256, and 512 tokens on four
A100 cores. Each implementation ran each shape three times in fresh processes
with four threads and warm weight pages. First forward excludes tokenization
and setup. Peak RSS covers the whole process.

The optimized `fp16_comp3` RAX (`51b8ba5a`) ran the first forward 23.24–38.24×
faster than F32 RAX (`9c8e15c7`) and 7.11–19.03× faster than native HF F32.
Peak RSS fell 71.6–93.5% relative to F32 RAX. These comparisons include the
precision change. All 81 measured runs passed the HF F32 accuracy gate
(cosine similarity > 0.99 and maximum absolute error < 1e-5). The 27
optimized runs reached a maximum absolute error of `5.66e-7` and a minimum
cosine similarity of `0.9999999999976`. Full tables and profiling are in
[PR #1070](https://github.com/buddy-compiler/buddy-mlir/pull/1070).

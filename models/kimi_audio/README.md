# Kimi-Audio-7B-Instruct

Model integration and CPU W8A16 optimization for
[moonshotai/Kimi-Audio-7B-Instruct](https://huggingface.co/moonshotai/Kimi-Audio-7B-Instruct)
(`MoonshotKimiaForCausalLM`: 28-layer Qwen2.5-7B trunk + 6 MIMO audio-transformer
layers branching after layer 21, dual `lm_head` and `mimo_output` heads,
`9,735,127,168` active FP16 parameters ≈ 19.47 GB).

This integration accepts text prompts and evaluates the language-model trunk
and MIMO transformer heads. It reports text/audio token IDs; it does not
implement audio input processing or waveform synthesis. The current runner
supports one prompt and greedy decoding, with static shape limits from the
selected spec.

The C++ tokenizer reads the checkpoint's BPE merge ranks, but its
word/space/punctuation pre-segmentation is an approximation. Exact token-ID
parity with the official tokenizer is not established, particularly for
Unicode punctuation, contractions and whitespace. The performance and
packing-equivalence checks use the same tokenizer on both sides; they
do not establish official-model quality parity.

Use the exact Kimi-Audio-7B-Instruct snapshot identified above. Before reusing
a local download, check its model configuration and checkpoint tensor names;
a similarly named DeepSeek, Qwen, or other model is not interchangeable.

## Architecture & Packaging

- **FP16: single shared weight file (`arg0.data`)**: Prefill (`forward.mlir` /
  `subgraph0.mlir`) and Static KV-Cache Decode (`decode_forward.mlir` /
  `decode_subgraph0.mlir`) share the exact same pre-transposed `[K, N]` FP16
  weights across Prefill and Decode.
- **W8A16**: `arg0.data` stores FP16 embeddings, norms, biases and scales;
  `arg1.data` (or `packed/arg1.data`) stores shared INT8 linear weights.
- **Zero-copy `mmap` weight loading**: `KimiAudioRunner` maps `arg0.data`
  read-only via `mmap(PROT_READ, MAP_SHARED)` without heap duplication.
- **In-place KV cache**. The runner owns full-length K and V buffers.
  Decode writes each layer at the supplied position, masks later slots
  and returns only the two logits tensors. The Decode pipeline uses
  `-eliminate-memref-copy` to make these indexed writes update the inputs.
  Rebuild the runner and model together for the `forward_decode_inplace` ABI.
- **Native `tiktoken.model` tokenizer**: Packaged directly from the model
  snapshot and executed in pure C++ (`KimiAudioTokenizer.h`).
- **Dual-stream output**: Computes and reports both `text_logits` and
  `audio_logits` argmax token streams per step.

## Build (Host x86_64 FP16 Baseline)

```bash
python3 tools/buddy-codegen/build_model.py \
  --spec models/kimi_audio/specs/f16.json \
  --build-dir build-models/kimi_audio-f16 \
  --local-model /path/to/Kimi-Audio-7B-Instruct \
  --target kimi_audio_rax
```

For W8A16, use `models/kimi_audio/specs/w8a16.json` and the separate
`build-models/kimi_audio-w8a16` build directory.

## Shared packed W8A16 weights on x86

Enable packed weights in an existing W8A16 model build with
`-DBUDDY_KIMI_AUDIO_X86_PACKED_WEIGHTS=ON`, then build `kimi_audio_rax`.
The default is OFF. The importer applies the shared W8A16 graph transform before lowering,
validates every matrix by unpacking it, and exports `packed/arg1.data` for
both prefill and decode. The resulting package contains one
shared INT8 weight payload.

Each matrix uses `[N / 64, K, 64]` panels. Decode keeps four independent
panels in registers for larger projections. The separate
`dequant-matmul-vectorization-packed` pass handles prefill with four-row
microkernels and 16-column vectors. It preserves the original FP16
128-element reduction blocks, including separate multiply/add operations
for incomplete eight-row groups. Packed operations carry an explicit
`buddy.packed_panel` attribute and unsupported consumers fail compilation.

The option currently supports native x86 W8A16 builds with KV decode.
Disabling it restores the original exported graphs and weight payload
through the same incremental build target.

## Shared packed W8A16 weights on K3 A100

Use `specs/w8a16_k3.json` in the existing
`build-riscv/kimi_audio-w8a16_k3` cross-build directory, with
`-DBUDDY_KIMI_AUDIO_PACKED_WEIGHTS=ON`. Keep `BUDDY_RISCV_VLEN=1024`
and reuse the configured RISC-V toolchain. This option defaults to OFF;
the existing x86-only option remains supported.

Prefill and Decode share the same `[N / 64, K, 64]` INT8 payload. Decode
uses the packed RVV GEMV path with `widen-packed-fma=true`. INT8 weights
convert exactly to FP16, allowing LLVM to select widening RVV FMA with
FP32 accumulation in the original reduction order. The pass option defaults
to OFF and only applies to packed W8A16. On K3, `max-block-columns=64`
assigns one contiguous panel per parallel iteration. This gives the eight
cores 56 equal work items for a 3584-column projection.

Prefill uses the packed GEMM pass with
`a100-ime=true`: each worker uses `ime.dequant_pack_b` to convert and scale
eight INT8 rows at a time in registers. A segmented store writes directly
into the packed FP16 panel for `ime.gemm_f16`, eliminating the intermediate
`K x 32` buffer. When M is divisible by 16, two adjacent 8-row blocks
share each B load in registers. Other supported shapes use 8-row blocks.
Both paths preserve FP16 dequantization
and the existing IME FP32 accumulation without allocating full FP16
weight matrices. Single-row Prefill output heads preserve the existing full-K FP16 FMA
reduction through the packed vector path. The pass also recognizes fused
cast/scale producers and rejects unsupported packed consumers.
GQA fusion is independent of weight packing. Enable
`-DBUDDY_KIMI_AUDIO_DECODE_GQA=ON` for native x86 or K3 A100; the
existing x86-only option remains supported. This reuses the shared
explicit-attention matcher and online-softmax lowering for all 34 Decode
layers, without repeating KV heads. Affine head parallelism is lowered
before OpenMP conversion on both targets. The option defaults to OFF.
The fused attention uses FP32 intermediates and changes reduction order;
do not assume bit-identical outputs. Short K3 runs showed faster Decode
with a change in audio token selection and slightly higher text perplexity
on two short samples. Broader model-quality validation remains pending.

## Optimization maintenance notes

The measured x86 W8A16 configuration enables both
`BUDDY_KIMI_AUDIO_X86_PACKED_WEIGHTS` and `BUDDY_KIMI_AUDIO_X86_DECODE_GQA`.
The latter fuses all 34 decode attention layers using grouped KV heads and
online softmax. Its explicit-attention matcher is part of the shared
`frontend/Python/graph/transform/fuse_ops.py`, alongside the SDPA matcher.
Head counts and cache length come from graph metadata; the importer checks
that every decode layer was fused.

Code ownership:

- `frontend/Python/graph/transform/pack_decode_weights.py`: the shared
  `pack_quantized_matmul_weights` transform validates both graphs, packs each
  INT8 parameter once, and annotates consumers before MLIR lowering.
- `codegen/import_kimi_audio.py`: calls shared transforms and exports graphs
  and the shared payload. `--reuse-existing-weights` reuses plain exported
  buffers when present and verifies the saved parameter map; no checkpoint
  loading or requantization is needed for a graph-only rebuild. A fresh build
  still loads and exports weights normally.
- `DequantMatMulVectorizationPacked.cpp`: independent packed prefill GEMM pass.
- `DequantMatMulVectorizationDecode.cpp`: decode GEMV, including packed panels.
- `DequantMatMulUtils.h`: shared dequantization recognition and consumer checks.
- `CMakeLists.txt` and `codegen/lower_to_obj.sh`: options, dependencies and
  selection of import options, the matching weight payload and lowering pipeline.
  CMake resolves options into one effective spec; lowering reads the packed
  attributes directly from the imported graph, with no post-export rewrites.

Compiler sources above are under `midend/lib/Conversion/MatMulOptimization`.
Keep numerical rounding and reduction order unchanged during maintenance.
The packed layout, offset handling and unsupported-consumer guards are covered
by `tests/Conversion/dequant-matmul-{decode-packed,packed}.mlir`; decode K
blocking is covered by `dequant-matmul-decode-k-block.mlir`.

Reuse the existing compiler and model build directories. For model-only
changes, incrementally build `kimi_audio_rax` in its existing model build;
do not delete import stamps or regenerate original weights for cleanup.
Profiling scratch files belong in that build directory, not model sources.

For further K3 work, establish a board baseline before changing SIMD widths,
register blocking or thread placement. Confirm GQA lowering independently.

Shared frontend regression tests: `tests/Python/test_explicit_gqa_attention.py`
and `tests/Python/test_quantized_weight_packing.py`. The existing plain weight
export remains an import cache; the packaged model contains only one INT8 payload.

# PaddleOCR-VL

PaddleOCR-VL-0.9B OCR vision-language model with
[lvyufeng/PaddleOCR-VL-0.9B](https://huggingface.co/lvyufeng/PaddleOCR-VL-0.9B),
served through the `buddy-cli` / `.rax` runtime. The build imports the full
SigLIP vision encoder + projector + ERNIE-style decoder + LM head from the
HuggingFace remote code, compiles the fixed-shape OCR forward graph to MLIR,
links `paddleocr_model.so`, and packs a `paddleocr.rax` manifest plus an
`InferenceRunner` plugin that `buddy-cli` loads at run time.

The FP16 K3 variant (`specs/f16_k3.json`) runs full end-to-end OCR text
generation (Prefill + static KV-cache Decode + C++ `tokenizer.json` decoding)
directly from a local PNG/JPEG image. The original F32 spec remains available
for single-shot last-token logits.

`specs/f16_k3.json` is the SpacemiT K3 A100 variant (`"ime": true`,
`"kv_cache": true`). It traces a real OCR sample and the official `OCR:` prompt
with FP16 weights and activations (plus 82 FP32 auxiliary parameters), exports
Prefill and Decode graphs that share the same weight buffers (`arg0.data` /
`arg1.data`) with zero duplication, and decodes the generated token sequence
into text in C++.

## Prerequisites

- A built LLVM/MLIR and `buddy-mlir` (see the top-level [README](../../README.md)),
  configured with `-DBUDDY_MLIR_ENABLE_PYTHON_PACKAGES=ON`.
- The Python environment that `buddy-mlir` was built against, with `torch`,
  `transformers`, `numpy`, `Pillow`, `einops`, and the Buddy Python frontend available.
  This is only needed at **build time** to import the PyTorch model; the
  packaged `.rax` has no Python dependency at run time (see Notes).
- A local HuggingFace `lvyufeng/PaddleOCR-VL-0.9B` snapshot directory
  (including the remote-code files `modeling_paddleocr_vl.py`,
  `configuration_paddleocr_vl.py`, `image_processing_paddleocr_vl.py`,
  `processing_paddleocr_vl.py`). The repository intentionally does not provide
  a default local path.

## Build

`paddleocr` is wired through `buddy_add_model(MODEL_KIND single_forward)` with
its own importer/manifest generator (`codegen/import_paddleocr.py` /
`codegen/gen_paddleocr_manifest.py`, the same pluggable
`IMPORT_SCRIPT`/`MANIFEST_SCRIPT` mechanism Whisper and YOLOv8 use), and is
registered in `tools/buddy-codegen/build_model.py`.

For a host build (including x86), use the F32 single-forward smoke test.
It produces last-token logits for a fixed synthetic input.

```bash
cd buddy-mlir
conda activate buddy

python3 tools/buddy-codegen/build_model.py \
  --spec models/paddleocr/specs/f32.json \
  --build-dir build \
  --local-model /path/to/PaddleOCR-VL-0.9B
```

For SpacemiT K3 A100 RVV cross-compilation (`VLEN=1024`, FP16 IME enabled via
`"ime": true` in `specs/f16_k3.json`):

```bash
python3 tools/buddy-codegen/build_model.py \
  --spec models/paddleocr/specs/f16_k3.json \
  --build-dir build-rv \
  --local-model /path/to/PaddleOCR-VL-0.9B \
  --is-rvv-crosscompile \
  --riscv-gnu-toolchain /path/to/riscv-toolchain \
  --riscv-omp-shared /path/to/libomp.so \
  --riscv-mlir-c-runner-utils /path/to/libmlir_c_runner_utils.so \
  --riscv-llvm-build-dir /path/to/llvm-build-rv \
  --cmake-args=-DBUDDY_RISCV_VLEN=1024 \
  --cmake-args=-DBUDDY_RISCV_ENABLE_ZFH_ZVFH=ON
```

The FP16 spec enables IME and exports two stages, `prefill` and `decode`.
PaddleOCR K3 IME requires `kv_cache=true` for these stages.
Each stage has a forward wrapper and a compute subgraph. Both wrappers use
the same parameter order and offsets in `arg0.data` and `arg1.data`.
CMake supplies `BUDDY_STAGE` and `BUDDY_GRAPH_KIND` to the lowering script.
Only prefill runs IME lowering, including tiled attention and patch projection.
Decode requires a tight layout with preserved offsets and disables affine
parallelization to keep its reductions serial.

The importer verifies the KV dimensions against the checkpoint and the full
pixel tensor shape against the processor output. It records these dimensions,
the image grid, image token count and fixed prompt in `kv_abi.json`. The
manifest generator rejects missing or stale metadata passed via `--import-abi`.
The runner checks the shape and dense strides of logits, keys and values before
reading either graph's results. The F32 single-forward path needs no KV file.

The K3 manifest declares both graph entry points in buffer argument order.
`forward` returns logits and the prompt keys and values. `forward_decode`
reads the token, positions, past keys and values, and mask. It returns logits
and one new key and value per layer and KV head. The runner appends them to
the cache. Both functions share the same constant weight packs.

The K3 pipeline folds single-use RHS transposes on tensors before
bufferization. It opts into same-shape elementwise fusion, patch projection,
and tiled attention. Each eight-row query tile reuses the packed keys and
values. The existing `lower-vector-softmax-erf` pass normalizes each valid
row in FP32 after scaling and masking, excluding packed padding. Sequences
with fewer than 16 keys use the unfused path. Tiling requires an explicit
last-axis softmax, neutral accumulators and private intermediate buffers.
The output must be a fresh allocation with no use before the
final fill, including through views that could overlap a broadcast mask.
Other blocks follow the existing unfused lowering. Decode keeps
strided KV subviews and uses the transposed-weight vector kernel for M=1.

`-DBUDDY_PADDLEOCR_MODEL_PATH` must point to a local HuggingFace-format
PaddleOCR-VL-0.9B snapshot directory (it is staged into the build as
`BUDDY_PADDLEOCR_MODEL_PATH` and forwarded to the importer via the
`PADDLEOCR_MODEL_PATH` environment variable).

The build emits these artifacts under `<build-dir>/models/paddleocr/`:

| File | Description |
| --- | --- |
| `paddleocr.rax` | Model manifest (embeds weights, `paddleocr_model.so`, `tokenizer.json`, runner) |
| `paddleocr_model.so` | Compiled kernels with `_mlir_ciface_forward` and, for KV, `_mlir_ciface_forward_decode` |
| `paddleocr_runner.so` | `InferenceRunner` plugin loaded by `buddy-cli` |
| `arg0.data` | Flattened weights (905,601,648 FP16 or 905,601,730 FP32 elements) |
| `arg1.data` | FP32 auxiliary weights for the FP16 variant (82 elements) |
| `input_ids.i64`, `attention_mask.i64`, `position_ids.i64` | Fixed FP16 prompt and position tensors embedded in the package |
| `tokenizer.json` | SentencePiece tokenizer with byte fallback, staged from the local snapshot |

## Run

Copy the FP16 `paddleocr.rax` to the target. The package includes the two
weight packs, fixed prompt tensors, tokenizer, runner and runtime libraries.
Only the CLI and an input image are needed alongside it. On a K3 with
A100 cores 8–15 and the AI thread registration interface, run the following
in the target shell.

```bash
printf '%s\n' "$$" > /proc/set_ai_thread
env OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=threads \
  taskset -c 8-15 ./buddy-cli --model ./paddleocr.rax \
    --image ./test_text.png --prompt "OCR:"
```

The C++ runner resizes images to 560 × 280 pixels. It accepts PNG/JPEG
files or a directory containing `pixel_values.f16`. For both inputs, the K3
runner reads the prompt IDs, attention mask and position IDs from the RAX
package and ignores any copies in the directory.
The FP16 graph uses the fixed prompt `OCR:`. Generation stops at EOS or
the available cache capacity (384 positions minus 213 prompt tokens gives
171 generated tokens, including the first prediction). Set `--max-tokens N`
to request a shorter output. A custom spec can set a smaller
`max_new_tokens` budget. Rebuild older packages to remove the 64-token cap.

Use `--no-stats` for JSON output alone. Check `finish_reason` for `eos` or
`length` before using the text. `total_time_s` covers prefill and decode.
`ocr_time_s` runs from image input through text decoding, including KV setup.
Measure the whole CLI process separately to include startup and model loading.
Set `BUDDY_PADDLEOCR_LOGITS_DUMP` to a file path to save the first prediction's
103,424 logits as FP32 values for comparison with the reference.

For the F32 smoke test, run
`./build/bin/buddy-cli --model ./build/models/paddleocr/paddleocr.rax --prompt "OCR:"`.

### K3 validation

On SpacemiT K3 (A100 CPUs 8–15, eight threads, VLEN 1024), we ran
`buddy-cli` with `--no-stats`, the fixed `OCR:` prompt and FP16 packages
built with LLVM `163d6a753b58`.

On a seven-line Chinese image, both the original tiled kernel (`71309e00`)
and the shared vector softmax produced the same 125 characters and line
breaks. All 95 tokens matched greedy PyTorch FP16 through EOS. First-step
logits differed slightly between kernels (maximum absolute difference
0.0625). After one warmup each, we alternated three runs per package.
Median prefill time changed from 28.06 to 27.83 s, image-to-text time from
68.48 to 68.27 s and CLI wall time from 71.87 to 71.64 s. The CLI ranges
overlapped (71.64–72.42 s and 71.49–72.12 s).

The earlier output-length comparison below used `e7749f4b` as the baseline
and `645f157c` as the updated build. We warmed up each package once per input
and alternated two measured runs each. The table reports medians.
CLI wall time includes startup, model loading, image input and text output.
Throughput is the reciprocal of CLI wall time for one image per process.

| Input and output limit | Package | Prefill | Decode | CLI wall | Images/s |
| --- | --- | ---: | ---: | ---: | ---: |
| [Sample](../qwen3_vl/test_text.png), 19 tokens | Baseline | 28.47 s | 7.65 s | 40.78 s | 0.0245 |
| Sample, 19 tokens | Updated | 28.25 s | 7.54 s | 39.88 s | 0.0251 |
| Six-line order, 64-token cap | Baseline | 27.87 s | 26.77 s | 58.72 s | 0.0170 |
| Six-line order, 64-token cap | Updated | 27.99 s | 26.53 s | 58.57 s | 0.0171 |
| Six-line order, 75 tokens to EOS | Updated | 27.70 s | 31.10 s | 62.85 s | 0.0159 |

The two short-image CLI runs ranged from 39.51 to 42.05 s on the baseline
and 39.65 to 40.10 s on the updated build. At 64 tokens the ranges were
58.69–58.76 s and 58.55–58.59 s. The four compiled graph objects were
byte-identical. These measurements do not establish a speedup. Peak process
RSS was approximately 4.45 GiB for both packages.

The baseline stopped mid-line on both synthetic 560 × 280 images. With the
new default the order completed in 75 tokens. An eight-line list of reference
numbers and dates completed in 160 tokens with `--max-tokens 160` (one run,
98.99 s CLI wall time). All three complete token sequences matched greedy
PyTorch FP16 generation, including EOS. All first-step logits matched the
baseline bit for bit. The sample still read `Buddy MLIR\nQwen3-VL OCR\n2026`.
These are single-image checks. PyTorch served as the accuracy reference.

On the sample, image input took 53 ms and the updated image-to-text path
took 36.50 s excluding model loading. A separate instrumented build measured
22.58 s for the vision encoder and projector and 5.03 s for the remaining
text prefill (two-run medians after warmup). Vision dominated short requests.
At 160 tokens, decode alone took 67.35 s. The instrumented build was excluded
from the CLI measurements above.

## Notes

- The `.rax` and other artifacts live in the **build** directory
  (`build/models/paddleocr/`), not in the source tree. Use the `build/` prefix
  in the `--model` path.
- **Original F32 fixed input.** The original compiled forward takes a fixed
  982-token sequence: 972 image tokens followed by 10 text tokens. The runner
  fills `pixel_values` with a fixed-size zero buffer (3888x3x14x14). The
  FP16 sample variant supports real local images as described above.
- **F32 text encoding.** The 10 text slots are filled
  from `--prompt` with a byte→token-id mapping (falling back to pad id 1 when
  no prompt is given). This is NOT a full Qwen byte-level BPE tokenizer, and
  outputs for arbitrary text will not match a Python reference run that uses
  the real tokenizer. The model was traced with these fixed text positions so
  the graph, weights, and manifest are self-consistent.
- **Remote-code patching.** PaddleOCR-VL loads via `trust_remote_code`. The
  importer stages a patched copy of the snapshot in a unique temporary directory
  (symlinks + a patched `modeling_paddleocr_vl.py`)
  so the vision+language path is Dynamo-fullgraph traceable; the original
  repo files are never modified. Import stops before tracing if a required
  source pattern occurs fewer or more times than expected.
- The MLIR forward ABI is
  `forward(weights, input_ids, pixel_values, attention_mask, position_ids) ->
  logits` with shapes `[905601730]`, `[1, 982]`, `[3888, 3, 14, 14]`,
  `[1, 982]`, `[3, 1, 982]` and `[1, 982, 103424]` respectively for the
  original F32 spec. The FP16 sample variant adds a second FP32 weight memref
  of 82 elements and emits `[1, 1, 103424]` FP16 logits.
- For a quick sanity check, compare the generated OCR text (or last-token
  logits for the F32 spec) against PyTorch `AutoModelForCausalLM.from_pretrained(...)`.

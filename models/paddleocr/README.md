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
  `configuration_paddleocr_vl.py`, `image_processing.py`,
  `processing_paddleocr_vl.py`). The repository intentionally does not provide
  a default local path.

## Build

`paddleocr` is wired through `buddy_add_model(MODEL_KIND single_forward)` with
its own importer/manifest generator (`codegen/import_paddleocr.py` /
`codegen/gen_paddleocr_manifest.py`, the same pluggable
`IMPORT_SCRIPT`/`MANIFEST_SCRIPT` mechanism Whisper and YOLOv8 use), and is
registered in `tools/buddy-codegen/build_model.py`:

```bash
cd buddy-mlir
conda activate buddy

python3 tools/buddy-codegen/build_model.py \
  --spec models/paddleocr/specs/f16_k3.json \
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
Each stage has a forward wrapper and a compute subgraph. Both wrappers use
the same parameter order and offsets in `arg0.data` and `arg1.data`.
CMake supplies `BUDDY_STAGE` and `BUDDY_GRAPH_KIND` to the lowering script.
The K3 lowering script enables attention and patch fusion only for prefill.
Decode requires a tight layout with preserved offsets and disables affine
parallelization to keep its reductions serial.

The importer checks the KV dimensions against the loaded model and writes
`kv_abi.json` alongside the two graphs. CMake passes that file to the manifest
generator via `--import-abi`. A missing or mismatched contract stops packaging.
The runner checks the shape and dense strides of logits, keys and values before
reading either graph's results. The F32 single-forward path needs no KV file.

The K3 pipeline folds single-use RHS transposes on tensors before
bufferization. It opts into same-shape elementwise fusion, patch projection,
and tiled attention with FP32 softmax. The attention kernel requires an
explicit last-axis softmax, neutral accumulators and private intermediate
buffers. The output must be a fresh allocation with no use before the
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
| `paddleocr_model.so` | Compiled MLIR kernels (exports `_mlir_ciface_forward`) |
| `paddleocr_runner.so` | `InferenceRunner` plugin loaded by `buddy-cli` |
| `arg0.data` | Flattened weights (905,601,648 FP16 or 905,601,730 FP32 elements) |
| `arg1.data` | FP32 auxiliary weights for the FP16 variant (82 elements) |
| `input_ids.i64`, `attention_mask.i64`, `position_ids.i64` | Fixed FP16 prompt and position tensors embedded in the package |
| `tokenizer.json` | Qwen-style tokenizer, staged from the local snapshot |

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
files or a directory with all three fixed tensors and `pixel_values.f16`.
The FP16 graph is specific to the prompt `OCR:`. Use `--no-stats` for JSON
output alone. The JSON field `total_time_s` covers prefill and decode.
Image preprocessing and token-to-text conversion are reported separately.
Set `BUDDY_PADDLEOCR_LOGITS_DUMP` to a file path to save the first prediction's
103,424 logits as FP32 values for comparison with the reference.

For the F32 smoke test, run
`./build/bin/buddy-cli --model ./build/models/paddleocr/paddleocr.rax --prompt "OCR:"`.

### K3 validation

With `specs/f16_k3.json`, the repository sample
[`test_text.png`](../qwen3_vl/test_text.png) produced
`Buddy MLIR\nQwen3-VL OCR\n2026`. One warmup and two measured processes
used the same package, eight A100 cores, VLEN 1024, 213 prefill tokens
and 18 decode steps including EOS. The three runs returned the same 19 IDs
and identical first-step logits. All 19 IDs matched greedy FP16 generation
from the original PyTorch model. First-step logits had cosine similarity
0.999933 and maximum absolute difference 0.170 versus PyTorch. These
measurements used LLVM `163d6a753b58`.

| Measured run | Prefill | Decode | Decode tokens/s | Prefill + decode |
| --- | ---: | ---: | ---: | ---: |
| 1 | 28.13 s | 7.57 s | 2.38 | 35.70 s |
| 2 | 27.98 s | 7.71 s | 2.33 | 35.69 s |

These graph timings exclude loading, image preprocessing and text decoding.
This sample checks the fixed OCR path. It does not measure corpus accuracy.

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
  repo files are never modified.
- The MLIR forward ABI is
  `forward(weights, input_ids, pixel_values, attention_mask, position_ids) ->
  logits` with shapes `[905601730]`, `[1, 982]`, `[3888, 3, 14, 14]`,
  `[1, 982]`, `[3, 1, 982]` and `[1, 982, 103424]` respectively for the
  original F32 spec. The FP16 sample variant adds a second FP32 weight memref
  of 82 elements and emits `[1, 1, 103424]` FP16 logits.
- For a quick sanity check, compare the generated OCR text (or last-token
  logits for the F32 spec) against PyTorch `AutoModelForCausalLM.from_pretrained(...)`.

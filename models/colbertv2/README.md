# ColBERTv2.0 retrieval

Build a token-level retrieval model from the
[ColBERTv2.0 checkpoint](https://huggingface.co/colbert-ir/colbertv2.0).
The RAX exports separate query, document and MaxSim entry points. The two
encoders share a single read-only weight mapping. Each request runs at batch
size one. Scoring a list encodes the query once and processes documents in
input order. This package does not construct a corpus index.

## Build

Use a Buddy build with the Python frontend enabled. The snapshot must contain
`model.safetensors`, `config.json`, `artifact.metadata` and `tokenizer.json`.
The importer uses PyTorch, Transformers, Safetensors and Tokenizers.
Set `MODEL_DIR` to the local snapshot. Run from the repository root.

```sh
export CMAKE_GENERATOR=Ninja
python3 tools/buddy-codegen/build_model.py \
  --spec models/colbertv2/specs/f32.json --target colbertv2_rax \
  --build-dir build-models/colbertv2-f32 --local-model "$MODEL_DIR" \
  --cmake-args=-DBUDDY_MLIR_BUILD_DIR="$PWD/build" \
  --cmake-args=-DLLVM_DIR="$LLVM_BUILD/lib/cmake/llvm" \
  --cmake-args=-DMLIR_DIR="$LLVM_BUILD/lib/cmake/mlir"
```

For K3 A100, set `RISCV_INSTALL` to the target toolchain containing the
OpenMP and MLIR runtime libraries and `RISCV_MLIR_BUILD` to the cross LLVM
build. The FP16 baseline uses RVV without IME. Layer normalization, softmax,
token normalization and MaxSim operate in FP32.

```sh
python3 tools/buddy-codegen/build_model.py \
  --spec models/colbertv2/specs/f16_k3.json --target colbertv2_rax \
  --build-dir build-riscv/colbertv2-f16_k3 --local-model "$MODEL_DIR" \
  --is-rvv-crosscompile --riscv-gnu-toolchain "$RISCV_INSTALL" \
  --riscv-omp-shared "$RISCV_INSTALL/lib/libomp.so" \
  --riscv-mlir-c-runner-utils "$RISCV_INSTALL/lib/libmlir_c_runner_utils.so" \
  --riscv-llvm-build-dir "$RISCV_MLIR_BUILD" --buddy-mlir-build-dir "$PWD/build" \
  --cmake-args=-DLLVM_DIR="$LLVM_BUILD/lib/cmake/llvm" \
  --cmake-args=-DMLIR_DIR="$LLVM_BUILD/lib/cmake/mlir" \
  --cmake-args=-DBUDDY_RISCV_VLEN=1024 \
  --cmake-args=-DBUDDY_RISCV_ENABLE_ZFH_ZVFH=ON
```

## Run

Set `RAX` to `<build-dir>/models/colbertv2/colbertv2.rax`. Use the
`buddy-cli` matching the target architecture. For K3 run on A100 cores
with VLEN 1024. The embedded RAX needs no Python at run time.

```sh
buddy-cli --model "$RAX" --no-stats --prompt '{"query":"Capital of France?","documents":["Paris is the capital of France.","Berlin is in Germany."]}'
buddy-cli --model "$RAX" --no-stats --prompt '{"query":"Capital of France?"}'
buddy-cli --model "$RAX" --no-stats --prompt '{"document":"Paris is the capital of France."}'
```

The first request returns an array of relevance scores. Larger values indicate
a closer match. Single-input requests return token IDs, attention and scoring
masks, and 128-dimensional embeddings. Queries have 32 positions including
the query marker and augmented mask positions. Documents are truncated or
padded to 180 positions. Padding and ASCII punctuation are excluded from the
document maximum. The scorer sums the per-query-token maxima.

### Short documents

Both entry points use the same encoder. A document that fits in 32 positions
including `[CLS]`, the document marker and `[SEP]` runs on the 32-position
graph with its original document IDs and masks. This leaves room for 29
WordPiece tokens, including punctuation. The runner zero-fills the remaining
embedding rows for the 180-position document API and MaxSim. Longer inputs
use the full document graph. This applies to both standalone encoding and
scoring, with each document in a list dispatched independently.

## K3 IME variant

For the IME build use the same K3 command with
`--spec models/colbertv2/specs/f16_k3_ime.json` and
`--build-dir build-riscv/colbertv2-f16_k3_ime`. Keep the baseline build.
Both variants use the same checkpoint and widen normalization to FP32.
The IME variant also widens dot products to FP32.
The query graph runs at 32 positions. To meet the eight-row tile constraint,
the full document graph appends four masked positions internally, then slices
the projection back to the original 180 positions. Neither the tokenizer
limit nor the MaxSim input length changes.

The IME spec enables the following optimizations. To compare versions,
change the flags in a copy of the spec and use a separate build directory.

* `prepack_ime_weights` stores each FP16 projection once in N32/K8 panels
  shared by the two encoders. It preserves file size and element values.
  Keep the generated model library and weight file together. Plain RVV and
  packed IME weights have different byte orders. Disabling this flag restores
  row-major weights and run-time panel packing.
* `ime_prefill_fold_zero_init` clears the FP32 accumulator registers when
  a fresh output allocation is immediately initialized from a private,
  immutable positive-zero constant and consumed by a full-tile GEMM.
  Other GEMMs still read and accumulate the original output values.
* `ime_prefill_pair_rows` requires `ime_prefill_fold_zero_init`. For each
  eligible GEMM it loads one B panel per K step for two adjacent 8-row
  blocks, keeping the two sets of FP32 accumulators independent. The
  32-row graph uses two 16x32 tiles per panel. The 184-row graph uses
  eleven 16x32 tiles and one 8x32 tail. The packed file layout is unchanged.
  Disable pairing first when testing without zero initialization folding.
* `prefill_balance_parallel_loops` distributes independent rows when the
  outer trip count alone leaves an uneven workload across the team. It
  keeps the innermost loop available for vectorization. With this option,
  `prefill_max_serial_trip_count` sets the upper bound for running small
  scalar maps and fills on the caller. Set the bound to zero to keep
  these loops parallel.
* `prefill_elide_omp_barrier` skips the loop barrier when an OpenMP parallel
  region contains only one eligible worksharing loop. Threads still join
  at the end of the parallel region.
* `prefill_vectorize_exp_erf` fuses pointwise operations and uses FP32
  polynomial approximations for GELU's erf and the softmax exponential.
  Each 3072-wide GELU row uses 32 lanes per step. The 184-wide softmax uses
  8 lanes to cover the row without a tail. Rounding can change embeddings
  and scores.
* `prefill_vectorize_div_rsqrt` uses the same vector widths for eligible
  FP32 division and reciprocal square root loops. It requires
  `prefill_vectorize_exp_erf`. Division and square root keep their normal
  FP32 semantics. The reduction order stays unchanged.

Omit `--no-stats` to log elapsed milliseconds per stage on stderr
(`query_ms`, `document_ms`, `maxsim_ms`). Document time includes copying
short inputs and padding their output. These times exclude model loading,
tokenization, JSON, MaxSim mask preparation and output checks. Use
repeated requests in the same prompt file, discard the first as warmup and
alternate baseline and IME processes on the same cores. Recheck embeddings
and scores for each build before reporting timings.

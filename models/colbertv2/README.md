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

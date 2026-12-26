# SmolVLM2-500M single-image generation

Ask a question about one image with
`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`. Video and image tiling are
unsupported. Both targets allow 256 positions including 64 image tokens
and the chat template. K3 automatically uses the 128-position graphs for
short requests and grows the KV cache if generation continues.

## Build

From the repository root, set `MODEL` to the local checkpoint directory
and `HOST_BUILD` to the host Buddy build. Use the matching LLVM build
and a Python environment with the Buddy frontend, PyTorch and safetensors.

```bash
export MLIR_DIR="$LLVM_BUILD/lib/cmake/mlir"
export LLVM_DIR="$LLVM_BUILD/lib/cmake/llvm"
python3 tools/buddy-codegen/build_model.py \
  --spec models/smolvlm2/specs/f32.json \
  --build-dir build-models/smolvlm2-f32 \
  --buddy-mlir-build-dir "$HOST_BUILD" --local-model "$MODEL"
```

For K3 FP16 IME, set `RISCV_INSTALL` to the cross toolchain prefix and
`RISCV_MLIR_BUILD` to the target LLVM build. The host LLVM tools must
include `opt` and `llc`. Rebuild the entire package after changing a spec
because prefill and decode share the same packed weights.

```bash
python3 tools/buddy-codegen/build_model.py \
  --spec models/smolvlm2/specs/f16_k3_ime.json \
  --build-dir build-riscv/smolvlm2-f16_k3_ime \
  --local-model "$MODEL" --buddy-mlir-build-dir "$HOST_BUILD" \
  --is-rvv-crosscompile \
  --riscv-gnu-toolchain "$RISCV_INSTALL" \
  --riscv-omp-shared "$RISCV_INSTALL/lib/libomp.so" \
  --riscv-mlir-c-runner-utils "$RISCV_INSTALL/lib/libmlir_c_runner_utils.so" \
  --riscv-llvm-build-dir "$RISCV_MLIR_BUILD" \
  --cmake-args=-DBUDDY_RISCV_VLEN=1024 \
  --cmake-args=-DBUDDY_RISCV_ENABLE_ZFH_ZVFH=ON
```

## Run

Use the target's `buddy-cli` with `<build-dir>/models/smolvlm2/smolvlm2.rax`.
Supply plain text. The runner adds the image marker and chat template.

```bash
OMP_NUM_THREADS=8 buddy-cli --model smolvlm2.rax \
  --image example.png --prompt 'Describe this image.' --stream-jsonl
```

The final JSON contains `text`, `generated_tokens` (including EOS) and
`finish_reason` (`eos`, `length` or `context_length`). Omit `--stream-jsonl`
to print only the result. Use `--max-tokens 1` for a single forward pass
or `--prompt-file` for one independent request per line.

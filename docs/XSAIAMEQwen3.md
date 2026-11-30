# Qwen3 on the XSAI matrix unit (`prefill_xsai_ame`)

The `f16` variant of Qwen3-0.6B with `"prefill_xsai_ame": true` runs the
matmul of prefill on the XSAI matrix unit (the Zames and Zmasync extensions
of the XSAIAME dialect): complete 128 x 128 C tiles of f32 elements, and
A/B rows of 512 bits. Decode stays on RVV: its matmul have one row, which the
matrix unit would pad to 128. The model is cross-compiled on an x86 host into
one `.rax` file for `buddy-cli`; it runs single-threaded on the user-mode
NEMU, whose matrix unit has these tile dimensions.

## Build

Prepare the cross-compilation inputs as in
[CrossCompilingRaxFile.md](CrossCompilingRaxFile.md) (a RISC-V GNU toolchain,
the riscv64 OpenMP and `mlir_c_runner_utils` libraries, a cross-compiled LLVM
build). The host LLVM (`llvm/build`) must be the one with the XSAI target
features (`llc -mattr=help` lists `zames` and `zmasync`). Then:

```bash
python3 tools/buddy-codegen/build_model.py \
  --spec models/qwen3/specs/f16_xsai_ame.json \
  --build-dir build \
  --local-model ${QWEN3_MODEL_DIR} \
  --cmake-args=-DBUDDY_RISCV_ENABLE_ZFH_ZVFH=ON \
  --is-rvv-crosscompile \
  --riscv-gnu-toolchain ${BUILD_RISCV_GNU_TOOLCHAIN_DIR} \
  --riscv-omp-shared ${RISCV_OMP_SHARED} \
  --riscv-mlir-c-runner-utils ${RISCV_MLIR_C_RUNNER_UTILS} \
  --riscv-llvm-build-dir ${RISCV_LLVM_BUILD_DIR} \
  --buddy-mlir-build-dir ${BUDDY_MLIR_BUILD_DIR}
# -> build/models/qwen3/qwen3.rax
```

The spec (`models/qwen3/specs/f16_xsai_ame.json`) is `f16.json` with one
thread and the matrix unit:

```json
{
  "hf_model_path": "Qwen/Qwen3-0.6B",
  "model_family": "qwen3",
  "variant": "f16",
  "max_token_len": 128,
  "num_threads": 1,
  "prefill_xsai_ame": true,
  "weights_override": {
    "total": 596049984
  }
}
```

`prefill_xsai_ame` needs the variant `f16` and a RISC-V build
(`--is-rvv-crosscompile` or a RISC-V host), excludes the A100 IME prefill
(`ime_prefill_shapes`, `ime_prefill_packing`), and is not supported with
layer partitioning. The model id gets the suffix `_xsai_ame`.

## Run

```bash
riscv64-nemu-user -L /usr/riscv64-linux-gnu -U LD_LIBRARY_PATH \
  -E BUDDY_RAX_PAYLOAD_DIR=${PAYLOAD_DIR} -E OMP_NUM_THREADS=1 \
  buddy-cli --model qwen3.rax --prompt Hello --max-tokens 20 \
  --temperature 0 --seed 1 --stream-jsonl
```

`--max-tokens` counts the prompt: "Hello" in the Qwen3 chat framing is 9
tokens, so 20 generates the prefill token and 11 decode tokens.

The model library checks the matrix unit of the CPU when it loads
(`runtime/xsai/BuddyXsaiAme.c`): it reads the tile dimensions (CSRs `tlenb`,
`trlenb` and `alenb`) under a `SIGILL` guard and stops the process with a
message on a CPU without the matrix unit, or whose tiles are not those the
code is compiled for, instead of dying of an illegal instruction in the first
matmul or computing wrong results. Like the VLEN check
(`runtime/rvv/BuddyRvvVlen.c`), it checks the core of the thread that loads
the library, once.

## How it works

| Piece | Where |
| --- | --- |
| Spec option, model id, `compilation.prefill.xsai_ame` | `gen_config.py` (`derive_prefill_xsai_ame`) |
| f16 matmul accumulate in f32, as mma does; the result is rounded to f16 once, after the whole reduction | `-linalg-promote-xsai-ame-accumulator` |
| Tensor matmul tiled into complete tiles, only the tails zero-padded | `-linalg-tensor-matmul-pad-tile` |
| The weight views get a provable unit inner stride | `-assume-tight-memref-layout` |
| Complete-tile matmul to XSAIAME, then to the XSAI LLVM intrinsics; matrix stores complete before scalar code reads them | `-linalg-to-xsai-ame`, `-lower-xsai-ame=synchronous=true` |
| The passes run on the prefill subgraph only; llc gets `+zames,+zmasync` | `compile_pipeline.py` (`build_stages`, pipeline `subgraph`) |
| Load-time check of the matrix unit, linked into the model library | `buddy_model.cmake`, `runtime/xsai/BuddyXsaiAme.c` |

The tensor passes run before bufferization, the others after it, in the
`buddy-opt` stage of the `subgraph` pipeline. Of the 197 matmul of the
prefill subgraph, the 196 of the layers (q, k, v, o, gate, up, down) run on
the matrix unit. The LM head multiplies by the transposed embedding
(`f16.json` ties them), which `-linalg-to-xsai-ame` does not take: it stays
on RVV, as do the attention and the elementwise ops.

## Results

On the user-mode NEMU with the matrix unit (single thread, the command
above), the model generates

```text
<think>
Okay, the user said "Hello". I need
```

| Run | Time | Guest instructions |
| --- | --- | --- |
| Prefill of 128 positions (`[Prefill]` of a run with `--max-tokens 8`) | 2347 s | 207.1 G (whole run) |
| Whole run, prefill and 11 decode tokens (wall clock) | 2521 s | 226.2 G |

The same 12 tokens come from the vector build of the spec without
`prefill_xsai_ame`, built for and run on the x86 host. Hugging Face
Transformers (greedy, f32 and f16 alike) generates
`<think>\nOkay, the user just said "Hello".`: the first six tokens are the
same, and both Buddy builds differ from it at the seventh in the same way.

Under `qemu-riscv64` (RVV, no matrix unit) the same `.rax` stops when the
model library loads, in about 2 s:

```text
buddy model: built for the XSAI matrix unit (Zames and Zmasync), but this CPU or its kernel has none.
```

## Tests

- `tests/Conversion/XSAIAME/linalg-promote-accumulator.mlir`: the f32
  accumulator from a splat, a fill or any C; the matmul the pass leaves.
- `tests/Conversion/XSAIAME/linalg-promote-accumulator-execution.mlir`: the
  sum of 4096 f16 ones, 4096 with the promotion and 2048 without.
- `tests/Python/test_compile_pipeline_xsai_ame.py`: the passes and llc
  features of the prefill pipeline only, and a Qwen3-like prefill matmul
  with a weight argument through the stage that bufferizes down to the mma
  intrinsic.

# Qwen3 on the XSAI matrix unit (`prefill_xsai_ame`)

With `"prefill_xsai_ame": true`, the `f16` variant of Qwen3 runs the matmul
of prefill on the XSAI matrix unit (Zames, Zmasync): complete 128 x 128 C
tiles of f32 elements, A/B rows of 512 bits. Decode stays on RVV: its matmul
have one row, which the matrix unit would pad to 128.

`models/qwen3/specs/f16_xsai_ame.json` is `f16.json` with one thread and
this option. The option needs the variant `f16` and a RISC-V build, excludes
the A100 IME prefill, and is not supported with layer partitioning. The
model id gets the suffix `_xsai_ame`.

## How it works

| Piece | Where |
| --- | --- |
| Spec option, `compilation.prefill.xsai_ame` | `gen_config.py` (`derive_prefill_xsai_ame`) |
| The f16 matmul of the prefill graph accumulate in f32, as mma does, and are rounded to f16 once, after the whole reduction | graph transform `promote_matmul_accumulator`, applied after fusion by `import_model.py` |
| Matmul tiled into complete tiles, only the tails zero-padded | `-linalg-tensor-matmul-pad-tile` |
| Weight views get a provable unit inner stride | `-assume-tight-memref-layout` |
| Matmul to XSAIAME, then to the XSAI intrinsics; matrix stores complete before other code reads them | `-linalg-to-xsai-ame`, `-lower-xsai-ame=synchronous=true` |
| The passes run on the prefill subgraph only; llc gets `+zames,+zmasync` | `compile_pipeline.py` |
| Load-time check of the matrix unit | `runtime/xsai/BuddyXsaiAme.c`, linked by `buddy_model.cmake` |

Of the 197 matmul of prefill, the 196 of the layers run on the matrix unit.
The LM head (the transposed tied embedding) keeps f16 accumulation and stays
on RVV, as do the attention and the elementwise ops.

When the model library loads, it reads the tile dimensions (CSRs `tlenb`,
`trlenb`, `alenb`) under a `SIGILL` guard and stops the process with a
message on a CPU without the matrix unit or with other tile dimensions.

## Tests

- `tests/Python/test_promote_matmul_accumulator.py`: the graph transform.
- `tests/Python/test_compile_pipeline_xsai_ame.py`: the passes and llc
  features of the prefill pipeline only; a Qwen3-like prefill matmul reaches
  the mma intrinsic.

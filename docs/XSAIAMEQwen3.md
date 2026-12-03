# Qwen3 on the XSAI matrix unit (`prefill_xsai_ame`)

With `"prefill_xsai_ame": true`, the `f16` variant of Qwen3 runs the matmul
of prefill on the XSAI matrix unit (Zames, Zmasync): complete 128 x 128 C
tiles of f32 elements, A/B rows of 512 bits. Decode stays on RVV: its matmul
have one row, which the matrix unit would pad to 128.

`models/qwen3/specs/f16_xsai_ame.json` is `f16.json` with one thread and
this option. The option needs the variant `f16` and a RISC-V build, excludes
the A100 IME prefill, `arena`, and tiered KV cache, and is not supported with
layer partitioning. The model id gets the suffix `_xsai_ame`.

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
| Model-local reclaiming physical pool, shared by session storage and compiled graphs | `runtime/xsai/BuddyXsaiAllocator.c` |

Of the 197 matmul of prefill, the 196 of the layers run on the matrix unit.
The LM head (the transposed tied embedding) keeps f16 accumulation and stays
on RVV, as do the attention and the elementwise ops.

When the model library loads, it reads the tile dimensions (CSRs `tlenb`,
`trlenb`, `alenb`) under a `SIGILL` guard and stops the process with a
message on a CPU without the matrix unit or with other tile dimensions.

## Reserved physical memory

XSAI matrix loads/stores use one translated base address plus physical offsets;
ordinary Linux heap pages need not be physically contiguous. An XSAI model
therefore maps a reserved physical interval through `/dev/mem` and suballocates
it in user space. This is automatic for `prefill_xsai_ame`, not a global
replacement of `malloc` or `free`:

- weights are read directly into the pool, without a heap copy;
- persistent KV caches and logits also live in the pool;
- all compiled graphs of that model, including RVV decode and forward wrappers,
  use the pool through hidden generic MLIR allocation/free hooks;
- small integer session inputs remain ordinary allocations. Non-XSAI models
  retain their existing allocation path.

The pool is thread-safe, aligns allocations to at least 64 bytes, supports larger
power-of-two alignments, and coalesces freed blocks. Unlike the bump arena, it
keeps the buffer deallocation passes and reclaims temporary/returned buffers.
Session-owned buffers are freed before the model library is unloaded; returned
allocations shared by multiple result descriptors are freed only once.

Environment variables are read on the first pool allocation:

| Variable | Default | Meaning |
| --- | --- | --- |
| `BUDDY_XSAI_ALLOC_MODE` | `phys` | `phys`: map `/dev/mem`. `anon`: explicit host/user-mode testing only; anonymous pages are **not** guaranteed physically contiguous. |
| `BUDDY_XSAI_PHYS_BASE` | none | Required in physical mode: page-aligned physical base, decimal or `0x` hexadecimal, matching the guest DTB reservation. |
| `BUDDY_XSAI_POOL_MB` | `3000` | Pool size in MiB. Must fit entirely in the reserved interval, including weights, KV/logits, temporaries, and allocator overhead. |

For example, add this child to a `reserved-memory` node with two address cells
and two size cells, **before booting Linux**:

```dts
xsai_pool@c4800000 {
    reg = <0 0xc4800000 0 0xbb800000>; // 3000 MiB
    no-map;
};
```

Set `BUDDY_XSAI_PHYS_BASE=0xc4800000` when launching that model. Changing the
environment alone does not reserve RAM: the interval must not overlap the
kernel, initrd, devices, or another reservation. The guest needs `CONFIG_DEVMEM`,
permission to open `/dev/mem`, and a kernel policy that permits mapping this
reserved RAM. CMA and transparent huge pages are not required.

Only one process/model library may own a given physical interval at a time;
independent libraries/processes must not use overlapping pools. The allocator
does not arbitrate physical ownership across them. Invalid configuration, a
mapping failure, or pool exhaustion aborts with a diagnostic; it never silently
falls back to the Linux heap.

## Tests

- `tests/Python/test_promote_matmul_accumulator.py`: the graph transform.
- `tests/Python/test_compile_pipeline_xsai_ame.py`: the passes and llc
  features of the prefill pipeline only; a Qwen3-like prefill matmul reaches
  the mma intrinsic.
- `tests/Runtime/core/XsaiAllocatorTest.c`: alignment, adjacent-block coalescing,
  concurrent allocation/data integrity, and complete reuse after frees in
  explicit anonymous test mode.

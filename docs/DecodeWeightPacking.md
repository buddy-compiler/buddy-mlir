# Decode Weight Packing

This document describes decode weight panel-packing. It repacks the matmul
weights read by the decode phase into the layout its GEMV kernel walks, so the
inner loop reads memory contiguously instead of striding across pages.

The current implementation and validation use DeepSeek R1 as the worked example.
Other models can use the same flow, but each needs its weight shapes checked
against the packing constraints below before being enabled.

## Environment

Run from the repository root and activate the Python environment used for model
import:

```bash
cd buddy-mlir
conda activate buddy
```

## Background

Decode generates one token at a time, so every matmul is a GEMV (`m == 1`). Each
weight byte is read once and never reused, which means the phase is limited by
how the weights are laid out, not by how many of them there are.

`matmul-vectorization-decode` tiles `N` into `vecSize`-wide panels and reduces
over `K` inside each panel. For a row-major `B[K, N]`, consecutive `k` in that
inner loop are `N` elements apart:

| weight | shape (K x N) | inner-loop stride |
|--------|---------------|-------------------|
| q_proj, o_proj | 1536 x 1536 | 6 KB |
| gate_proj, up_proj | 1536 x 8960 | 35 KB |
| down_proj | 8960 x 1536 | 6 KB |
| lm_head | 1536 x 151936 | 594 KB |

Every iteration lands on a different page and the hardware prefetcher stops
working ahead. Panel-packing reorders each weight to

```
Bpacked[N/V][K][V]                        V = vecSize
offset(nt, k, v) = nt*K*V + k*V + v
```

so consecutive `k` are `V` elements apart: one contiguous stream. The same bytes
are moved, in a different order. This is the standard BLIS/oneDNN/ggml GEMV
prepack, and it can be done once at import time because decode weights are
static.

Packing permutes the bytes inside each weight. It does not change the weight's
shape, its offset, or the size of the parameter buffer, so the decode MLIR is
unchanged: the same function signature and the same subviews. The packing
produces a second parameter file, `arg0-decode.data`, alongside the primary
parameter file. By default Prefill reads the plain file and Decode reads
the packed one. A100 FP16 Prefill can also use its own packed layout as
described below.

The default Prefill and Decode kernels want different layouts.
Prefill is compute-bound at `m = 1024` -- its `matmul-vectorization-blis` kernel
reuses each resident tile of `B` across many rows of `A` -- and it reads
row-major `B`. Handing it packed bytes does not fail loudly: it reads them as
row-major and produces fluent but wrong output.

## K3 A100 FP16 Decode

The K3 spec selects IME GEMV projections by their logical `[K, N]` weight
shape. Each rule also specifies the physical order of its FP16 elements:

```json
{
  "decode_pack_vector_size": 32,
  "ime_decode_packing": [
    {"weight_shape": [1536, 8960], "packed_shape": [560, 192, 2, 8, 8]}
  ]
}
```

The axes are `[N / tile_n, K / 8, tile_n / 8, output lane, K lane]`.
The last two axes each have eight lanes. One to four native tiles fit in
the kernel's register allocation, giving 8, 16, 24, or 32 outputs per block.
The example generates 16 outputs per block. The compiler parallelizes over
output blocks and keeps their FP32 sums in registers across the K loop.
Unlisted projections use the RVV panel width. Regenerate both the Decode
weight file and compiled model after changing a rule.

GEMV accepts contiguous views with arbitrary base offsets. For dynamic
strides the compiler checks the descriptor before entering the tile loop.
The normal pipeline omits the hardware dot-product self-test. To diagnose
a board, pass `verify-fp16=true` to `lower-linalg-to-ime` to run the check
once per invocation of a function containing a selected matmul.

## Default Build Integration

Packing is off by default. It is enabled per spec, by setting
`decode_pack_vector_size` to the panel width, which must match the decode
`vector-size` in use:

```json
{
  "variant": "f32",
  "decode_pack_vector_size": 32
}
```

Ready-to-use DeepSeek-R1 specs are provided for both precisions:
`models/deepseek_r1/specs/f32_packed_decode.json` and
`models/deepseek_r1/specs/f16_packed_decode.json`. The FP16 path keeps the
weights packed as FP16 values and emits native `vector<32xf16>` loads and FMA.

`models/deepseek_r1/specs/f32_packed_decode.json` is the f32 DeepSeek R1 spec
with packing enabled. Build it the usual way:

```bash
python3 tools/buddy-codegen/build_model.py \
  --spec models/deepseek_r1/specs/f32_packed_decode.json \
  --build-dir build
```

When the spec enables packing, the importer runs the
`pack_decode_matmul_weights` graph transform over the decode graph and writes
decode's parameters to `arg0-decode.data`; `compile_pipeline.py` compiles decode
with `-matmul-vectorization-decode-packed` in place of the plain kernel; and
`gen_session.py` loads both parameter files and gives each phase the one it
expects.

Two restrictions are enforced at config time:

- f32, f16 and bf16 only. Quantized variants lay their weights out through the
  dequant kernels and are not in scope.
- Not supported together with `tiered_kv_cache`. Only `gen_impl` was taught to
  hand decode a different weight buffer, so `gen_impl_tiered` would give decode
  the plain weights while compiling it with the packed kernel.

`examples/BuddyDeepSeekR1` has its own packed target, built the usual way:

```bash
ninja buddy-deepseek-r1-packed-run
```

The FP16 example uses a separate target and output directory:

```bash
ninja buddy-deepseek-r1-packed-f16-run
./bin/buddy-deepseek-r1-packed-f16-run
```

It imports with `--pack-decode-weights --pack-vector-size 32` and writes its
artifacts to `packed_decode/` (FP32) or `packed_decode_f16/` (FP16), so they do
not clobber the plain outputs.

## Adapting To Other Models

The packed kernel selects per matmul, by shape. It cannot look at a memref and
tell packed bytes from plain ones, so a weight that was left unpacked but
compiled with the packed kernel is read through panel-layout addressing: a wrong
model, with no crash and no failing test.

`pack_decode_matmul_weights` therefore packs *every* matmul weight in the decode
graph and raises if it cannot pack one, rather than packing what it can. Because
there are then no exceptions, the pass can be given an empty `packed-shapes`,
which means "all", and there is no opt-in list to keep in step with the packer.

When enabling this for another model, check:

- **every** matmul weight can be packed. `N` must be divisible by the panel
  width for all of them, and each must be a parameter rather than a computed
  value. The transform refuses the graph otherwise, which is the intended
  behaviour; do not work around it by packing a subset.
- both matmul op types are covered. `MatmulOp`'s weight is `args[1]`,
  `AddMMOp`'s is `args[2]`. Projections with a bias import as `AddMMOp` -- in
  Qwen2 that is q/k/v -- and a version of the transform that handled only
  `MatmulOp` silently packed 113 of DeepSeek R1's 197 weights.
- weights that are not matmul operands are left alone. The embedding table in
  particular must not be packed: it is `[vocab, hidden]`, the transpose of
  `lm_head` and with an identical element count, and it is read by a gather. The
  transform selects by matmul operand rather than by size, so the embedding is
  excluded by construction, but any size-based heuristic added later would
  confuse the two.
- decode's parameter list is packed, not prefill's. The two graphs are traced
  separately and own separate parameter lists, though the tensors inside them
  are the same objects. The transform rebinds list entries
  (`_params_ref[i] = packed`) rather than mutating tensors in place. An in-place
  repack is visible through prefill's list as well and corrupts it.

Weight reuse (`BUDDY_MODEL_REUSE_WEIGHTS`) accounts for packing: the packed file
is a weight entry of its own, so a build in which it was never written is not
reused, and the panel width is recorded in `.buddy_weights_manifest.json`, so
changing it invalidates the reuse. This matters because the packed file is the
same size as the plain one, and a size check alone cannot tell one panel width
from another.

## Observed DeepSeek R1 Results

On the f32 DeepSeek R1 Distill Qwen 1.5B experiment, with 48 threads bound to
both NUMA nodes (`numactl --cpunodebind=0,1 --interleave=0,1 taskset -c 0-47`):

- Per-operator decode time, layer 0:

  | operator | plain | packed |
  |----------|-------|--------|
  | q_proj | 0.087 ms | 0.048 ms |
  | k_proj | 0.056 ms | 0.028 ms |
  | v_proj | 0.055 ms | 0.028 ms |
  | o_proj | 0.078 ms | 0.046 ms |
  | gate_proj | 0.519 ms | 0.315 ms |
  | up_proj | 0.446 ms | 0.241 ms |
  | down_proj | 0.411 ms | 0.234 ms |
  | lm_head (once per token) | 6.03 ms | about 1.5 ms |

- Decode throughput roughly doubles.
- Measured against a 267.9 GB/s STREAM read ceiling on the test machine, the
  plain kernel reached 40-58% of peak on these weights.
- Generated tokens are identical to the unpacked build.
- The packed parameter file is the same size as the plain one, and a packed build
  holds both: about 13.5 GB of weights in memory for this model instead of 6.8.

These numbers are machine-dependent. Note also that end-to-end decode tokens/s
is a poor measure here: on the test machine it varied by about 65% run to run
for the same binary, so the per-operator figures above were taken from
instrumented per-region timings averaged over a full generation.

## Qwen3 A100 Prefill packing declaration

The Qwen3 K3 spec uses `ime_prefill_packing` rules with `weight_shape: [K, N]`
and `packed_shape: [N/32, K/8, 4, 8, 8]`. The final two axes are N8 and K8.
Each rule selects a GEMM weight shape and declares its logical panel layout.
Only 32-column panels are supported by the current Prefill kernel. Invalid
dimensions, duplicate shapes, alternative panel widths, and simultaneous
`ime_prefill_shapes` and `ime_prefill_packing` declarations are rejected.

The generated Prefill configuration carries the selected shapes and panel
widths to `lower-linalg-to-ime` through `gemm-panel-width=32`. GEMM lowering
uses this width for the output-column loop and its K-by-32 scratch allocation;
the pass rejects other widths because the packing and GEMM microkernels
support 32 columns only. Existing `ime_prefill_shapes` specs continue to
select the same default 32-column kernel.

By default Prefill reads the plain weights and packs one 32-column B panel at
runtime, reusing that panel across its 8-row output tiles. Decode loads its
own weight layout when Decode packing is enabled.

### Offline FP16 Prefill packing

Set `"ime_prefill_offline_pack": true` in a K3 FP16 spec with
`prefill_rvv_vlen_bits` set to 1024 and rebuild the model. The option is off
by default and supports full Prefill only. Select weights with either
`ime_prefill_shapes` or `ime_prefill_packing`.

The importer packs a frozen FP16 weight only when it is the right operand
of a single selected `MatmulOp` with complete tiles (M and K divisible by
8, N divisible by 32). Shared weights and other operands keep their usual
layout. Import fails if no weights qualify.

For a packed weight, `B[k, n]` is stored at
`[n / 32, k / 8, n % 32, k % 8]` using integer division. The IR combines the
two N axes of the logical panel into one axis of length 32. A marked
`linalg.unpack` restores the logical matrix type for matmul. A100 lowering
checks the layout and replaces the unpack with a direct panel view that
includes the weight's offset. An incompatible marked unpack is an error.
Only the FP16 storage order changes. The A100 GEMM arithmetic is unchanged.

Prefill reads `arg0-f16.data`. Decode keeps its own `arg0-decode.data` when
Decode packing is enabled. Otherwise the exporter writes a second full
parameter file, `arg0-decode-plain.data`, for Decode. Both files use the same
parameter offsets. The weight reuse manifest records the Prefill layout
and the indices and shapes of packed parameters to distinguish layouts of
the same size.

### Optional K blocking for FP16 Prefill

In an FP16 model spec with `ime_prefill_shapes` or `ime_prefill_packing`,
set `"ime_prefill_k_block": 3072` to block the reduction. Optionally add
`"ime_prefill_double_buffer": true` to stage the next panel. The defaults
are zero and false. Double buffering requires a positive block depth.
The model build links the panel runtime automatically for either blocked
schedule, including when `BUDDY_SPACEMIT_TCM=0` selects heap storage.
Blocked reductions use eight-row tiles. The optional 16-row kernel still
applies to full-K projections in the same model.

For a static FP16 matmul on K3, the following pass options split the
reduction into blocks of 256 elements and stage the next B panel between
eight-row GEMMs. Link the generated code with
`runtime/spacemit/BuddySpacemitTcm.c` and use `-llvm-request-c-wrappers`
in the LLVM lowering pipeline.

```shell
buddy-opt input.mlir -lower-linalg-to-ime="target=k3 a100-fp16=true a100-gemm=true gemm-k-block=256 gemm-double-buffer=true"
```

The block depth must be a multiple of eight. Zero (the default) leaves
the existing full-K lowering in place. A block covering the whole K also
uses that lowering. To pack and consume one panel at a time, omit
`gemm-double-buffer`. Both schedules preserve the K order, start with
the incoming C values and convert the FP32 partial sums to FP16 only
after the final block.
Only complete 8x32 tiles of ordinary matmul use this schedule. The existing
row tail handles any remaining rows. Transposed B, batch matmul and
convolution keep their existing schedules.

Each worker needs 64 bytes per K row for a 32-column FP16 B panel.
Two slots need `64 * min(K, 2 * block)` bytes. For example, two 3072-row
panels fit in a 384 KiB half-region. With a block of 3328 and K = 6152,
the two panels need 512 bytes more than that limit. The runtime uses
ordinary memory for an oversized request, an occupied pair or an
unavailable TCM device. Set `BUDDY_SPACEMIT_TCM=0` to test that path.
Pin workers to their local core pairs for performance. A region used by
the persistent activation API and a region used for transient scratch
remain separate for the lifetime of the library.

With offline Prefill packing enabled, full-K GEMM reads the packed B panel
directly. When K blocking is requested and K exceeds the block size, the
lowering copies contiguous slices of the packed panel into the reserved
slots. It neither unpacks the weight nor repeats the online B transform.
This extra copy can cost more than direct reads. Measure both paths before
enabling blocking on a model.

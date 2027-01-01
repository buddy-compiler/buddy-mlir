# RUN: %PYTHON %s
# Licensed under the Apache License, Version 2.0. See LICENSE for details.

import os
import sys

sys.path.insert(
    0, os.path.join(os.environ["BUDDY_SRC_ROOT"], "tools", "buddy-codegen")
)
from compile_pipeline import build_stages  # noqa: E402
from gen_config import derive_fp16_optimizations  # noqa: E402


def flags(spec, kind="subgraph"):
    config = derive_fp16_optimizations(spec, "f16")
    stages = build_stages(kind, 8, "-march=riscv64", variant="f16", **config)
    return " ".join(
        arg
        for _, args in stages
        for arg in args
        if arg.startswith("-lower-linalg-to-ime=")
    )


base = {"prefill_rvv_vlen_bits": 1024, "ime_prefill_shapes": ["8960x1536"]}
packing = {
    "prefill_rvv_vlen_bits": 1024,
    "ime_prefill_packing": [
        {"weight_shape": [8960, 1536], "packed_shape": [48, 1120, 4, 8, 8]}
    ],
}
for spec in (base, packing, dict(base, ime_prefill_offline_pack=True)):
    default = flags(spec)
    assert "gemm-panel-width=32" in default
    assert "gemm-k-block" not in default and "gemm-double-buffer" not in default
    assert flags(dict(spec, ime_prefill_k_block=0)) == default
    blocked = dict(spec, ime_prefill_k_block=3072)
    assert flags(blocked) == default + " gemm-k-block=3072"
    staged = dict(blocked, ime_prefill_double_buffer=True)
    assert flags(staged) == flags(blocked) + " gemm-double-buffer=true"
    paired = flags(dict(staged, ime_prefill_tile_m=16))
    assert (
        "a100-gemm-tile-m=16 gemm-k-block=3072 gemm-double-buffer=true"
        in paired
    )
    assert not flags(staged, "subgraph_decode")

for invalid in (
    dict(base, ime_prefill_k_block=True),
    dict(base, ime_prefill_k_block=-8),
    dict(base, ime_prefill_k_block=15),
    {"ime_prefill_k_block": 8},
    dict(base, ime_prefill_double_buffer=True),
    dict(base, ime_prefill_double_buffer=1),
):
    try:
        derive_fp16_optimizations(invalid, "f16")
    except ValueError as exc:
        assert "ime_prefill_" in str(exc)
    else:
        raise AssertionError(invalid)

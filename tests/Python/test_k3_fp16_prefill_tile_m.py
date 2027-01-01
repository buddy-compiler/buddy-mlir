# RUN: %PYTHON %s

import os
import sys

sys.path.insert(
    0, os.path.join(os.environ["BUDDY_SRC_ROOT"], "tools", "buddy-codegen")
)
import compile_pipeline  # noqa: E402
import gen_config  # noqa: E402

LLC_ATTRS = (
    "-mtriple=riscv64 -mattr=+m,+d,+v,+zvl1024b "
    "-riscv-v-vector-bits-min=1024 -riscv-v-vector-bits-max=1024"
)


def _base_spec(**extra):
    spec = {
        "ime_prefill_shapes": ["16x32"],
        "prefill_rvv_vlen_bits": 1024,
    }
    spec.update(extra)
    return spec


# Default tile_m=8 keeps config and pass pipeline unchanged.
default_opt = gen_config.derive_fp16_optimizations(_base_spec(), "f16")
assert "ime_tile_m" not in default_opt["prefill"]
stages_default = compile_pipeline.build_stages(
    "subgraph",
    num_threads=8,
    llc_attrs=LLC_ATTRS,
    variant="f16",
    prefill=default_opt["prefill"],
)
ime_args_default = [
    arg
    for _, args in stages_default
    for arg in args
    if arg.startswith("-lower-linalg-to-ime=")
]
assert len(ime_args_default) == 1
assert "a100-gemm-tile-m=16" not in ime_args_default[0]

# tile_m=16 propagates through gen_config and compile_pipeline.
paired_opt = gen_config.derive_fp16_optimizations(
    _base_spec(ime_prefill_tile_m=16), "f16"
)
assert paired_opt["prefill"]["ime_tile_m"] == 16
stages_paired = compile_pipeline.build_stages(
    "subgraph",
    num_threads=8,
    llc_attrs=LLC_ATTRS,
    variant="f16",
    prefill=paired_opt["prefill"],
)
ime_args_paired = [
    arg
    for _, args in stages_paired
    for arg in args
    if arg.startswith("-lower-linalg-to-ime=")
]
assert len(ime_args_paired) == 1
assert "a100-gemm-tile-m=16" in ime_args_paired[0]

# Also works with ime_prefill_packing.
packed_opt = gen_config.derive_fp16_optimizations(
    {
        "ime_prefill_packing": [
            {"weight_shape": [16, 32], "packed_shape": [1, 2, 4, 8, 8]}
        ],
        "prefill_rvv_vlen_bits": 1024,
        "ime_prefill_tile_m": 16,
    },
    "f16",
)
assert packed_opt["prefill"]["ime_tile_m"] == 16

# Reject invalid tile_m values or missing prefill shapes.
for bad_spec, variant in [
    (_base_spec(ime_prefill_tile_m=12), "f16"),
    (_base_spec(ime_prefill_tile_m=True), "f16"),
    ({"ime_prefill_tile_m": 16, "prefill_rvv_vlen_bits": 1024}, "f16"),
    (_base_spec(ime_prefill_tile_m=16), "f32"),
]:
    try:
        gen_config.derive_fp16_optimizations(bad_spec, variant)
    except ValueError:
        pass
    else:
        raise AssertionError(f"Expected ValueError for {bad_spec}, {variant}")

# Reject invalid ime_tile_m directly in compile_pipeline.
try:
    compile_pipeline.build_stages(
        "subgraph",
        num_threads=8,
        llc_attrs=LLC_ATTRS,
        variant="f16",
        prefill={**default_opt["prefill"], "ime_tile_m": 12},
    )
except ValueError:
    pass
else:
    raise AssertionError("Expected ValueError for invalid ime_tile_m")

# RUN: %PYTHON %s
# Opt-in affine exp/erf applies to the FP16 prefill compute graph only.

import os
import sys

sys.path.insert(
    0, os.path.join(os.environ["BUDDY_SRC_ROOT"], "tools", "buddy-codegen")
)
from compile_pipeline import build_stages  # noqa: E402
from gen_config import derive_fp16_optimizations  # noqa: E402

spec = {"prefill_rvv_vlen_bits": 1024, "prefill_vectorize_exp_erf": True}
option = "-approximate-vector-exp=erf=true vector-width=32"


def pipeline(kind, config):
    opts = derive_fp16_optimizations(config, "f16")
    stages = build_stages(
        kind, 8, "-march=riscv64 -mattr=+v,+zvl1024b", variant="f16", **opts
    )
    return [arg for _, args in stages for arg in args]


args = pipeline("subgraph", spec)
assert (
    args.index("-convert-elementwise-to-linalg")
    < args.index("-fuse-prefill-elementwise")
    < args.index("-affine-parallelize=max-nested=1")
    < args.index(option)
    < args.index("-convert-vector-to-scf")
)
for kind in ("standard", "subgraph_decode"):
    assert option not in pipeline(kind, spec)
assert pipeline(
    "subgraph", dict(spec, prefill_vectorize_exp_erf=False)
) == pipeline("subgraph", {"prefill_rvv_vlen_bits": 1024})
for variant, invalid in (
    ("f32", spec),
    ("f16", dict(spec, prefill_rvv_vlen_bits=0)),
    ("f16", dict(spec, prefill_vectorize_exp_erf=1)),
    ("f16", dict(spec, prefill_optimize_silu=True)),
):
    try:
        derive_fp16_optimizations(invalid, variant)
    except ValueError:
        continue
    raise AssertionError(invalid)

sync = dict(spec, prefill_elide_omp_barrier=True)
barrier = "-elide-omp-workshare-barrier"
assert barrier not in args
sync_args = pipeline("subgraph", sync)
assert (
    sync_args.index("-convert-scf-to-openmp=num-threads=8")
    < sync_args.index(barrier)
    < sync_args.index("-convert-openmp-to-llvm")
)
for kind in ("standard", "subgraph_decode"):
    assert barrier not in pipeline(kind, sync)

balanced = dict(
    spec, prefill_balance_parallel_loops=True, prefill_max_serial_trip_count=256
)
balance_pass = "-balance-parallel-loops=num-threads=8 max-serial-trip-count=256"
stages = pipeline("subgraph", balanced)
assert (
    stages.index("-affine-parallelize=max-nested=1")
    < stages.index(balance_pass)
    < stages.index(option)
    < stages.index("-lower-affine")
)
assert not any("balance-parallel-loops" in arg for arg in sync_args)
assert balance_pass in pipeline(
    "subgraph", dict(balanced, prefill_vectorize_exp_erf=False)
)
for kind in ("standard", "subgraph_decode"):
    assert balance_pass not in pipeline(kind, balanced)
for invalid in (
    dict(balanced, prefill_balance_parallel_loops=1),
    dict(balanced, prefill_balance_parallel_loops=False),
    dict(balanced, prefill_max_serial_trip_count=True),
    dict(balanced, prefill_max_serial_trip_count=-1),
):
    try:
        derive_fp16_optimizations(invalid, "f16")
    except ValueError:
        continue
    raise AssertionError(invalid)

div_rsqrt = dict(spec, prefill_vectorize_div_rsqrt=True)
div_pass = option + " vectorize-div-rsqrt=true"
assert div_pass in pipeline("subgraph", div_rsqrt)
assert div_pass not in args
for kind in ("standard", "subgraph_decode"):
    assert div_pass not in pipeline(kind, div_rsqrt)
for invalid in (
    dict(spec, prefill_vectorize_div_rsqrt=1),
    dict(div_rsqrt, prefill_vectorize_exp_erf=False),
):
    try:
        derive_fp16_optimizations(invalid, "f16")
    except ValueError:
        continue
    raise AssertionError(invalid)

# A zero init hint enables pattern matching. The pass must still prove the
# initial contents of each output before skipping its read.
gemm = {"prefill_rvv_vlen_bits": 1024, "ime_prefill_shapes": ["16x32"]}
fold = dict(gemm, ime_prefill_fold_zero_init=True)
flag = "fold-gemm-zero-init=true"
assert any(flag in arg for arg in pipeline("subgraph", fold))
assert not any(flag in arg for arg in pipeline("subgraph", gemm))
assert not any(flag in arg for arg in pipeline("subgraph_decode", fold))
for invalid in (
    dict(gemm, ime_prefill_fold_zero_init=1),
    {"ime_prefill_fold_zero_init": True},
):
    try:
        derive_fp16_optimizations(invalid, "f16")
    except ValueError:
        continue
    raise AssertionError(invalid)

paired = dict(fold, ime_prefill_pair_rows=True)
pair_flag = "pair-gemm-rows=true"
assert any(pair_flag in arg for arg in pipeline("subgraph", paired))
assert not any(pair_flag in arg for arg in pipeline("subgraph", fold))
assert any(pair_flag in arg for arg in pipeline("standard", paired))
assert not any(pair_flag in arg for arg in pipeline("subgraph_decode", paired))
for invalid in (
    dict(gemm, ime_prefill_pair_rows=True),
    dict(fold, ime_prefill_pair_rows=1),
):
    try:
        derive_fp16_optimizations(invalid, "f16")
    except ValueError:
        continue
    raise AssertionError(invalid)

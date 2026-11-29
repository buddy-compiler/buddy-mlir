# RUN: %PYTHON %s

import os
import sys

sys.path.insert(
    0, os.path.join(os.environ["BUDDY_SRC_ROOT"], "tools", "buddy-codegen")
)

from compile_pipeline import build_stages  # noqa: E402
from gen_config import derive_fp16_optimizations  # noqa: E402

OPTION = "ime_prefill_preserve_subnormals"
PASS_FLAG = "a100-gemm-preserve-subnormals=true"
spec = {"ime_prefill_shapes": ["16x64"], "prefill_rvv_vlen_bits": 1024}


def args(phase, spec):
    config = derive_fp16_optimizations(spec, "f16")
    stages = build_stages(phase, 8, "-mtriple=riscv64", variant="f16", **config)
    return [arg for _, opts in stages for arg in opts]


assert not any(PASS_FLAG in arg for arg in args("subgraph", spec))
enabled = {**spec, OPTION: True}
assert any(PASS_FLAG in arg for arg in args("subgraph", enabled))
assert not any(PASS_FLAG in arg for arg in args("subgraph_decode", enabled))

for invalid in ({OPTION: True}, {**spec, OPTION: "true"}):
    try:
        derive_fp16_optimizations(invalid, "f16")
    except ValueError as error:
        assert OPTION in str(error)
    else:
        raise AssertionError(f"expected a rejected spec: {invalid}")

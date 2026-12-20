# RUN: %PYTHON %s
"""One weight buffer can have different numbers of packed consumers."""

import os
import sys

sys.path.insert(
    0, os.path.join(os.environ["BUDDY_SRC_ROOT"], "tools", "buddy-codegen")
)
from gen_config import derive_encoder_config  # noqa: E402

plain = {"variant": "f32", "num_threads": 4, "ime": False}
assert derive_encoder_config(plain, {}) == {
    "variant": "f32",
    "compilation": {"num_threads": 4, "prefill": {}},
}

packed = dict(
    plain,
    variant="f16",
    ime=True,
    ime_prefill_shapes=["16x32"],
    prefill_rvv_vlen_bits=1024,
    prepack_ime_weights=True,
)
layout = {"ime_n32k8": [2, 5], "prepacked_gemm_count": 6}
config = derive_encoder_config(packed, layout)
assert config["compilation"]["prefill"]["prepacked_gemm_count"] == 6

for spec, metadata in (
    (plain, layout),
    (packed, {}),
    (packed, {"ime_n32k8": [2, 5]}),
    (packed, dict(layout, prepacked_gemm_count=1)),
    (dict(packed, ime=False), layout),
    (dict(plain, num_threads=True), {}),
):
    try:
        derive_encoder_config(spec, metadata)
    except ValueError:
        continue
    raise AssertionError((spec, metadata))

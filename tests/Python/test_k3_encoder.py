# RUN: %PYTHON %s

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from buddy.compiler.graph.operation import AddMMOp, PlaceholderOp
from buddy.compiler.graph.transform import pack_prefill_matmul_weights
from buddy.compiler.graph.type import TensorDType

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "tools/buddy-codegen")
)
from gen_config import derive_encoder_optimizations  # noqa: E402


def rejects(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Expected a rejected layout")


# Reuse the declared prefill panel order without changing the input ABI
# for graphs which have not explicitly opted into offline packing.
spec = {
    "variant": "f16",
    "batch_size": 1,
    "num_hidden_layers": 2,
    "max_seq_len": 64,
    "ime": True,
    "prefill_rvv_vlen_bits": 1024,
    "prefill_rvv_vector_size": 64,
    "pretranspose_weights": True,
    "ime_prefill_packing": [
        {"weight_shape": [16, 32], "packed_shape": [1, 2, 4, 8, 8]}
    ],
    "prepack_ime_weights": True,
    "flash_attention": True,
}
prefill = derive_encoder_optimizations(spec)
assert prefill["ime_widths"] == {"16x32": 32}
rejects(
    lambda: derive_encoder_optimizations(
        dict(spec, ime_paired_gemm_shape="32x16")
    )
)
rejects(lambda: derive_encoder_optimizations(dict(spec, max_seq_len=63)))
rejects(
    lambda: derive_encoder_optimizations(dict(spec, pretranspose_weights=False))
)


def projection(name, rows):
    op = AddMMOp()
    op.name = name
    op.tensor_meta = {"shape": (rows, 32), "dtype": TensorDType.Float16}
    weight = PlaceholderOp()
    weight.name = name + "_w"
    weight.tensor_meta = {"shape": (16, 32), "dtype": TensorDType.Float16}
    for arg in ("bias", "x", weight.name):
        op.add_argument(arg)
    weight.add_children(name)
    return op, weight


mm, w = projection("encoder", 64)
pool, wp = projection("pool", 1)
tensor = torch.arange(512, dtype=torch.float16).reshape(16, 32)
graph = SimpleNamespace(
    body=[mm, pool],
    params=[w, wp],
    node_table={w.name: w, wp.name: wp},
    _params_ref=[tensor, tensor],
)
w.add_children("other")
rejects(lambda: pack_prefill_matmul_weights(graph, prefill["ime_widths"]))
assert graph._params_ref[0] is tensor
w._children.pop()
assert pack_prefill_matmul_weights(graph, prefill["ime_widths"]) == [0]
packed = graph._params_ref[0].reshape(1, 2, 4, 8, 8)
assert torch.equal(packed[0, 1, 2], tensor[8:, 16:24].T)
assert graph._params_ref[1] is tensor
assert prefill["prepacked_gemm_count"] == 12

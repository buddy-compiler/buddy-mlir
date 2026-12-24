# RUN: %PYTHON %s
# Check panel order independently of the reshape/permute implementation.
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

import torch
from buddy.compiler.graph import Graph, MatmulOp, NodeType, PlaceholderOp
from buddy.compiler.graph.transform import (
    mark_packed_ime_arguments,
    pack_prefill_matmul_weights,
)
from buddy.compiler.graph.type import TensorDType
from buddy_mlir import ir

root = Path(os.environ["BUDDY_SRC_ROOT"])
sys.path.insert(0, str(root / "tools/buddy-codegen"))
from compile_pipeline import build_stages  # noqa: E402
from gen_config import derive_encoder_config  # noqa: E402


def make_graph(param, rows=8):
    graph = Graph({}, "test")
    graph._params_ref = [param]
    weight = PlaceholderOp()
    weight.name = "w"
    weight.tensor_meta = {"shape": param.shape, "dtype": TensorDType.Float16}
    graph.add_node(weight, NodeType.FakeNode)
    op = MatmulOp()
    op.name = "mm"
    weight.add_children(op.name)
    op.add_argument("x")
    op.add_argument(weight.name)
    op.tensor_meta = {"shape": (rows, 64), "dtype": TensorDType.Float16}
    graph.add_node(op, NodeType.OtherNode)
    return graph


check = TestCase()
original = torch.arange(16 * 64, dtype=torch.float16).reshape(16, 64)
widths = {"16x64": 32}
query = make_graph(original)
for other in (make_graph(original.clone()), make_graph(original, rows=1)):
    with check.assertRaises(ValueError):
        pack_prefill_matmul_weights(query, widths, shared_graphs=(other,))
    assert query._params_ref[0] is original

document = make_graph(original, rows=16)
assert pack_prefill_matmul_weights(
    query, widths, shared_graphs=(document,)
) == [0]
assert query._params_ref[0] is document._params_ref[0]
packed = query._params_ref[0].view(2, 2, 32, 8)
for k in range(16):
    for n in range(64):
        assert packed[n // 32, k // 8, n % 32, k % 8] == k * 64 + n

# Lowered arguments can be reordered relative to the shared parameter blob.
with ir.Context():
    module = ir.Module.parse(
        "func.func @test(%a: tensor<16x64xf16> {buddy.keep}, "
        "%b: tensor<16x64xf16>) { return }"
    )
    subgraph = SimpleNamespace(
        _imported_module=module,
        inputs=[SimpleNamespace(name="x"), query.params[0]],
    )
    mark_packed_ime_arguments(subgraph, {"w"})
    attrs = module.body.operations[0].attributes["arg_attrs"]
    assert "buddy.keep" in attrs[0] and "buddy.ime_n32k8" not in attrs[0]
    assert "buddy.ime_n32k8" in attrs[1]

    with check.assertRaises(ValueError):
        mark_packed_ime_arguments(subgraph, {"missing"})

# One panel shared by two encoders must account for both lowered GEMMs.
spec = json.loads((root / "models/colbertv2/specs/f16_k3_ime.json").read_text())
layout = {"ime_n32k8": [0], "prepacked_gemm_count": 2}
opts = derive_encoder_config(spec, layout)["compilation"]
for bad, metadata in (
    (spec, {}),
    (dict(spec, ime_prefill_fold_zero_init=False), layout),
    (dict(spec, prefill_vectorize_exp_erf=False), layout),
):
    with check.assertRaises(ValueError):
        derive_encoder_config(bad, metadata)


def pipeline(kind):
    stages = build_stages(
        kind,
        spec["num_threads"],
        "-march=riscv64 -mattr=+v,+zvl1024b",
        variant="f16",
        prefill=opts["prefill"],
    )
    return " ".join(arg for _, args in stages for arg in args)


args = pipeline("subgraph")
decode = pipeline("subgraph_decode")
for flag in (
    "prepacked-gemm-count=2",
    "pair-gemm-rows=true",
    "-balance-parallel-loops",
    "vectorize-div-rsqrt=true",
    "-elide-omp-workshare-barrier",
):
    assert flag in args and flag not in decode, flag

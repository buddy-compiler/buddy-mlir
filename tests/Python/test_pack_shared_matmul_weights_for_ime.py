# RUN: %PYTHON %s
# Check panel order independently of the reshape/permute implementation.
from unittest import TestCase

import torch
from buddy.compiler.graph import Graph, MatmulOp, NodeType, PlaceholderOp
from buddy.compiler.graph.transform import pack_prefill_matmul_weights
from buddy.compiler.graph.type import TensorDType


def make_matmul_graph(param, rows=8):
    graph = Graph({}, "test")
    graph._params_ref = [param]
    weight = PlaceholderOp()
    weight.name = "weight"
    weight.tensor_meta = {"shape": param.shape, "dtype": TensorDType.Float16}
    graph.add_node(weight, NodeType.FakeNode)
    op = MatmulOp()
    op.name = "matmul"
    weight.add_children(op.name)
    op.add_argument("input")
    op.add_argument(weight.name)
    op.tensor_meta = {"shape": (rows, 64), "dtype": TensorDType.Float16}
    graph.add_node(op, NodeType.OtherNode)
    return graph


check = TestCase()
original = torch.arange(16 * 64, dtype=torch.float16).reshape(16, 64)
widths = {"16x64": 32}
query = make_matmul_graph(original)
for incompatible in (
    make_matmul_graph(original.clone()),
    make_matmul_graph(original, rows=1),
):
    with check.assertRaises(ValueError):
        pack_prefill_matmul_weights(
            query, widths, shared_graphs=(incompatible,)
        )
    assert query._params_ref[0] is original

document = make_matmul_graph(original, rows=16)
assert pack_prefill_matmul_weights(
    query, widths, shared_graphs=(document,)
) == [0]
assert query._params_ref[0] is document._params_ref[0]
packed = query._params_ref[0].view(2, 2, 32, 8)
for k in range(16):
    for n in range(64):
        assert packed[n // 32, k // 8, n % 32, k % 8] == k * 64 + n

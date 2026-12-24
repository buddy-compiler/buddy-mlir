# RUN: %PYTHON %s
# Check panel order independently of the reshape/permute implementation.
from types import SimpleNamespace

import torch
from buddy.compiler.graph import Graph, MatmulOp, NodeType, PlaceholderOp
from buddy.compiler.graph.transform import (
    mark_packed_ime_arguments,
    pack_prefill_matmul_weights,
)
from buddy.compiler.graph.type import TensorDType
from buddy_mlir import ir


def make_graph(params, rows=8):
    graph = Graph({}, "test")
    graph._params_ref = list(params)
    for i in range(len(params)):
        weight = PlaceholderOp()
        weight.name = f"w{i}"
        weight.tensor_meta = {"shape": (16, 64), "dtype": TensorDType.Float16}
        graph.add_node(weight, NodeType.FakeNode)
        op = MatmulOp()
        op.name = f"m{i}"
        weight.add_children(op.name)
        op.add_argument("x")
        op.add_argument(weight.name)
        op.tensor_meta = {"shape": (rows, 64), "dtype": TensorDType.Float16}
        graph.add_node(op, NodeType.OtherNode)

    return graph


original = torch.arange(16 * 64, dtype=torch.float16).reshape(16, 64)
graph = make_graph([original, original.clone()])
weight = graph.node_table["w1"]
op = graph.node_table["m1"]
weight.add_children("another_consumer")
try:
    pack_prefill_matmul_weights(graph, {"16x64": 32})
except ValueError as e:
    assert "shared" in str(e)
else:
    raise AssertionError("shared weight was packed")
assert graph._params_ref[0] is original

# A single-row projection of the same shape must retain the original layout.
op.tensor_meta = {"shape": (1, 64)}
assert pack_prefill_matmul_weights(graph, {"16x64": 32}) == [0]
assert torch.equal(graph._params_ref[1], original)
packed = graph._params_ref[0].view(2, 2, 32, 8)
for k in range(16):
    for n in range(64):
        assert packed[n // 32, k // 8, n % 32, k % 8] == k * 64 + n

# Equal shapes and equal values do not establish shared parameter identity.
query = make_graph([original])
for other, reason in (
    (make_graph([original.clone()]), "shared"),
    (make_graph([original], rows=1), "layouts"),
):
    before = other._params_ref[0]
    try:
        pack_prefill_matmul_weights(
            query, {"16x64": 32}, shared_graphs=(other,)
        )
    except ValueError as e:
        assert reason in str(e)
    else:
        raise AssertionError("incompatible graphs shared packed weights")
    assert query._params_ref[0] is original
    assert other._params_ref[0] is before

document = make_graph([original], rows=16)
assert pack_prefill_matmul_weights(
    query, {"16x64": 32}, shared_graphs=(document,)
) == [0]
assert query._params_ref[0] is document._params_ref[0]
assert torch.equal(query._params_ref[0], graph._params_ref[0])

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
    mark_packed_ime_arguments(subgraph, {"w0"})
    attrs = module.body.operations[0].attributes["arg_attrs"]
    assert "buddy.keep" in attrs[0] and "buddy.ime_n32k8" not in attrs[0]
    assert "buddy.ime_n32k8" in attrs[1]
    try:
        mark_packed_ime_arguments(subgraph, {"missing"})
    except ValueError as e:
        assert "missing" in str(e)
    else:
        raise AssertionError("missing packed argument was ignored")

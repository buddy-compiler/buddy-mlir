# RUN: %PYTHON %s
# Check panel order independently of the reshape/permute implementation.
import torch
from buddy.compiler.graph import Graph, MatmulOp, NodeType, PlaceholderOp
from buddy.compiler.graph.transform import pack_prefill_matmul_weights
from buddy.compiler.graph.type import TensorDType

graph = Graph({}, "test")
original = torch.arange(16 * 64, dtype=torch.float16).reshape(16, 64)
graph._params_ref = [original, original.clone()]
for i in range(2):
    weight = PlaceholderOp()
    weight.name = f"w{i}"
    weight.tensor_meta = {"shape": (16, 64), "dtype": TensorDType.Float16}
    graph.add_node(weight, NodeType.FakeNode)
    op = MatmulOp()
    op.name = f"m{i}"
    weight.add_children(op.name)
    op.add_argument("x")
    op.add_argument(weight.name)
    op.tensor_meta = {"shape": (8, 64), "dtype": TensorDType.Float16}
    graph.add_node(op, NodeType.OtherNode)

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

# REQUIRES: aten-_philox_uniform_.default
# RUN: %PYTHON %s
"""Check keyed uniform generation and the in-place ATen contract."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def call(dst, key):
    return torch.ops.aten._philox_uniform_.default(dst, key, -1.25, 2.5)


for dtype in (torch.float32, torch.float64):
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    native = torch.compile(
        call,
        backend=TorchCompileBackend(compiler),
        fullgraph=True,
        dynamic=False,
    )
    for seed in (17, (1 << 64) - 1):
        key = torch.tensor([seed, 31], dtype=torch.uint64)
        dst = torch.zeros((3, 5), dtype=dtype)
        expected = call(dst.clone(), key)
        actual = native(dst, key)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(dst, expected, rtol=0, atol=0)
        assert torch._C._is_alias_of(actual, dst)
    assert any(
        type(node).__name__ == "PhiloxUniformOp"
        for graph in compiler.imported_graphs
        for node in graph.body
    )
    torch._dynamo.reset()
print("PASS_uniform")

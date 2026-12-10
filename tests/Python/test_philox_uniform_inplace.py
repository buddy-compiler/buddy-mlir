# REQUIRES: aten-_philox_uniform_.default
# RUN: %PYTHON %s
"""Check keyed uniform generation and the in-place ATen contract."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions

for dtype in (torch.float32, torch.float64):
    for low, high, atol in (
        (0.0, 1.0, 0.0),
        (-1.25, 2.5, 2 * torch.finfo(dtype).eps),
    ):

        def call(dst, key, low=low, high=high):
            return torch.ops.aten._philox_uniform_.default(dst, key, low, high)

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
            # Baseline x86-64 wheels compile uniform_real without FMA, whereas
            # FMA-enabled builds contract unit * (high - low) + low.
            torch.testing.assert_close(actual, expected, rtol=0, atol=atol)
            assert torch.equal(actual, dst)
            assert torch._C._is_alias_of(actual, dst)
        assert any(
            type(node).__name__ == "PhiloxUniformOp"
            for graph in compiler.imported_graphs
            for node in graph.body
        )
        torch._dynamo.reset()
print("PASS_uniform")

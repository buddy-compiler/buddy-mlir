# REQUIRES: aten-_philox_uniform_.Tensor
# RUN: %PYTHON %s
"""Check keyed uniform generation and the in-place ATen contract."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def call(dst, key, low, high):
    return torch.ops.aten._philox_uniform_.Tensor(dst, key, low, high)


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
        for low, high, atol in (
            (
                torch.zeros(5, dtype=dtype),
                torch.ones((3, 1), dtype=dtype),
                0.0,
            ),
            (
                torch.linspace(-3, -1, 5, dtype=dtype),
                torch.linspace(1, 3, 3, dtype=dtype).unsqueeze(1),
                4 * torch.finfo(dtype).eps,
            ),
        ):
            dst = torch.zeros((3, 5), dtype=dtype)
            expected = call(dst.clone(), key, low, high)
            actual = native(dst, key, low, high)
            # Baseline x86-64 wheels rescale without FMA, whereas FMA-enabled
            # builds contract unit * (high - low) + low.
            torch.testing.assert_close(actual, expected, rtol=0, atol=atol)
            assert torch.equal(actual, dst)
            assert torch._C._is_alias_of(actual, dst)
    assert any(
        type(node).__name__ == "PhiloxUniformOp"
        for graph in compiler.imported_graphs
        for node in graph.body
    )
    torch._dynamo.reset()
print("PASS_uniform_tensor")

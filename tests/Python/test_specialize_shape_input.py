# RUN: %PYTHON %s
"""Recompile a native graph when a backed symbolic dimension changes."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def call(x):
    return x + x.size(0)


compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
native = torch.compile(
    call, backend=TorchCompileBackend(compiler), fullgraph=True
)
for size in (2, 5, 7, 2):
    x = torch.randn(size, 4)
    torch.testing.assert_close(native(x), call(x))


def mixed_outputs(x):
    return None, x + x.size(0), x.size(0), 3 * x.size(0), None


native = torch.compile(
    mixed_outputs,
    backend=TorchCompileBackend(compiler),
    fullgraph=True,
    dynamic=True,
)
for size in (2, 5, 2):
    x = torch.randn(size, 4)
    torch.testing.assert_close(native(x), mixed_outputs(x))


def scalar_only(x):
    return x.size(0) * 3, x.size(1)


native = torch.compile(
    scalar_only,
    backend=TorchCompileBackend(compiler),
    fullgraph=True,
    dynamic=True,
)
for size in (2, 5, 2):
    x = torch.randn(size, 4)
    assert native(x) == scalar_only(x)


def add_item(x, scalar):
    return x + scalar.item()


with torch._dynamo.config.patch(capture_scalar_outputs=True):
    native = torch.compile(
        add_item,
        backend=TorchCompileBackend(compiler),
        fullgraph=True,
        dynamic=False,
    )
    x = torch.arange(3)
    for scalar in (torch.tensor(2), torch.tensor(6)):
        torch.testing.assert_close(native(x, scalar), add_item(x, scalar))

print("SHAPE_GUARD_PASS")

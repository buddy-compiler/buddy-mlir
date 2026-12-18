# REQUIRES: aten-_foreach_mm.default
# RUN: %PYTHON %s

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def call(a, b, c, d):
    return torch.ops.aten._foreach_mm.default([a, c], [b, d])


compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
compiled = torch.compile(
    call, backend=TorchCompileBackend(compiler), fullgraph=True
)
for delta in (0, 1):
    args = [
        torch.arange(m * n, dtype=torch.float32).reshape(m, n) + delta
        for m, n in [(2, 3), (3, 4), (3, 2), (2, 1)]
    ]
    torch.testing.assert_close(compiled(*args), call(*args), rtol=0, atol=0)
assert compiler.imported_graphs

# Caller-provided decompositions take precedence and the caller's table is
# reusable by a second compiler.
op = torch.ops.aten._foreach_mm.default


def custom_mm(left, right):
    return [a @ b for a, b in zip(left, right, strict=True)]


table = {op: custom_mm}
custom = DynamoCompiler(aot_autograd_decomposition=table)
assert table == {op: custom_mm}
assert custom._aot_autograd_decomposition[op] is custom_mm

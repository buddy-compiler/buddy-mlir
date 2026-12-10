# RUN: %PYTHON %s
"""Check is_contiguous_memory_format in a full graph across tensor layouts."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def call(x, y):
    return y + x.is_contiguous(memory_format=torch.channels_last)


compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
native = torch.compile(
    call, backend=TorchCompileBackend(compiler), fullgraph=True
)
base = torch.ones(3, 3, 4, 5)
for x in (
    base,
    base[1:].transpose(1, 2),
    base.contiguous(memory_format=torch.channels_last),
):
    y = torch.tensor([3, 6])
    torch.testing.assert_close(native(x, y), call(x, y))
assert compiler.imported_graphs
print("METHOD_PASS")

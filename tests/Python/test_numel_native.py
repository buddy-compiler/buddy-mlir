# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def call(x, y):
    return y + x.numel()


compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
native = torch.compile(
    call, backend=TorchCompileBackend(compiler), fullgraph=True
)
for shape in ((2, 3, 4, 5), (2, 4, 3, 5), (4, 7, 1, 2)):
    x = torch.empty(shape)
    y = torch.tensor([3, 6])
    torch.testing.assert_close(native(x, y), call(x, y))
assert compiler.imported_graphs
print("NUMEL_PASS")

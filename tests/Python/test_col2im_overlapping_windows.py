# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def fold(x):
    return torch.ops.aten.col2im.default(
        x, [3, 3], [2, 2], [1, 1], [0, 0], [1, 1]
    )


compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
native = torch.compile(
    fold, backend=TorchCompileBackend(compiler), fullgraph=True, dynamic=False
)
x = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)
torch.testing.assert_close(native(x), fold(x))
assert compiler.imported_graphs

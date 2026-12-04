# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def backward(grad, indices):
    return torch.ops.aten.embedding_dense_backward.default(
        grad, indices, 4, 0, False
    )


grad = torch.arange(12, dtype=torch.float32).reshape(4, 3)
indices = torch.tensor([0, 2, 2, 1])
compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
native = torch.compile(
    backward,
    backend=TorchCompileBackend(compiler),
    fullgraph=True,
    dynamic=False,
)
torch.testing.assert_close(native(grad, indices), backward(grad, indices))
assert compiler.imported_graphs

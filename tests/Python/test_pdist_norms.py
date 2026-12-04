# RUN: %PYTHON %s
import torch
from torch._inductor.decomposition import decompositions
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend

x = torch.tensor([[1., 2.], [1., 2.], [4., -2.]])
op = torch.ops.aten._pdist_forward.default
for p in (0., 1., 2., 3., float("inf")):
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    native = torch.compile(op, backend=TorchCompileBackend(compiler), fullgraph=True, dynamic=False)
    torch.testing.assert_close(native(x, p), op(x, p))
    assert compiler.imported_graphs

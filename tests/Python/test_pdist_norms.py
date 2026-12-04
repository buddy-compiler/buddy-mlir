# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions

x = torch.tensor([[1.0, 2.0], [1.0, 2.0], [4.0, -2.0]])
op = torch.ops.aten._pdist_forward.default
for p in (0.0, 1.0, 2.0, 3.0, float("inf")):
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    native = torch.compile(
        op, backend=TorchCompileBackend(compiler), fullgraph=True, dynamic=False
    )
    torch.testing.assert_close(native(x, p), op(x, p))
    assert compiler.imported_graphs

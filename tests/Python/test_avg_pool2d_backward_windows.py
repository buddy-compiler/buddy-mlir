# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions

source = torch.zeros(1, 1, 4, 5)
for include_pad, divisor in [(True, None), (False, None), (False, 7)]:
    grad = torch.arange(9, dtype=torch.float32).reshape(1, 1, 3, 3)
    args = (grad, source, [3, 3], [2, 2], [1, 1], True, include_pad, divisor)
    op = torch.ops.aten.avg_pool2d_backward.default
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    native = torch.compile(
        op, backend=TorchCompileBackend(compiler), fullgraph=True, dynamic=False
    )
    torch.testing.assert_close(native(*args), op(*args))
    assert compiler.imported_graphs

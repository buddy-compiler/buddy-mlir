# RUN: %PYTHON %s
import torch
from torch._inductor.decomposition import decompositions
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend


op = torch.ops.aten._adaptive_avg_pool2d_backward.default
compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
native = torch.compile(
    op, backend=TorchCompileBackend(compiler), fullgraph=True, dynamic=False
)
grad = torch.arange(6, dtype=torch.float32).reshape(1, 1, 2, 3)
source = torch.zeros(1, 1, 3, 5)
torch.testing.assert_close(native(grad, source), op(grad, source))
assert compiler.imported_graphs

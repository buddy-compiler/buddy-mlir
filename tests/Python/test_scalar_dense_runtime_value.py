# RUN: %PYTHON %s
import torch
from torch._inductor.decomposition import decompositions
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend

op = torch.ops.aten._local_scalar_dense.default
compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
native = torch.compile(op, backend=TorchCompileBackend(compiler), fullgraph=True, dynamic=False)
for value in (1.25, -2.5):
    x = torch.tensor(value)
    assert native(x) == op(x)
assert compiler.imported_graphs

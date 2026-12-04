# REQUIRES: aten-_foreach_powsum.Scalar
# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def call(x):
    return torch.ops.aten._foreach_powsum.Scalar([x, x - 1], 3)


compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
native = torch.compile(
    call, backend=TorchCompileBackend(compiler), fullgraph=True
)
for x in (torch.randn(2, 3), torch.randn(5, 4).T, torch.randn(3, 4)):
    torch.testing.assert_close(native(x), call(x))
assert compiler.imported_graphs
print("REDUCTION_PASS")

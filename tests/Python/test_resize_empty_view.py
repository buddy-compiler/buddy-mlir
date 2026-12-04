# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions

op = torch.ops.aten.resize_.default
compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
native = torch.compile(
    op, backend=TorchCompileBackend(compiler), fullgraph=True, dynamic=False
)
source = torch.ones(1)
expected = source.clone()
ref = op(expected, [0])
actual = native(source, [0])
torch.testing.assert_close(source, expected)
torch.testing.assert_close(actual, ref)
assert actual.untyped_storage()._cdata == source.untyped_storage()._cdata
assert compiler.imported_graphs

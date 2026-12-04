# REQUIRES: aten-linalg_matrix_sqrth.default, buddy-lapack, torch-lapack
# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def call(x):
    return torch.ops.aten.linalg_matrix_sqrth.default(x)


for dtype in (torch.float32, torch.float64):
    base = torch.tensor([[5, 99], [4, 5]], dtype=dtype)
    x = torch.stack([base, torch.diag(torch.tensor([-3, 9], dtype=dtype))])
    expected = torch.tensor([[[2, 1], [1, 2]], [[0, 0], [0, 3]]], dtype=dtype)
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    native = torch.compile(
        call, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    result = native(x)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(result, call(x))
    assert any(
        type(n).__name__ == "MatrixSqrthOp"
        for g in compiler.imported_graphs
        for n in g.body
    )
    torch._dynamo.reset()
for dtype in (torch.complex64, torch.complex128):
    x = torch.tensor([[5, -1j], [4j, 5]], dtype=dtype)
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    native = torch.compile(
        call, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    torch.testing.assert_close(native(x), call(x))
    torch._dynamo.reset()
print("SQRTH_PASS")

# REQUIRES: aten-linalg_polar.default, buddy-lapack, torch-lapack
# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def call(x):
    return torch.ops.aten.linalg_polar.default(x)


for dtype in (torch.float32, torch.float64, torch.complex64, torch.complex128):
    x = torch.tensor(
        [[[3, 1], [1, 4], [-1, 2]], [[0, 0], [0, 2], [0, 1]]], dtype=dtype
    )
    if x.is_complex():
        x[0, 0, 0] += 2j
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    native = torch.compile(
        call, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    u, h = native(x)
    torch.testing.assert_close(u @ h, x)
    torch.testing.assert_close((u, h), call(x))
    assert compiler.imported_graphs
    torch._dynamo.reset()
# The LP64 workspace for a tall, one-column SVD is linear in the row count.
x = torch.ones(32768, 1, dtype=torch.float64)
compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
native = torch.compile(
    call, backend=TorchCompileBackend(compiler), fullgraph=True, dynamic=False
)
torch.testing.assert_close(native(x), call(x))

# ATen polar builds complex numbers from magnitudes and angles.
compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
assert (
    compiler._ops_map["polar.default"]
    is not compiler._ops_map["linalg_polar.default"]
)
assert (
    compiler._ops_registry["PolarOp"]
    is not compiler._ops_registry["LinalgPolarOp"]
)
print("POLAR_PASS")

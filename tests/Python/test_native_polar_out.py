# REQUIRES: aten-linalg_polar.out, buddy-lapack, torch-lapack
# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def call(x, u, h):
    return torch.ops.aten.linalg_polar.out(x, U=u, H=h)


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
    dst_u = torch.empty_like(x)
    dst_h = torch.empty((2, 2, 2), dtype=dtype)
    u, h = native(x, dst_u, dst_h)
    assert torch._C._is_alias_of(u, dst_u) and torch._C._is_alias_of(h, dst_h)
    torch.testing.assert_close(u @ h, x)
    torch.testing.assert_close(
        (u, h), call(x, torch.empty_like(dst_u), torch.empty_like(dst_h))
    )
    assert compiler.imported_graphs
    torch._dynamo.reset()
print("POLAR_OUT_PASS")

# REQUIRES: aten-_grouped_mm.out
# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def call(a, b, off, dst):
    return torch.ops.aten._grouped_mm.out(a, b, off, out=dst)


for a_shape, b_shape, out_shape, last in (
    ((2, 16, 16), (2, 16, 16), (2, 16, 16), None),
    ((16, 16), (2, 16, 16), (16, 16), 16),
    ((2, 16, 16), (16, 16), (16, 16), 16),
    ((16, 16), (16, 16), (2, 16, 16), 16),
):
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    native = torch.compile(
        call,
        backend=TorchCompileBackend(compiler),
        fullgraph=True,
        dynamic=False,
    )
    a = torch.randn(a_shape)
    b = torch.randn(b_shape)
    for cut in (0, 7):
        off = (
            None
            if last is None
            else torch.tensor([cut, last], dtype=torch.int32)
        )
        dst = torch.empty(out_shape)
        expected = call(a, b, off, torch.empty_like(dst))
        actual = native(a, b, off, dst)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(dst, expected, atol=1e-5, rtol=1e-5)
        assert torch._C._is_alias_of(actual, dst)
    assert compiler.imported_graphs
    torch._dynamo.reset()


def grouped(a, b):
    return torch.ops.aten._grouped_mm.default(a, b)


compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
native = torch.compile(
    grouped, backend=TorchCompileBackend(compiler), fullgraph=True
)
a = torch.randn(2, 8, 8)
b = torch.randn(2, 5, 8).transpose(-1, -2)
torch.testing.assert_close(native(a, b), grouped(a, b), check_stride=True)

a = (torch.arange(128) % 3).reshape(2, 8, 8).to(torch.bfloat16)
b = (torch.arange(80) % 3).reshape(2, 5, 8).to(torch.bfloat16).transpose(-1, -2)
torch.testing.assert_close(native(a, b), grouped(a, b), check_stride=True)

print("GROUPED_MM_PASS")

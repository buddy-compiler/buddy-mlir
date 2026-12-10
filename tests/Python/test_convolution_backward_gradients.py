# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions

torch.manual_seed(42)
op = torch.ops.aten.convolution_backward.default
for transposed in (False, True):
    x = torch.randn(1, 4, 5)
    w = torch.randn(4, 2, 3)
    stride, padding, dilation = [2], [1], [1]
    output_padding = [int(transposed)]
    forward = torch.ops.aten.convolution.default(
        x, w, None, stride, padding, dilation, transposed, output_padding, 2
    )
    grad = torch.randn_like(forward)
    args = (
        grad,
        x,
        w,
        [4],
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        2,
        [True, True, True],
    )
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    native = torch.compile(
        op, backend=TorchCompileBackend(compiler), fullgraph=True, dynamic=False
    )
    torch.testing.assert_close(native(*args), op(*args))
    assert compiler.imported_graphs

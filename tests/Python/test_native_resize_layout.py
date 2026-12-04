# REQUIRES: aten-_upsample_inter_area2d.default, aten-_upsample_lanczos2d_aa.default
# RUN: %PYTHON %s

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def check_native(function, x):
    torch._dynamo.reset()
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    native = torch.compile(
        function,
        backend=TorchCompileBackend(compiler),
        fullgraph=True,
        dynamic=False,
    )
    actual = native(x)
    expected = function(x)
    torch.testing.assert_close(actual, expected)
    # Explicitly check singleton dimensions, whose strides can distinguish
    # ATen layouts even when PyTorch considers the tensor contiguous in both.
    for result, reference in zip(actual, expected, strict=True):
        assert result.stride() == reference.stride()
    assert compiler.imported_graphs


def resize_with_sum(x):
    # The first scale changes the sampling grid while keeping the height.
    area = torch.ops.aten._upsample_inter_area2d.default(x, [5, 5], 1.06, 0.8)
    lanczos = torch.ops.aten._upsample_lanczos2d_aa.default(
        x, [5, 5], False, 1.06, 0.8
    )
    return x.sum(), area, lanczos


for channels in (1, 3):
    x = torch.arange(channels * 35, dtype=torch.float32).reshape(
        1, channels, 5, 7
    )
    for memory_format in (torch.contiguous_format, torch.channels_last):
        check_native(resize_with_sum, x.to(memory_format=memory_format))


def resize_byte(x):
    return (
        torch.ops.aten._upsample_inter_area2d.default(x, [5, 5], 1.06, 0.8),
    )


# INTER_AREA recovers channels-last for an HWC byte image with a size-1
# batch and short batch stride only when there is more than one channel.
for channels in (1, 3):
    x = torch.empty_strided(
        (1, channels, 5, 7), (1, 1, 7 * channels, channels), dtype=torch.uint8
    )
    x.copy_(torch.arange(x.numel(), dtype=x.dtype).reshape_as(x))
    check_native(resize_byte, x)

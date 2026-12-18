# REQUIRES: aten-_upsample_inter_area2d.vec
# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def call(x, size):
    return torch.ops.aten._upsample_inter_area2d.vec(x, size, None)


for dtype in (torch.float32, torch.float64, torch.uint8):
    x = torch.arange(70).reshape(1, 2, 5, 7).to(dtype)
    for memory_format in (torch.contiguous_format, torch.channels_last):
        x = x.contiguous(memory_format=memory_format)
        for size in ([3, 4], [7, 9], [5, 7]):
            compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
            native = torch.compile(
                call,
                backend=TorchCompileBackend(compiler),
                fullgraph=True,
                dynamic=False,
            )
            result = native(x, size)
            torch.testing.assert_close(result, call(x, size), check_stride=True)
            assert not torch._C._is_alias_of(result, x)
            assert compiler.imported_graphs
            torch._dynamo.reset()
print("INTER_AREA_VEC_PASS")

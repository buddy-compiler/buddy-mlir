# REQUIRES: aten-_foreach_clone.default
# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def call(x, y):
    return torch.ops.aten._foreach_clone.default([x, y])


compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
native = torch.compile(
    call, backend=TorchCompileBackend(compiler), fullgraph=True
)
for shape in ((2, 3), (3, 5), (7, 4)):
    x = torch.randn(shape)
    y = torch.randn(2, 3)
    result = native(x, y)
    torch.testing.assert_close(result, call(x, y))
    assert all(not torch._C._is_alias_of(a, b) for a, b in zip(result, (x, y)))
assert compiler.imported_graphs

x = torch.randn(2, 3).t()
y = torch.randn(2, 3, 4, 5).to(memory_format=torch.channels_last)
result = native(x, y)
torch.testing.assert_close(result, call(x, y), check_stride=True)
assert all(not torch._C._is_alias_of(a, b) for a, b in zip(result, (x, y)))

# BF16 travels through the memref ABI as uint16 words. Preserve signed zero
# and NaN payloads, as well as the dtype of each entry in a mixed result.
bits = torch.tensor([0x8000, 0x3F80, 0x7FC1, 0xFFC3], dtype=torch.uint16)
x = bits.view(torch.bfloat16)
y = torch.randn(4)
cloned_x, cloned_y = native(x, y)
assert cloned_x.dtype == torch.bfloat16
torch.testing.assert_close(cloned_x.view(torch.uint16), bits)
torch.testing.assert_close(cloned_y, y)

print("FOREACH_CLONE_PASS")

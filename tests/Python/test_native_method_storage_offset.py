# RUN: %PYTHON %s
"""Check that a full graph consumes the storage offset across tensor layouts."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def call(x, y):
    return y + x.storage_offset()


def add_offset(offset, y):
    return y + offset


# Older Dynamo rejects the Python int returned by the method during tracing.
# https://github.com/pytorch/pytorch/issues/196215
capture_method = tuple(map(int, torch.__version__.split(".")[:2])) >= (2, 16)
compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
native = torch.compile(
    call if capture_method else add_offset,
    backend=TorchCompileBackend(compiler),
    fullgraph=True,
)
base = torch.ones(3, 3, 4, 5)
for x, expected_offset in (
    (base, 0),
    (base[1:].transpose(1, 2), 60),
    (base.contiguous(memory_format=torch.channels_last), 0),
):
    y = torch.tensor([3, 6])
    offset = x.storage_offset()
    assert offset == expected_offset
    actual = native(x if capture_method else offset, y)
    torch.testing.assert_close(actual, call(x, y))
assert compiler.imported_graphs
print("METHOD_PASS")

# REQUIRES: aten-_philox_randint_.default
# RUN: %PYTHON %s
"""Check keyed randint generation and the in-place ATen contract."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def call(dst, key):
    return torch.ops.aten._philox_randint_.default(dst, key, -7, 19)


for dtype in (torch.int32, torch.int64):
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    native = torch.compile(
        call,
        backend=TorchCompileBackend(compiler),
        fullgraph=True,
        dynamic=False,
    )
    for seed in (17, (1 << 64) - 1):
        key = torch.tensor([seed, 31], dtype=torch.uint64)
        dst = torch.zeros((3, 5), dtype=dtype)
        expected = call(dst.clone(), key)
        actual = native(dst, key)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(dst, expected, rtol=0, atol=0)
        assert torch._C._is_alias_of(actual, dst)
    assert any(
        type(node).__name__ == "PhiloxRandintOp"
        for graph in compiler.imported_graphs
        for node in graph.body
    )
    torch._dynamo.reset()


# ATen reduces in the sample width before narrowing to the output dtype.
def narrow(dst, key):
    return torch.ops.aten._philox_randint_.default(dst, key, 256, 271)


backend = TorchCompileBackend(
    DynamoCompiler(aot_autograd_decomposition=decompositions)
)
dst = torch.zeros(12, dtype=torch.uint8)
key = torch.tensor([3, 7], dtype=torch.uint64)
native = torch.compile(narrow, backend=backend, fullgraph=True, dynamic=False)
torch.testing.assert_close(native(dst.clone(), key), narrow(dst.clone(), key))


def empty_interval(dst, key):
    return torch.ops.aten._philox_randint_.default(dst, key, -(2**31), 2**31)


dst = torch.zeros(4, dtype=torch.int32)
try:
    empty_interval(dst, key)
except RuntimeError as exc:
    assert "non-empty" in str(exc)
else:
    raise AssertionError("eager accepted an empty interval")

try:
    torch.compile(
        empty_interval, backend=backend, fullgraph=True, dynamic=False
    )(dst, key)
except torch._dynamo.exc.BackendCompilerFailed as exc:
    assert "nonempty sample interval" in str(exc)
else:
    raise AssertionError("lowering accepted a zero divisor")
print("PASS_randint")

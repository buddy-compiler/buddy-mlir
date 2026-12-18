# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def check(function, *args):
    backend = TorchCompileBackend(
        DynamoCompiler(aot_autograd_decomposition=decompositions)
    )
    compiled = torch.compile(
        function, backend=backend, fullgraph=True, dynamic=False
    )
    torch.testing.assert_close(compiled(*args), function(*args), rtol=0, atol=0)


def bytes_and_comparisons(x, y):
    byte = x.to(torch.uint8)
    return byte, byte.int(), byte.float(), byte.bool(), byte > y, byte <= y


check(
    bytes_and_comparisons,
    torch.tensor([[-1, 0, 127, 128, 255, 256]], dtype=torch.int32),
    torch.tensor([[128], [255]], dtype=torch.uint8),
)
check(
    lambda x: (x.to(torch.uint64), x.to(torch.uint8)),
    torch.tensor(-1, dtype=torch.int32),
)
check(
    lambda x: (x.double(), x.to(torch.int64), x.to(torch.uint8)),
    torch.tensor([0, 2**63, 2**64 - 1], dtype=torch.uint64),
)
check(
    lambda x: x.to(torch.uint8),
    torch.tensor([-1.25, 0.0, 128.9, 257.5], dtype=torch.float64),
)
check(
    lambda x: x.to(torch.uint64),
    torch.tensor([0.0, 257.5, float(2**63)], dtype=torch.float64),
)
check(
    lambda x, y: (x == y, x != y),
    torch.tensor([[0, 2**63, 2**64 - 1]], dtype=torch.uint64),
    torch.tensor([[0], [2**63]], dtype=torch.uint64),
)

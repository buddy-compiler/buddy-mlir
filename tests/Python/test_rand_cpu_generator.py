# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def sample(x):
    return x + torch.rand(x.shape, dtype=x.dtype)


for dtype in (torch.float32, torch.float64):
    x = torch.zeros(2, 3, dtype=dtype)
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    native = torch.compile(
        sample,
        backend=TorchCompileBackend(compiler),
        fullgraph=True,
        dynamic=False,
    )
    for seed in (0, 42):
        torch.manual_seed(seed)
        ref = [sample(x), sample(x)]
        end = torch.get_rng_state()
        torch.manual_seed(seed)
        for expected in ref:
            torch.testing.assert_close(native(x), expected, atol=0, rtol=0)
        assert torch.equal(torch.get_rng_state(), end)
    assert compiler.imported_graphs

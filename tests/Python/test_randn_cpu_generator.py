# REQUIRES: torch-normal-runtime
# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions

op = torch.ops.aten.randn.default
for dtype in (torch.float32, torch.float64):
    for n in (0, 3, 16, 19):
        compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
        native = torch.compile(
            op,
            backend=TorchCompileBackend(compiler),
            fullgraph=True,
            dynamic=False,
        )
        torch.manual_seed(17)
        torch.randn(1)
        refs = [op([n], dtype=dtype), op([n], dtype=dtype)]
        end = torch.get_rng_state()
        torch.manual_seed(17)
        torch.randn(1)
        for expected in refs:
            torch.testing.assert_close(
                native([n], dtype=dtype), expected, rtol=0, atol=0
            )
        assert torch.equal(torch.get_rng_state(), end)
        assert compiler.imported_graphs

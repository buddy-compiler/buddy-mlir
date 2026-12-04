# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions

op = torch.ops.aten.randperm.default
for n in (0, 1, 8, 17):
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    native = torch.compile(
        op, backend=TorchCompileBackend(compiler), fullgraph=True, dynamic=False
    )
    torch.manual_seed(32)
    expected = [op(n), op(n)]
    end = torch.get_rng_state()
    torch.manual_seed(32)
    for ref in expected:
        torch.testing.assert_close(native(n), ref, rtol=0, atol=0)
    assert torch.equal(end, torch.get_rng_state())
    assert compiler.imported_graphs

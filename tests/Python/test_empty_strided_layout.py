# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions

op = torch.ops.aten.empty_strided.default
for shape, strides in [([0], [1]), ([2, 3], [1, 4]), ([2, 3], [0, 1])]:
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    native = torch.compile(
        op, backend=TorchCompileBackend(compiler), fullgraph=True, dynamic=False
    )
    output = native(shape, strides, dtype=torch.float32)
    assert list(output.shape) == shape and list(output.stride()) == strides
    assert compiler.imported_graphs

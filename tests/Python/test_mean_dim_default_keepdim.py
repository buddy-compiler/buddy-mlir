# RUN: %PYTHON %s 2>&1 | FileCheck %s
#
# mean over a dimension without keepdim (aten.mean.dim with two arguments):
# only the reduced dimension is dropped, not the other ones of size 1.

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions as inductor_decomp


def foo(x):
    return torch.mean(x, dim=-2)


x = torch.randn(1, 4, 8)
dynamo_compiler = DynamoCompiler(
    primary_registry=tosa.ops_registry,
    aot_autograd_decomposition=inductor_decomp,
)
foo_mlir = torch.compile(foo, backend=dynamo_compiler)
assert torch.allclose(foo_mlir(x), foo(x))
(graph,) = dynamo_compiler._imported_graphs
graph.lower_to_top_level_ir()
print(graph._imported_module)

# CHECK-LABEL: func.func @forward
# CHECK: tosa.reduce_sum
# CHECK: tosa.reshape {{.*}} -> tensor<1x8xf32>
# CHECK: return {{.*}} : tensor<1x8xf32>

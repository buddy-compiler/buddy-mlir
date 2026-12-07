# RUN: %PYTHON %s 2>&1 | FileCheck %s
#
# promote_matmul_accumulator: an f16 matmul multiplies its f16 operands into
# f32, and its users take the result rounded to f16 once.

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph import GraphDriver
from buddy.compiler.graph.transform import (
    promote_matmul_accumulator,
    simply_fuse,
)
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions as inductor_decomp


def foo(x, w, b):
    return torch.matmul(x, w) + b


x = torch.ones([4, 8], dtype=torch.float16)
w = torch.ones([8, 16], dtype=torch.float16)
b = torch.ones([4, 16], dtype=torch.float16)
dynamo_compiler = DynamoCompiler(
    primary_registry=tosa.ops_registry,
    aot_autograd_decomposition=inductor_decomp,
)
(graph,) = dynamo_compiler.importer(foo, x, w, b)
graph.fuse_ops([simply_fuse])
# After fusion, as import_model.py applies it: the subgraph gets the
# conversion too.
promote_matmul_accumulator(graph)
driver = GraphDriver(graph)
driver.subgraphs[0].lower_to_top_level_ir()
print(driver.subgraphs[0]._imported_module)

# CHECK-LABEL: func.func @subgraph0
# CHECK: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<4x16xf32>
# CHECK: %[[MM:.*]] = linalg.matmul {{.*}} ins(%{{.*}}, %{{.*}} : tensor<4x8xf16>, tensor<8x16xf16>) outs(%[[ZERO]] : tensor<4x16xf32>) -> tensor<4x16xf32>
# CHECK: %[[HALF:.*]] = tosa.cast %[[MM]] : (tensor<4x16xf32>) -> tensor<4x16xf16>
# CHECK: tosa.add %[[HALF]], %{{.*}} : (tensor<4x16xf16>, tensor<4x16xf16>) -> tensor<4x16xf16>

# RUN: %PYTHON %s | FileCheck %s

import torch
from buddy.compiler.frontend import DynamoCompiler


def foo(x):
    return torch.ops.aten.as_strided.default(x, (2, 2), (1, 1), 1)


in1 = torch.arange(64, dtype=torch.float32).reshape(8, 8)
dynamo_compiler = DynamoCompiler()
graphs = dynamo_compiler.importer(foo, in1)
assert len(graphs) == 1
graph = graphs[0]
graph.lower_to_top_level_ir()
mlir = str(graph._imported_module)

(actual,) = dynamo_compiler.dynamo_run()(in1)
torch.testing.assert_close(actual, foo(in1), rtol=0, atol=0)

print(mlir)

# Offset 1 plus the row and column implements the overlapping view.
# CHECK-LABEL: func.func @forward
# CHECK: tensor.generate
# CHECK: ^bb0(%[[I:[a-zA-Z0-9_]+]]: index, %[[J:[a-zA-Z0-9_]+]]: index):
# CHECK: %[[OFFSET:[a-zA-Z0-9_]+]] = arith.constant 1 : index
# CHECK: %[[ROW:[a-zA-Z0-9_]+]] = arith.addi %[[OFFSET]], %[[I]] : index
# CHECK: arith.addi %[[ROW]], %[[J]] : index
# CHECK: tensor.extract
# CHECK: tensor.yield

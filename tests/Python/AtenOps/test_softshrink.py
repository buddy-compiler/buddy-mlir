# RUN: %PYTHON %s 2>&1 | FileCheck %s

import torch
import torch.nn.functional as F
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions as inductor_decomp

dynamo_compiler = DynamoCompiler(
    primary_registry=tosa.ops_registry,
    aot_autograd_decomposition=inductor_decomp,
)


# Define a simple function using softshrink
def softshrink_func(x):
    return F.softshrink(x, lambd=0.5)


# Include both sides of each threshold, the inclusive boundaries, and NaN.
input_data = torch.tensor(
    [[-1.0, -0.5, -0.25, 0.0], [0.25, 0.5, 1.0, float("nan")]]
)

# Compile the function
graphs = dynamo_compiler.importer(softshrink_func, input_data)

# Print the generated MLIR module
assert len(graphs) == 1
graphs[0].lower_to_top_level_ir()
print(graphs[0]._imported_module)

native = torch.compile(
    softshrink_func,
    backend=TorchCompileBackend(dynamo_compiler),
    fullgraph=True,
)
torch.testing.assert_close(
    native(input_data), softshrink_func(input_data), equal_nan=True
)

# CHECK: module {
# CHECK: func.func @forward
# CHECK: tosa.greater
# CHECK: {{(tosa|arith)\.select}}
# CHECK: return
# CHECK: }

# RUN: %PYTHON %s 2>&1 | FileCheck %s
#
# eliminate_transpose (graph/transform/eliminate_weight_transpose.py) stores
# the transposed data of the very parameter whose transpose it removes, also
# when another parameter of the same shape comes first in the parameter
# list (two [4, 8] projections; the first one's output unused, so its
# transpose is gone but its placeholder is not), and replaces the transpose
# also among the tensors of a cat.

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph.operation import CatOp, MatmulOp
from buddy.compiler.graph.transform import eliminate_transpose
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions as inductor_decomp


class TwoProjections(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.randn(8))
        self.unused = torch.nn.Linear(8, 4, bias=False)
        self.used = torch.nn.Linear(8, 4, bias=False)

    def forward(self, x):
        x = x * self.scale
        self.unused(x)  # dead, its weight still a parameter
        return self.used(x)


torch.manual_seed(0)
model = TwoProjections().eval()
compiler = DynamoCompiler(
    primary_registry=tosa.ops_registry,
    aot_autograd_decomposition=inductor_decomp,
)
with torch.no_grad():
    (graph,) = compiler.importer(model, torch.randn(1, 8))
graph.perform([eliminate_transpose])
refs = dict(zip((p.name for p in graph.params), graph._params_ref))
(mm,) = [n for n in graph.body if isinstance(n, MatmulOp)]
weight = refs[str(mm.args[1])]
print(
    "matmul weight is used.weight.T:", torch.equal(weight, model.used.weight.T)
)
# CHECK: matmul weight is used.weight.T: True


# A transposed weight among the tensors of a cat: the cat refers to the
# weight itself afterwards, not to the removed transpose.
class CatTransposed(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(4, 8))

    def forward(self, x):
        return torch.cat([x, self.weight.t()], dim=0)


compiler = DynamoCompiler(
    primary_registry=tosa.ops_registry,
    aot_autograd_decomposition=inductor_decomp,
)
with torch.no_grad():
    (graph,) = compiler.importer(CatTransposed().eval(), torch.randn(2, 4))
graph.perform([eliminate_transpose])
(cat,) = [n for n in graph.body if isinstance(n, CatOp)]
dangling = [a for a in cat.args[0] if str(a) not in graph.node_table]
parents_ok = all(p in graph.node_table for p in cat._parents)
print("cat tensors all in the graph:", not dangling and parents_ok)
# CHECK: cat tensors all in the graph: True

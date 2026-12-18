# RUN: %PYTHON %s | FileCheck %s
import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph.transform import (
    pack_quantized_matmul_weights,
    simply_fuse,
)
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions


class Linear(torch.nn.Module):
    def __init__(self, extra_use=False):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.arange(128 * 128).to(torch.int8).reshape(128, 128),
            requires_grad=False,
        )
        self.scale = torch.nn.Parameter(
            torch.ones(1, 128, dtype=torch.float16), requires_grad=False
        )
        self.extra_use = extra_use

    def forward(self, x):
        result = x @ (self.weight.to(x.dtype) * self.scale)
        return (
            (result, self.weight.to(torch.float16) + 1)
            if self.extra_use
            else result
        )


def trace(model, rows):
    compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=decompositions,
    )
    return compiler.importer(model, torch.ones(rows, 128, dtype=torch.float16))[
        0
    ]


model = Linear()
graphs = [trace(model, rows) for rows in (1, 5)]
original = model.weight.detach().clone()
indices = pack_quantized_matmul_weights(graphs, 64)
a = graphs[0]._params_ref[indices[0][0]]
b = graphs[1]._params_ref[indices[1][0]]
assert a is b
assert torch.equal(model.weight, original)
assert torch.equal(
    a.reshape(2, 128, 64).permute(1, 0, 2).reshape(128, 128), original
)
for graph in graphs:
    graph.fuse_ops([simply_fuse])
    graph.lower_to_top_level_ir()
    graph._imported_module.operation.verify()
    assert "buddy.packed_panel = 64" in str(graph._imported_module)
print("shared packed bytes and lowering: PASS")
# CHECK: shared packed bytes and lowering: PASS

for bad in ("width", "extra-use", "different-weights", "already-packed"):
    if bad == "already-packed":
        candidates = graphs
    else:
        one = Linear(extra_use=bad == "extra-use")
        two = Linear() if bad == "different-weights" else one
        candidates = [trace(one, 1), trace(two, 5)]
    before = [list(g._params_ref) for g in candidates]
    try:
        pack_quantized_matmul_weights(candidates, 63 if bad == "width" else 64)
    except ValueError:
        pass
    else:
        raise AssertionError(bad)
    assert all(
        all(a is b for a, b in zip(old, g._params_ref))
        for old, g in zip(before, candidates)
    )
print("unsupported layouts/consumers rejected before mutation: PASS")
# CHECK: unsupported layouts/consumers rejected before mutation: PASS

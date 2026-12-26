# RUN: %PYTHON %s

import os
import sys

from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph import GraphDriver
from buddy.compiler.graph.transform import simply_fuse

sys.path.insert(
    0, os.path.join(os.environ["BUDDY_SRC_ROOT"], "tools", "buddy-codegen")
)
import import_model  # noqa: E402
import torch  # noqa: E402


class Linear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        bits = torch.full((16, 128), 0x3C00, dtype=torch.int16)
        bits[0, 1] = -32768  # Negative zero.
        bits[0, 32] = 0x0001
        bits[0, 64] = 0x0001
        bits[1, 64] = 0x7BFF  # This panel cannot be scaled in FP16.
        bits[0, 96] = 0x03FF
        self.weight = torch.nn.Parameter(bits.view(torch.float16))

    def forward(self, x):
        return x @ self.weight


model = Linear().eval()
compiler = DynamoCompiler(func_name="prefill")
with torch.no_grad():
    (graph,) = compiler.importer(
        model, torch.ones((16, 16), dtype=torch.float16)
    )
params = compiler.imported_params[graph]
(weight,) = params
original = weight.view(torch.int16).clone()
assert import_model.fp16_ime_b_exponents(weight) == (0, 10, -1, 1)
fingerprint = import_model.annotate_prefill_b_exponents(
    graph, params, ["16x128"]
)
assert fingerprint
assert torch.equal(weight.view(torch.int16), original)
graph.fuse_ops([simply_fuse])
driver = GraphDriver(graph)
driver.subgraphs[0].lower_to_top_level_ir()
mlir = str(driver.subgraphs[0]._imported_module)
assert "ime.prefill_b_exponents = array<i8: 0, 10, -1, 1>" in mlir
assert "tensor<16x128xf16>" in mlir

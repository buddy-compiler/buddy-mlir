# RUN: %PYTHON %s 2>&1 | FileCheck %s
#
# k3_w4_rewrite on a traced MoE block with a gated shared expert
# (buddy::moe_experts_shared, Qwen4-MoE) and HF Qwen3-MoE's routing:
#
# - the reference op is the routed experts plus the gated shared expert;
# - the block becomes one "moe" kernel with the shared expert ("_s"): the
#   shared expert is packed as one more expert (its own parameters dropped),
#   its gate weight an argument of the kernel;
# - the router stays f32 (mark_moe_routers) when it shares its input with two
#   other Linears and its width is a multiple of a weight tile: without it,
#   rewrite_qkv would take it as part of a q / k / v group;
# - router_bf16 stores the router as its bf16 bytes ("_rb");
# - a shared expert of another intermediate size than the experts' is
#   refused.

import re

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph.operation import CallExternalOp, PlaceholderOp
from buddy.compiler.graph.transform import (
    eliminate_matmul_transpose_reshape,
    eliminate_transpose,
    k3_w4,
)
from buddy.compiler.moe import moe_experts, moe_experts_shared
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions as inductor_decomp

T, H, I, E, K = 32, 256, 128, 128, 2  # rows, hidden, inter, experts, top-k


class Block(torch.nn.Module):
    def __init__(self, shared_inter=I):
        super().__init__()
        self.router = torch.nn.Linear(H, E, bias=False)
        self.gate_up = torch.nn.Parameter(torch.randn(E, 2 * I, H) * 0.05)
        self.down = torch.nn.Parameter(torch.randn(E, H, I) * 0.05)
        si = shared_inter
        self.s_gate_up = torch.nn.Parameter(torch.randn(2 * si, H) * 0.05)
        self.s_down = torch.nn.Parameter(torch.randn(H, si) * 0.05)
        self.s_gate = torch.nn.Parameter(torch.randn(1, H) * 0.05)
        # two other Linears of the block's input
        self.a = torch.nn.Linear(H, 128, bias=False)
        self.b = torch.nn.Linear(H, 128, bias=False)

    def forward(self, x):
        probs = torch.softmax(self.router(x), dim=-1)
        w, idx = torch.topk(probs, K, dim=-1)
        w = w / w.sum(dim=-1, keepdim=True)
        y = moe_experts_shared(
            x,
            idx,
            w,
            self.gate_up,
            self.down,
            self.s_gate_up,
            self.s_down,
            self.s_gate,
        )
        return y, self.a(x), self.b(x)


def imported(module, x):
    compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=inductor_decomp,
    )
    with torch.no_grad():
        (graph,) = compiler.importer(module.eval(), x)
    graph.perform([eliminate_transpose, eliminate_matmul_transpose_reshape])
    return graph


def calls(graph):
    return sorted(
        re.sub(r"_m\d+_k\d+(_i\d+_e\d+_t\d+|_n\d+)", "", n.call_func_name)
        for n in graph.body
        if isinstance(n, CallExternalOp)
    )


torch.manual_seed(0)
block = Block().eval()
x = torch.randn(T, H)

# The reference: the routed experts plus the gated shared expert.
with torch.no_grad():
    probs = torch.softmax(block.router(x), dim=-1)
    w, idx = torch.topk(probs, K, dim=-1)
    w = w / w.sum(dim=-1, keepdim=True)
    got = moe_experts_shared(
        x,
        idx,
        w,
        block.gate_up,
        block.down,
        block.s_gate_up,
        block.s_down,
        block.s_gate,
    )
    gu = x @ block.s_gate_up.t()
    h = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
    want = moe_experts(x, idx, w, block.gate_up, block.down) + torch.sigmoid(
        x @ block.s_gate.t()
    ) * (h @ block.s_down.t())
print("reference:", torch.allclose(got, want, atol=1e-6))
# CHECK: reference: True

for router_bf16 in (False, True):
    g = imported(block, x)
    params = {p.name for p in g.body if isinstance(p, PlaceholderOp)}
    specs = k3_w4.k3_w4_rewrite(g, T, None, 4, router_bf16=router_bf16)
    left = {p.name for p in g.body if isinstance(p, PlaceholderOp)}
    (moe,) = [s for s in specs if s["kind"] == "moe"]
    print(
        f"router_bf16 {router_bf16}:",
        calls(g),
        f"slots {k3_w4._moe_slots(moe)}, params {len(params)} -> {len(left)}",
    )
    k3_w4.gen_kernels(specs)
# the router in the moe kernel, a and b plain kernels; the shared expert's
# gate / up and down parameters gone (packed with the experts)
# CHECK-NEXT: router_bf16 False: ['k3_moe_s', 'k3_q4_plain', 'k3_q4_plain'] slots 3, params 9 -> 7
# CHECK-NEXT: router_bf16 True: ['k3_moe_s_rb', 'k3_q4_plain', 'k3_q4_plain'] slots 3, params 9 -> 7

bad = imported(Block(shared_inter=256).eval(), x)
try:
    k3_w4.k3_w4_rewrite(bad, T, None, 4)
except RuntimeError as e:
    print("refused:", e)
# CHECK-NEXT: refused: k3_w4: {{.*}}: the shared expert's intermediate size 256 is not the experts' 128

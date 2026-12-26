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
# - router_bf16 gives the kernel the router as its bf16 bytes ("_rb") in a
#   parameter of its own, those of torch's .to(torch.bfloat16) (halfway
#   cases, NaN and infinities included); the f32 router is dropped when
#   nothing else uses it, kept when the router logits are an output too;
# - with moe_ime (and use_ime), the "_ime" kernel; sizes its step does not
#   take are refused;
# - shared expert parameters of other shapes are refused (the op itself
#   fails on most; another intermediate size than the experts' traces).

import re

import numpy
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
    def __init__(self, shared_inter=None, logits=False, inter=I):
        super().__init__()
        self.router = torch.nn.Linear(H, E, bias=False)
        self.gate_up = torch.nn.Parameter(torch.randn(E, 2 * inter, H) * 0.05)
        self.down = torch.nn.Parameter(torch.randn(E, H, inter) * 0.05)
        si = shared_inter or inter
        self.s_gate_up = torch.nn.Parameter(torch.randn(2 * si, H) * 0.05)
        self.s_down = torch.nn.Parameter(torch.randn(H, si) * 0.05)
        self.s_gate = torch.nn.Parameter(torch.randn(1, H) * 0.05)
        self.logits = logits
        # two other Linears of the block's input
        self.a = torch.nn.Linear(H, 128, bias=False)
        self.b = torch.nn.Linear(H, 128, bias=False)

    def forward(self, x):
        logits = self.router(x)
        probs = torch.softmax(logits, dim=-1)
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
        if self.logits:
            return y, self.a(x), self.b(x), logits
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

# router values whose bf16 rounding is a tie (low half 0x8000: to the even
# upper half, down for 0x3f80, up for 0x3f81), just below / above one, and
# NaN, infinities, the largest f32 (to infinity)
special = numpy.array(
    [
        0x3F808000,
        0x3F818000,
        0x3F807FFF,
        0x3F808001,
        0xBF818000,
        0x7FC00001,
        0x7FFFFFFF,
        0x7F800000,
        0xFF800000,
        0x7F7FFFFF,
        0x00000001,
        0x80008000,
    ],
    numpy.uint32,
).view(numpy.float32)
with torch.no_grad():
    block.router.weight.view(-1)[: len(special)] = torch.from_numpy(special)


def params(graph):
    return dict(
        zip((p.name for p in graph.params), graph._params_ref, strict=True)
    )


x_finite = torch.randn(T, H)
for router_bf16 in (False, True):
    g = imported(block, x_finite)
    n_params = len(params(g))
    specs = k3_w4.k3_w4_rewrite(g, T, None, 4, router_bf16=router_bf16)
    (moe,) = [s for s in specs if s["kind"] == "moe"]
    print(
        f"router_bf16 {router_bf16}:",
        calls(g),
        f"slots {k3_w4._moe_slots(moe)}, params {n_params} -> {len(params(g))}",
    )
    k3_w4.gen_kernels(specs)
    if router_bf16:
        (call,) = [n for n in g.body if n.name.startswith("moe_experts")]
        packed = params(g)[str(call.args[1])].numpy()
        w32 = block.router.weight.detach().t().contiguous().reshape(-1)
        want = w32.to(torch.bfloat16).view(torch.int16).numpy().view("<u2")
        got = packed.view("<u2")
        nan = numpy.isnan(w32.numpy())
        # NaN: any NaN (torch's own differs between its code paths)
        got_nan = ((got & 0x7F80) == 0x7F80) & ((got & 0x7F) != 0)
        same = numpy.array_equal(got[~nan], want[~nan]) and got_nan[nan].all()
        print("bf16 bytes as torch:", same, f"({nan.sum()} NaN)")
# the router in the moe kernel, a and b plain kernels; the shared expert's
# gate / up and down parameters gone (packed with the experts)
# CHECK-NEXT: router_bf16 False: ['k3_moe_s', 'k3_q4_plain', 'k3_q4_plain'] slots 3, params 8 -> 6
# CHECK-NEXT: router_bf16 True: ['k3_moe_s_rb', 'k3_q4_plain', 'k3_q4_plain'] slots 3, params 8 -> 6
# CHECK-NEXT: bf16 bytes as torch: True (2 NaN)

# The router logits an output too: the f32 router stays for them.
g = imported(Block(logits=True).eval(), x_finite)
specs = k3_w4.k3_w4_rewrite(g, T, None, 4, router_bf16=True)
live = [
    n
    for n in g.body
    if isinstance(n, PlaceholderOp)
    and n._children
    and list(n.tensor_meta["shape"]) == [H, E]
]
print("logits output, f32 router kept:", len(live), live[0]._children[:1])
# CHECK: logits output, f32 router kept: 1 ['{{.*}}']

bad = imported(Block(shared_inter=256).eval(), x_finite)
try:
    k3_w4.k3_w4_rewrite(bad, T, None, 4)
except RuntimeError as e:
    print("refused:", e)
# CHECK: refused: k3_w4: {{.*}}: the shared expert needs gate_up [256, 256], down [256, 128] and gate [1, 256] (the experts' intermediate size); got [512, 256], [256, 256], [1, 256]

for inter in (I, 96):
    g = imported(Block(inter=inter).eval(), torch.randn(64, H))
    try:
        specs = k3_w4.k3_w4_rewrite(g, 64, None, 4, use_ime=True, moe_ime=True)
        print("moe_ime:", [s["name"] for s in specs if s["kind"] == "moe"])
    except RuntimeError as e:
        print("moe_ime refused:", e)
# CHECK: moe_ime: ['k3_moe_m64_k256_i128_e128_t2_s_ime']
# CHECK-NEXT: moe_ime refused: k3_w4: {{.*}}: the MoE kernel on the matrix engine needs an intermediate size that is a multiple of 64 and a hidden size that is a multiple of 128; got 96 and 256

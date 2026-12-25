# RUN: %PYTHON %s 2>&1 | FileCheck %s
#
# k3_w4_rewrite on a traced gated attention written with the ops of
# frontend/Python/cache_attention.py: qk_norm_rope becomes one kernel call
# (rewrite_qk_norm_rope), cache_attention the attention kernel with
# rotation off (rewrite_cache_attention: its results are the kernel's 0, 2,
# 3, the caches written in place). With merge_pairs two Linears of one input
# become one "multi" kernel, else two. The kernels of the specs build and
# verify. Two attentions of one shape and different scales get their own
# kernels; a graph with no parameters gets the rotation-off parameter. Shapes
# the kernels do not take (a head size of 48, an odd rotary size; an
# attention head size of 33, a prefill of 8 rows) are refused with a
# message.

import re

import torch
from buddy.compiler import cache_attention as ca
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph.operation import (
    CacheAttentionOp,
    CallExternalOp,
    QKNormRopeOp,
)
from buddy.compiler.graph.transform import (
    eliminate_matmul_transpose_reshape,
    eliminate_transpose,
    k3_w4,
)
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions as inductor_decomp

T, C, HQ, HKV, D, L = 32, 256, 4, 2, 64, 64  # rows, width, heads, head dim, ctx


class Attention(torch.nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.qg = torch.nn.Linear(C, HQ * 2 * d, bias=False)
        self.k = torch.nn.Linear(C, HKV * d, bias=False)
        self.v = torch.nn.Linear(C, HKV * d, bias=False)
        self.qn = torch.nn.Parameter(torch.ones(d))
        self.kn = torch.nn.Parameter(torch.ones(d))
        self.d = d

    def forward(self, x, cos, sin, k_cache, v_cache, pos):
        q, gate, k = ca.qk_norm_rope(
            self.qg(x), self.k(x), self.qn, self.kn, cos, sin, 1e-6
        )
        o, k_cache, v_cache = ca.cache_attention(
            q, k, self.v(x), k_cache, v_cache, pos, self.d**-0.5
        )
        return o * gate, k_cache, v_cache


def inputs(d=D):
    return (
        torch.randn(T, C),
        torch.randn(T, d // 2),
        torch.randn(T, d // 2),
        torch.zeros(1, HKV, L, d),
        torch.zeros(1, HKV, L, d),
        torch.arange(T),
    )


def imported(module, *args):
    compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=inductor_decomp,
    )
    with torch.no_grad():
        (graph,) = compiler.importer(module.eval(), *args)
    graph.perform([eliminate_transpose, eliminate_matmul_transpose_reshape])
    return graph


def calls(graph):
    return sorted(
        re.sub(r"_m\d+.*", "", n.call_func_name)
        for n in graph.body
        if isinstance(n, CallExternalOp)
    )


torch.manual_seed(0)
graph = imported(Attention(), *inputs())
count = lambda cls: sum(isinstance(n, cls) for n in graph.body)  # noqa: E731
print(
    "before:", f"qknr {count(QKNormRopeOp)} attention {count(CacheAttentionOp)}"
)
# CHECK: before: qknr 1 attention 1
specs = k3_w4.k3_w4_rewrite(graph, T, None, 4)
print(
    "after:",
    f"qknr {count(QKNormRopeOp)} attention {count(CacheAttentionOp)}",
    calls(graph),
)
# q / gate, then k and v (two Linears of one input: separate plain kernels
# without merge_pairs), the norm / RoPE, the attention.
# CHECK-NEXT: after: qknr 0 attention 0 ['k3_attn', 'k3_q4_multi', 'k3_qknr']
(attn,) = [
    n
    for n in graph.body
    if isinstance(n, CallExternalOp) and n.call_func_name.startswith("k3_attn")
]
print("attention writes:", attn.written_args)
# CHECK-NEXT: attention writes: [3, 4]
k3_w4.gen_kernels(specs)
print("kernels verify: True")
# CHECK-NEXT: kernels verify: True


class Pair(torch.nn.Module):
    """Two Linears of one input (Qwen4's linear-attention qkv and z)."""

    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(C, 256, bias=False)
        self.b = torch.nn.Linear(C, 128, bias=False)

    def forward(self, x):
        return self.a(x), self.b(x)


for merge in (False, True):
    g = imported(Pair(), torch.randn(T, C))
    k3_w4.k3_w4_rewrite(g, T, None, 4, merge_pairs=merge)
    print(f"merge_pairs {merge}:", calls(g))
# CHECK-NEXT: merge_pairs False: ['k3_q4_plain', 'k3_q4_plain']
# CHECK-NEXT: merge_pairs True: ['k3_q4_multi']

bad = imported(Attention(d=48), *inputs(d=48))
try:
    k3_w4.k3_w4_rewrite(bad, T, None, 4)
except RuntimeError as e:
    print("refused:", str(e).split(",")[0])
# CHECK-NEXT: refused: k3_w4: qk_norm_rope: needs D a multiple of 32


class TwoScales(torch.nn.Module):
    """Two attentions of one shape and different scales, no parameters."""

    def forward(self, q, k, v, kc1, vc1, kc2, vc2, pos):
        o1, _, _ = ca.cache_attention(q, k, v, kc1, vc1, pos, 0.125)
        o2, _, _ = ca.cache_attention(q, k, v, kc2, vc2, pos, 0.25)
        return o1 + o2


cache = lambda: torch.zeros(1, HKV, L, D)  # noqa: E731
g = imported(
    TwoScales(),
    torch.randn(T, HQ * D),
    torch.randn(T, HKV * D),
    torch.randn(T, HKV * D),
    cache(),
    cache(),
    cache(),
    cache(),
    torch.arange(T),
)
specs = k3_w4.k3_w4_rewrite(g, T, None, 4)
print("two scales:", sorted(s["scale"] for s in specs if s["kind"] == "attn"))
# CHECK-NEXT: two scales: [0.125, 0.25]


odd = imported(
    Attention(),
    torch.randn(T, C),
    torch.randn(T, 33),
    torch.randn(T, 33),
    torch.zeros(1, HKV, L, D),
    torch.zeros(1, HKV, L, D),
    torch.arange(T),
)
try:
    k3_w4.k3_w4_rewrite(odd, T, None, 4)
except RuntimeError as e:
    print("odd rotary refused:", str(e).split(",")[0])
# CHECK-NEXT: odd rotary refused: k3_w4: qk_norm_rope: needs D a multiple of 32


class Bare(torch.nn.Module):
    def forward(self, q, k, v, kc, vc, pos):
        return ca.cache_attention(q, k, v, kc, vc, pos, 0.125)[0]


for rows, d in ((1, 33), (8, 64)):
    g = imported(
        Bare(),
        torch.randn(rows, HQ * d),
        torch.randn(rows, HKV * d),
        torch.randn(rows, HKV * d),
        torch.zeros(1, HKV, L, d),
        torch.zeros(1, HKV, L, d),
        torch.arange(rows),
    )
    try:
        k3_w4.k3_w4_rewrite(g, rows, None, 4)
    except RuntimeError as e:
        print(f"attention m{rows} d{d} refused:", str(e).split(";")[0])
# CHECK-NEXT: attention m1 d33 refused: k3_w4: cache_attention: needs q [T, Hq * D]
# CHECK-NEXT: attention m8 d64 refused: k3_w4: cache_attention: needs q [T, Hq * D]

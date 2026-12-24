# RUN: %PYTHON %s 2>&1 | FileCheck %s
#
# k3_w4_rewrite on a traced linear-attention block (frontend/Python/
# linear_attention.py): the causal convolution and the gated delta rule
# become one kernel call each (rewrite_causal_conv1d, rewrite_gated_delta_rule;
# the kernels update their states in place), and two Linears of a few
# columns of one input (too narrow for the int4 tiles) one narrow f32 kernel
# call (rewrite_narrow) with a result per Linear; a narrow weight shared by
# two matmuls keeps its layout and its MatmulOps. The kernels of the specs
# build and verify. Shapes the kernels do not take are refused with a
# message.

import torch
from buddy.compiler import linear_attention as la
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph.operation import (
    CallExternalOp,
    CausalConv1dOp,
    GatedDeltaRuleOp,
    MatmulOp,
)
from buddy.compiler.graph.transform import (
    eliminate_matmul_transpose_reshape,
    eliminate_transpose,
    k3_w4,
)
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions as inductor_decomp

T, HK, HV, D, C = 4, 2, 4, 32, 256  # rows, key / value heads, head size


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_w = torch.nn.Parameter(torch.randn(4, HK * D * 2 + HV * D))
        self.in_a = torch.nn.Linear(C, HV, bias=False)  # decay input
        self.in_b = torch.nn.Linear(C, HV, bias=False)  # beta input
        self.norm_w = torch.nn.Parameter(torch.ones(D))
        self.shared = torch.nn.Parameter(torch.randn(C, 33))

    def forward(self, x, qkv, conv_state, state, z, n_valid):
        mixed, conv_state = la.causal_conv1d(
            qkv, conv_state, self.conv_w, n_valid, 1
        )
        q, k, v = torch.split(mixed, [HK * D, HK * D, HV * D], dim=-1)
        g = -torch.nn.functional.softplus(self.in_a(x))
        beta = torch.sigmoid(self.in_b(x))
        o, state = la.gated_delta_rule(
            q, k, v, g, beta, state, z, self.norm_w, 1e-6
        )
        shared = x @ self.shared + qkv @ self.shared
        return o, conv_state, state, shared


torch.manual_seed(0)
inputs = (
    torch.randn(T, C),
    torch.randn(T, HK * D * 2 + HV * D),
    torch.zeros(1, 1, 3, HK * D * 2 + HV * D),
    torch.zeros(1, HV, D, D),
    torch.randn(T, HV * D),
    torch.tensor([T]),
)
compiler = DynamoCompiler(
    primary_registry=tosa.ops_registry,
    aot_autograd_decomposition=inductor_decomp,
)
with torch.no_grad():
    (graph,) = compiler.importer(Block().eval(), *inputs)
graph.perform([eliminate_transpose, eliminate_matmul_transpose_reshape])


def count(cls):
    return sum(isinstance(n, cls) for n in graph.body)


print(
    "before:",
    f"conv {count(CausalConv1dOp)} gdr {count(GatedDeltaRuleOp)}",
    f"matmuls {count(MatmulOp)}",
)
# CHECK: before: conv 1 gdr 1 matmuls 4
specs = k3_w4.k3_w4_rewrite(graph, T, None, 4)
calls = sorted(
    n.call_func_name.split("_m")[0]
    for n in graph.body
    if isinstance(n, CallExternalOp)
)
print(
    "after:",
    f"conv {count(CausalConv1dOp)} gdr {count(GatedDeltaRuleOp)}",
    f"matmuls {count(MatmulOp)} calls {calls}",
)
# CHECK-NEXT: after: conv 0 gdr 0 matmuls 2 calls ['k3_conv', 'k3_gdr', 'k3_narrow']
print("kinds:", sorted(s["kind"] for s in specs))
# CHECK-NEXT: kinds: ['conv', 'gdr', 'narrow']
written = {
    n.call_func_name.split("_m")[0]: n.written_args
    for n in graph.body
    if isinstance(n, CallExternalOp)
}
print("written:", written["k3_conv"], written["k3_gdr"], written["k3_narrow"])
# CHECK-NEXT: written: [1] [5] []
k3_w4.gen_kernels(specs)
print("kernels verify: True")
# CHECK-NEXT: kernels verify: True


# Shapes the kernels do not take: a message, not an assertion in a kernel.
class BadConv(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(4, 48))

    def forward(self, x, state, n_valid):
        return la.causal_conv1d(x, state, self.w, n_valid, 1)


compiler = DynamoCompiler(
    primary_registry=tosa.ops_registry,
    aot_autograd_decomposition=inductor_decomp,
)
with torch.no_grad():
    (bad,) = compiler.importer(
        BadConv().eval(),
        torch.randn(T, 48),
        torch.zeros(1, 1, 3, 48),
        torch.tensor([T]),
    )
try:
    k3_w4.k3_w4_rewrite(bad, T, None, 4)
except RuntimeError as e:
    print("refused:", e)
# CHECK-NEXT: refused: k3_w4: causal_conv1d: needs channels a multiple of 32


# A gate of one column for all value heads (PyTorch would broadcast it; the
# kernel reads g[t, h]): refused.
class BadGate(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_w = torch.nn.Parameter(torch.ones(D))

    def forward(self, q, k, v, g, beta, state, z):
        return la.gated_delta_rule(
            q, k, v, g, beta, state, z, self.norm_w, 1e-6
        )


compiler = DynamoCompiler(
    primary_registry=tosa.ops_registry,
    aot_autograd_decomposition=inductor_decomp,
)
with torch.no_grad():
    (bad,) = compiler.importer(
        BadGate().eval(),
        torch.randn(T, HK * D),
        torch.randn(T, HK * D),
        torch.randn(T, HV * D),
        torch.randn(T, 1),
        torch.rand(T, 1),
        torch.zeros(1, HV, D, D),
        torch.randn(T, HV * D),
    )
try:
    k3_w4.k3_w4_rewrite(bad, T, None, 4)
except RuntimeError as e:
    print("refused:", str(e).split(";")[0])
# CHECK-NEXT: refused: k3_w4: gated_delta_rule: needs Dk and Dv multiples of 32, q / k [T, Hk * Dk], v / z [T, Hv * Dv], g / beta [T, Hv], norm_w [Dv], Hv a multiple of Hk

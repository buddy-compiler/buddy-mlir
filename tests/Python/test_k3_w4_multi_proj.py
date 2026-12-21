# RUN: %PYTHON %s 2>&1 | FileCheck %s
#
# Generalized sibling projection fusion in k3_w4.py:
#  - 2-way sibling linears sharing one RMSNormed input (e.g. hybrid GDN
#    in_proj_qkv + in_proj_z) fuse into a single "multi" kernel with fused
#    RMSNorm and shared int8 activation quantization, while leaving unaligned
#    siblings (N % NB != 0) untouched.
#  - 4-way sibling linears (e.g. Q + K + V + Q-gate) fuse into one "multi"
#    kernel.
#  - SwiGLU (silu(x @ Wg) * (x @ Wu)) still fuses into a "glu" kernel rather
#    than "multi".

import torch
import torch.nn as nn
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph.transform import (
    eliminate_transpose,
    k3_w4,
    simply_fuse,
)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return (
            x
            * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
            * self.weight
        )


class _TwoWayWithUnaligned(nn.Module):
    """2 aligned siblings (N=256, N=128) + 1 unaligned sibling (N=16)."""

    def __init__(self, k=128):
        super().__init__()
        self.norm = _RMSNorm(k)
        self.proj_a = nn.Linear(k, 256, bias=False)
        self.proj_b = nn.Linear(k, 128, bias=False)
        self.proj_small = nn.Linear(k, 16, bias=False)

    def forward(self, x):
        h = self.norm(x)
        return self.proj_a(h), self.proj_b(h), self.proj_small(h)


class _FourWaySibling(nn.Module):
    """4 aligned siblings (e.g. Q, K, V, Q-gate) sharing one input."""

    def __init__(self, k=128):
        super().__init__()
        self.norm = _RMSNorm(k)
        self.p0 = nn.Linear(k, 256, bias=False)
        self.p1 = nn.Linear(k, 128, bias=False)
        self.p2 = nn.Linear(k, 128, bias=False)
        self.p3 = nn.Linear(k, 256, bias=False)

    def forward(self, x):
        h = self.norm(x)
        return self.p0(h), self.p1(h), self.p2(h), self.p3(h)


class _SwiGLU(nn.Module):
    def __init__(self, k=128, inter=256):
        super().__init__()
        self.norm = _RMSNorm(k)
        self.gate = nn.Linear(k, inter, bias=False)
        self.up = nn.Linear(k, inter, bias=False)

    def forward(self, x):
        h = self.norm(x)
        return torch.nn.functional.silu(self.gate(h)) * self.up(h)


def _rewrite(mod, m=1):
    torch.manual_seed(0)
    x = torch.randn(1, m, 128)
    compiler = DynamoCompiler()
    with torch.no_grad():
        graphs = compiler.importer(mod, x)
    g = graphs[0]
    g.perform([simply_fuse, eliminate_transpose])
    specs = k3_w4.k3_w4_rewrite(g, m=m, pos_input="", threads=4)
    return specs


# 1) 2-way sibling fusion + RMSNorm + unaligned sibling skipped by multi
specs2 = _rewrite(_TwoWayWithUnaligned(), m=1)
multi2 = [s for s in specs2 if s["kind"] == "multi"]
assert len(multi2) == 1, specs2
assert multi2[0]["ns"] == [256, 128], multi2[0]
assert multi2[0].get("norm_eps") is not None, multi2[0]
mlir2 = str(k3_w4.gen_kernels(multi2))
assert multi2[0]["name"] in mlir2
# CHECK: two-way multi: k3_q4_multi_m1_k128_n256_128_rms
print(f"two-way multi: {multi2[0]['name']}")

# 2) 4-way sibling fusion + RMSNorm + MLIR codegen
specs4 = _rewrite(_FourWaySibling(), m=1)
multi4 = [s for s in specs4 if s["kind"] == "multi"]
assert len(multi4) == 1, specs4
assert multi4[0]["ns"] == [256, 128, 128, 256], multi4[0]
assert multi4[0].get("norm_eps") is not None, multi4[0]
mlir4 = str(k3_w4.gen_kernels(multi4))
assert multi4[0]["name"] in mlir4
# CHECK: four-way multi: k3_q4_multi_m1_k128_n256_128_128_256_rms
print(f"four-way multi: {multi4[0]['name']}")

# 3) SwiGLU still lowers to "glu", not "multi"
specs_glu = _rewrite(_SwiGLU(), m=1)
glu = [s for s in specs_glu if s["kind"] == "glu"]
multi_in_glu = [s for s in specs_glu if s["kind"] == "multi"]
assert len(glu) == 1 and len(multi_in_glu) == 0, specs_glu
# CHECK: swiglu preserved: k3_q4_glu_m1_k128_n256_rms
print(f"swiglu preserved: {glu[0]['name']}")

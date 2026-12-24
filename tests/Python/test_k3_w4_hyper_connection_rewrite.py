# RUN: %PYTHON %s 2>&1 | FileCheck %s
#
# k3_w4_rewrite on a traced hyper-connection residual (frontend/Python/
# hyper_connection.py): group_rms_norm, hc_mix_inject and hc_post become
# one kernel call each (rewrite_hyper_connections), and an hc_post whose
# result feeds a group_rms_norm becomes one call computing both
# (fuse_hcpost_grms, two results), unless the two group the values
# differently or the norm's weight is computed from the hc_post result. The
# kernels of the specs build and verify. Shapes the kernels do not take are
# refused with a message.

import torch
from buddy.compiler import hyper_connection as hc
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph.operation import (
    CallExternalOp,
    GroupRMSNormOp,
    HCMixInjectOp,
    HCPostOp,
)
from buddy.compiler.graph.transform import k3_w4
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions as inductor_decomp

T, G, H = 4, 4, 64  # rows, streams, values per stream


class Block(torch.nn.Module):
    """One residual step: mix the streams into the layer input, a stand-in
    layer, write its output back into the streams, and the norm of the next
    step."""

    def __init__(self):
        super().__init__()
        self.norm_w = torch.nn.Parameter(torch.ones(G * H))
        self.up_w = torch.nn.Parameter(torch.randn(G * H, G * H) * 0.05)
        self.winj = torch.nn.Parameter(torch.randn(G, G * H) * 0.05)
        self.next_w = torch.nn.Parameter(torch.ones(G * H))

    def forward(self, hyper):
        normed = hc.group_rms_norm(hyper, self.norm_w, 1e-6, G)
        up = normed @ self.up_w
        mixed, inject = hc.hc_mix_inject(up, normed, self.winj, G)
        y = torch.tanh(mixed)  # the layer
        hyper = hc.hc_post(hyper, y, inject)
        return hyper, hc.group_rms_norm(hyper, self.next_w, 1e-6, G)


def compiler():
    return DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=inductor_decomp,
    )


torch.manual_seed(0)
with torch.no_grad():
    (graph,) = compiler().importer(Block().eval(), torch.randn(T, G * H))


def count(cls):
    return sum(isinstance(n, cls) for n in graph.body)


print(
    "before:",
    f"grms {count(GroupRMSNormOp)} mix {count(HCMixInjectOp)}",
    f"post {count(HCPostOp)}",
)
# CHECK: before: grms 2 mix 1 post 1
specs = k3_w4.k3_w4_rewrite(graph, T, None, 4)
calls = sorted(
    n.call_func_name.split("_m")[0]
    for n in graph.body
    if isinstance(n, CallExternalOp)
)
print(
    "after:",
    f"grms {count(GroupRMSNormOp)} mix {count(HCMixInjectOp)}",
    f"post {count(HCPostOp)} calls {calls}",
)
# The first norm, the mix, and hc_post fused with the next norm; the int4
# kernel of the up projection.
# CHECK-NEXT: after: grms 0 mix 0 post 0 calls ['k3_grms', 'k3_hcmix', 'k3_hcpg', 'k3_q4_plain']
k3_w4.gen_kernels(specs)
print("kernels verify: True")
# CHECK-NEXT: kernels verify: True


class Narrow(torch.nn.Module):
    """Groups of 48 values: not a multiple of 32."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(G * 48))

    def forward(self, x):
        return hc.group_rms_norm(x, self.w, 1e-6, G)


with torch.no_grad():
    (bad,) = compiler().importer(Narrow().eval(), torch.randn(T, G * 48))
try:
    k3_w4.k3_w4_rewrite(bad, T, None, 4)
except RuntimeError as e:
    print("refused:", str(e).split(",")[0])
# CHECK-NEXT: refused: k3_w4: GroupRMSNormOp: needs G groups of H values


def rewritten_calls(module, *inputs):
    with torch.no_grad():
        (g,) = compiler().importer(module.eval(), *inputs)
    k3_w4.k3_w4_rewrite(g, T, None, 4)
    return sorted(
        n.call_func_name.split("_m")[0]
        for n in g.body
        if isinstance(n, CallExternalOp)
    )


class OtherGroups(torch.nn.Module):
    """hc_post of 2 groups of 64, then a norm of 4 groups of 32."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(128))

    def forward(self, hyper, y, inject):
        post = hc.hc_post(hyper, y, inject)
        return hc.group_rms_norm(post, self.w, 1e-6, 4)


print(
    "other groups:",
    rewritten_calls(
        OtherGroups(),
        torch.randn(T, 128),
        torch.randn(T, 64),
        torch.randn(T, 2),
    ),
)
# CHECK-NEXT: other groups: ['k3_grms', 'k3_hcpost']


class WeightFromPost(torch.nn.Module):
    """The norm's weight computed from the hc_post result."""

    def forward(self, hyper, y, inject):
        post = hc.hc_post(hyper, y, inject)
        return hc.group_rms_norm(post, post.mean(dim=0), 1e-6, G)


print(
    "weight from post:",
    rewritten_calls(
        WeightFromPost(),
        torch.randn(T, G * H),
        torch.randn(T, H),
        torch.randn(T, G),
    ),
)
# CHECK-NEXT: weight from post: ['k3_grms', 'k3_hcpost']

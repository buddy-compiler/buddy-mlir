# RUN: %PYTHON %s buddy-opt %openmp_runtime_dir 2>&1 | FileCheck %s
#
# The hyper-connection and convolution kernels of graph/transform/k3_w4.py
# (frontend/Python/hyper_connection.py: group_rms_norm, hc_mix,
# hc_mix_inject, hc_post, causal_conv1d; hc_post fused with the group
# RMSNorm of its result), lowered with the "kernels"
# pipeline of compile_pipeline.py and run on the host against their PyTorch
# references, for one decode row and blocks of prefill rows (hc_mix: a row
# per work item from 4 rows per thread on); the convolution updates its
# state in place and keeps it at the last valid row.

import ctypes
import os
import platform
import subprocess
import sys

import numpy
import torch
from buddy.compiler import hyper_connection as hc
from buddy.compiler.graph.transform import k3_w4
from buddy_mlir import ir
from buddy_mlir.execution_engine import ExecutionEngine
from buddy_mlir.runtime import (
    get_ranked_memref_descriptor,
    make_nd_memref_descriptor,
    ranked_memref_to_numpy,
)

sys.path.insert(
    0, os.path.join(os.environ["BUDDY_SRC_ROOT"], "tools", "buddy-codegen")
)
import compile_pipeline  # noqa: E402

BUDDY_OPT, OMP_DIR = sys.argv[1], sys.argv[2]
THREADS = 4


def jit(specs):
    stages = compile_pipeline.build_stages("kernels", THREADS, "", "w4g32")
    passes = next(args for tool, args in stages if tool == "buddy-opt")
    llvm = subprocess.run(
        [BUDDY_OPT, *passes],
        input=k3_w4.gen_kernels(specs),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    with ir.Context():
        return ExecutionEngine(
            ir.Module.parse(llvm),
            opt_level=2,
            shared_libs=[os.path.join(OMP_DIR, "libomp.so")],
            enable_pic=platform.machine().lower() == "riscv64",
        )


def run(spec, ranks, *arrays):
    """The kernel's results (their ranks `ranks`) for `arrays`."""
    ee = jit([spec])
    fields = [
        (f"r{i}", make_nd_memref_descriptor(r, ctypes.c_float))
        for i, r in enumerate(ranks)
    ]
    res = type("Res", (ctypes.Structure,), {"_fields_": fields})()
    args = [
        ctypes.pointer(ctypes.pointer(get_ranked_memref_descriptor(a)))
        for a in arrays
    ]
    if len(ranks) == 1:
        res = res.r0
    ee.invoke(spec["name"], ctypes.pointer(ctypes.pointer(res)), *args)
    if len(ranks) == 1:
        return [ranked_memref_to_numpy([res])]
    return [
        ranked_memref_to_numpy([getattr(res, f"r{i}")])
        for i in range(len(ranks))
    ]


def close(a, b):
    return bool(
        numpy.abs(a - b.numpy()).max() < 1e-4 * max(1, float(b.abs().max()))
    )


torch.manual_seed(0)
G, H = 4, 256
for m in (1, 8, 32):
    x = torch.randn(m, G * H)
    w = torch.randn(G * H)
    (y,) = run(
        k3_w4.grms_spec(m, G, H, 1e-6, THREADS), [2], x.numpy(), w.numpy()
    )
    print(f"m {m}: group_rms_norm", close(y, hc.group_rms_norm(x, w, 1e-6, G)))

    up, nx = torch.randn(m, G * H), torch.randn(m, G * H)
    winj = torch.randn(G, G * H) * 0.05
    (mixed,) = run(
        k3_w4.hcmix_spec(m, G, H, False, THREADS), [2], up.numpy(), nx.numpy()
    )
    print(f"m {m}: hc_mix", close(mixed, hc.hc_mix(up, nx, G)))
    mixed, inj = run(
        k3_w4.hcmix_spec(m, G, H, True, THREADS),
        [2, 2],
        up.numpy(),
        nx.numpy(),
        winj.numpy(),
    )
    want_m, want_i = hc.hc_mix_inject(up, nx, winj, G)
    print(f"m {m}: hc_mix_inject", close(mixed, want_m) and close(inj, want_i))

    hyper, yv, injv = (
        torch.randn(m, G * H),
        torch.randn(m, H),
        torch.randn(m, G),
    )
    (out,) = run(
        k3_w4.hcpost_spec(m, G, H, THREADS),
        [2],
        hyper.numpy(),
        yv.numpy(),
        injv.numpy(),
    )
    print(f"m {m}: hc_post", close(out, hc.hc_post(hyper, yv, injv)))
    out2, nrm = run(
        k3_w4.hcpg_spec(m, G, H, 1e-6, THREADS),
        [2, 2],
        hyper.numpy(),
        yv.numpy(),
        injv.numpy(),
        w.numpy(),
    )
    want = hc.hc_post(hyper, yv, injv)
    print(
        f"m {m}: hc_post + group_rms_norm",
        close(out2, want),
        close(nrm, hc.group_rms_norm(want, w, 1e-6, G)),
    )

    for taps, d in ((4, 1), (4, 3)):
        span, c = (taps - 1) * d, 256
        xc, wc = torch.randn(m, c), torch.randn(taps, c)
        st = torch.randn(1, 1, span, c)
        nvalid = torch.tensor([max(1, m - 2)])
        want_o, want_s = hc.causal_conv1d(xc, st, wc, nvalid, d)
        state = st.numpy().copy()
        o, _ = run(
            k3_w4.conv_spec(m, c, taps, d, span, THREADS),
            [2, 4],
            xc.numpy(),
            state,
            wc.numpy(),
            nvalid.numpy(),
        )
        print(
            f"m {m}: causal_conv1d k{taps} d{d}",
            close(o, want_o),
            "state in place",
            close(state, want_s),
        )
# CHECK: m 1: group_rms_norm True
# CHECK-NEXT: m 1: hc_mix True
# CHECK-NEXT: m 1: hc_mix_inject True
# CHECK-NEXT: m 1: hc_post True
# CHECK-NEXT: m 1: hc_post + group_rms_norm True True
# CHECK-NEXT: m 1: causal_conv1d k4 d1 True state in place True
# CHECK-NEXT: m 1: causal_conv1d k4 d3 True state in place True
# CHECK-NEXT: m 8: group_rms_norm True
# CHECK-NEXT: m 8: hc_mix True
# CHECK-NEXT: m 8: hc_mix_inject True
# CHECK-NEXT: m 8: hc_post True
# CHECK-NEXT: m 8: hc_post + group_rms_norm True True
# CHECK-NEXT: m 8: causal_conv1d k4 d1 True state in place True
# CHECK-NEXT: m 8: causal_conv1d k4 d3 True state in place True
# CHECK-NEXT: m 32: group_rms_norm True
# CHECK-NEXT: m 32: hc_mix True
# CHECK-NEXT: m 32: hc_mix_inject True
# CHECK-NEXT: m 32: hc_post True
# CHECK-NEXT: m 32: hc_post + group_rms_norm True True
# CHECK-NEXT: m 32: causal_conv1d k4 d1 True state in place True
# CHECK-NEXT: m 32: causal_conv1d k4 d3 True state in place True

# RUN: %PYTHON %s buddy-opt %openmp_runtime_dir 2>&1 | FileCheck %s
#
# The gated delta rule kernel of graph/transform/k3_w4.py (linear attention,
# buddy::gated_delta_rule of frontend/Python/linear_attention.py), lowered
# with the "kernels" pipeline of compile_pipeline.py and run on the host
# against the PyTorch recurrence: one decode row and a prefill chunk, with
# the grouped value heads of Qwen4-35B-A3B (16 key heads, 32 value heads,
# 128 x 128 states), with the gated RMSNorm of each head's output; the
# state is updated in place, and a padding row (g = 0, beta = 0) leaves it
# unchanged.

import ctypes
import os
import platform
import subprocess
import sys

import numpy
import torch
from buddy.compiler.graph.transform import k3_w4
from buddy.compiler.linear_attention import gated_delta_rule_reference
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


def ptr(x):
    return ctypes.pointer(ctypes.pointer(x))


class Result(ctypes.Structure):
    _fields_ = [
        ("o", make_nd_memref_descriptor(2, ctypes.c_float)),
        ("state", make_nd_memref_descriptor(4, ctypes.c_float)),
    ]


torch.manual_seed(0)
for m, hk, hv in ((1, 16, 32), (8, 16, 32), (5, 2, 2)):
    dk = dv = 128
    spec = k3_w4.gdr_spec(m, hk, hv, dk, dv, THREADS, 1e-6)
    ee = jit([spec])
    q, k = torch.randn(m, hk * dk), torch.randn(m, hk * dk)
    v = torch.randn(m, hv * dv)
    g = -torch.rand(m, hv) * 2
    beta = torch.rand(m, hv)
    g[-1], beta[-1] = 0, 0  # a padding row
    s0 = torch.randn(1, hv, dk, dv) * 0.1
    z, norm_w = torch.randn(m, hv * dv), torch.randn(dv)
    want_o, want_s = gated_delta_rule_reference(
        q, k, v, g, beta, s0, z, norm_w, 1e-6
    )
    _, s_before_pad = gated_delta_rule_reference(
        q[:-1], k[:-1], v[:-1], g[:-1], beta[:-1], s0
    )
    state = s0.numpy().copy()
    arrays = [x.numpy().copy() for x in (q, k, v, g, beta)] + [state]
    arrays += [z.numpy().copy(), norm_w.numpy().copy()]
    res = Result()
    ee.invoke(
        spec["name"],
        ptr(res),
        *[ptr(get_ranked_memref_descriptor(a)) for a in arrays],
    )
    o = ranked_memref_to_numpy([res.o])
    scale = float(want_o.abs().max())
    print(
        f"{spec['name']}: output ok "
        f"{numpy.abs(o - want_o.numpy()).max() < 1e-5 * max(scale, 1)}, "
        f"state in place ok {numpy.abs(state - want_s.numpy()).max() < 1e-5}, "
        f"padding row keeps the state "
        f"{torch.allclose(want_s, s_before_pad, atol=1e-6)}"
    )
# CHECK: k3_gdr_m1_hk16_hv32_dk128_dv128_e1em06: output ok True, state in place ok True, padding row keeps the state True
# CHECK: k3_gdr_m8_hk16_hv32_dk128_dv128_e1em06: output ok True, state in place ok True, padding row keeps the state True
# CHECK: k3_gdr_m5_hk2_hv2_dk128_dv128_e1em06: output ok True, state in place ok True, padding row keeps the state True

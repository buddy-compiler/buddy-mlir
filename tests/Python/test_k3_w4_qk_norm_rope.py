# RUN: %PYTHON %s buddy-opt %openmp_runtime_dir 2>&1 | FileCheck %s
#
# The q / k norm and partial RoPE kernel of graph/transform/k3_w4.py
# (buddy::qk_norm_rope of frontend/Python/cache_attention.py: Qwen4-MoE's
# gated attention), lowered with the "kernels" pipeline of
# compile_pipeline.py and run on the host against the PyTorch op: one
# decode row and a prefill chunk, Qwen4-35B-A3B's heads (16 query / gate
# heads, 2 key heads of 256, RoPE on the first 64 values).

import ctypes
import os
import platform
import subprocess
import sys

import numpy
import torch
from buddy.compiler.cache_attention import qk_norm_rope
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


def ptr(x):
    return ctypes.pointer(ctypes.pointer(x))


class Result(ctypes.Structure):
    _fields_ = [
        (name, make_nd_memref_descriptor(2, ctypes.c_float))
        for name in ("q", "gate", "k")
    ]


torch.manual_seed(0)
HQ, HKV, D, ROT, EPS = 16, 2, 256, 64, 1e-6
for m in (1, 8):
    spec = k3_w4.qknr_spec(m, HQ, HKV, D, ROT, EPS, THREADS)
    ee = jit([spec])
    qg = torch.randn(m, HQ * 2 * D) * 3
    k = torch.randn(m, HKV * D) * 3
    qn, kn = 1 + 0.1 * torch.randn(D), 1 + 0.1 * torch.randn(D)
    pos = torch.arange(100, 100 + m, dtype=torch.float32)
    inv = 1.0 / (1e7 ** (torch.arange(0, ROT, 2, dtype=torch.float32) / ROT))
    freqs = pos.view(-1, 1) * inv.view(1, -1)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos(), emb.sin()
    want = qk_norm_rope(qg, k, qn, kn, cos, sin, EPS)
    arrays = [t.numpy().copy() for t in (qg, k, qn, kn, cos, sin)]
    res = Result()
    ee.invoke(
        spec["name"],
        ptr(res),
        *[ptr(get_ranked_memref_descriptor(a)) for a in arrays],
    )
    ok = []
    for name, w in zip(("q", "gate", "k"), want):
        got = ranked_memref_to_numpy([getattr(res, name)])
        ok.append(numpy.abs(got - w.numpy()).max() < 1e-5)
    print(f"{spec['name']}: q {ok[0]} gate {ok[1]} k {ok[2]}")
# CHECK: k3_qknr_m1_hq16_hkv2_d256_r64_e1em06: q True gate True k True
# CHECK: k3_qknr_m8_hq16_hkv2_d256_r64_e1em06: q True gate True k True

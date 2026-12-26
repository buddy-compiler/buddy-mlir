# RUN: %PYTHON %s buddy-opt %openmp_runtime_dir 2>&1 | FileCheck %s
#
# The MoE kernel of graph/transform/k3_w4.py on the matrix engine (moe_spec
# ime: the experts in the IME layout of pack_moe_ime, row blocks of 8 per
# smt.vmadot), lowered with the "kernels" pipeline of compile_pipeline.py
# and run on the host with its IME step emulated (scalar arithmetic, the
# f16 products rounded): one decode row and blocks of prefill rows (experts
# of no row, of fewer and of more rows than a block), with a gated shared
# expert and with the fused RMSNorm, against the numpy reference of
# test_k3_w4_moe.py (with the IME's f16 sums: within 1e-2 of the largest
# output).

import ctypes
import os
import platform
import subprocess
import sys

import numpy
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
THREADS = 3
rng = numpy.random.default_rng(0)


def jit(specs, emulate_ime=False):
    """The kernels of `specs`, lowered like compile_pipeline.py does."""
    stages = compile_pipeline.build_stages("kernels", THREADS, "", "w4g32")
    passes = next(args for tool, args in stages if tool == "buddy-opt")
    llvm = subprocess.run(
        [BUDDY_OPT, *passes],
        input=k3_w4.gen_kernels(specs, emulate_ime=emulate_ime),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    with ir.Context():
        module = ir.Module.parse(llvm)
        return ExecutionEngine(
            module,
            opt_level=2,
            shared_libs=[os.path.join(OMP_DIR, "libomp.so")],
            enable_pic=platform.machine().lower() == "riscv64",
        )


def ptr(x):
    return ctypes.pointer(ctypes.pointer(x))


def call(ee, name, n_results, ranks, *arrays):
    descs = [make_nd_memref_descriptor(r, ctypes.c_float) for r in ranks]
    if n_results == 1:
        res = descs[0]()
    else:

        class Results(ctypes.Structure):
            _fields_ = [(f"r{i}", d) for i, d in enumerate(descs)]

        res = Results()
    args = [ptr(get_ranked_memref_descriptor(a)) for a in arrays]
    ee.invoke(name, ptr(res), *args)
    if n_results == 1:
        return [ranked_memref_to_numpy([res])]
    return [
        ranked_memref_to_numpy([getattr(res, f"r{i}")])
        for i in range(n_results)
    ]


def report(label, got, want, exact):
    """Largest error relative to the largest output."""
    err = numpy.abs(got - want).max() / numpy.abs(want).max()
    print(f"{label}: {got.shape} error {'ok' if err < exact else err}")


def quantize_x(x):
    """The kernels' activation quantization: int8 per 32-element group."""
    m, k = x.shape
    g = x.reshape(m, k // 32, 32).astype(numpy.float32)
    mx = numpy.abs(g).max(axis=2, keepdims=True)
    inv = numpy.where(
        mx > 0, numpy.float32(127) / numpy.where(mx > 0, mx, 1), 0
    )
    q = numpy.clip(numpy.rint(g * inv), -127, 127)
    return (q * (mx / numpy.float32(127))).reshape(m, k)


def int4(w):
    return k3_w4.dequantize_q4(*k3_w4.quantize_q4(w)).astype(numpy.float64)


def silu(v):
    return v / (1 + numpy.exp(-v))


# ── MoE blocks ──────────────────────────────────────────────────────────────


def route(x, wr, topk):
    """HF Qwen3-MoE routing: softmax of x Wr, the topk largest, normalized."""
    logits = x.astype(numpy.float64) @ wr
    p = numpy.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    idx = numpy.argsort(-p, axis=1, kind="stable")[:, :topk]
    w = numpy.take_along_axis(p, idx, axis=1)
    return idx, w / w.sum(axis=1, keepdims=True)


def ref_moe(x, idx, w, gate_up, down):
    """The experts with the kernel's arithmetic: x and the intermediate
    quantized per group, the weights int4."""
    inter = down.shape[2]
    xq = quantize_x(x).astype(numpy.float64)
    y = numpy.zeros(x.shape)
    for r in range(x.shape[0]):
        for j in range(idx.shape[1]):
            e = idx[r, j]
            g = xq[r] @ int4(gate_up[e, :inter].T)
            u = xq[r] @ int4(gate_up[e, inter:].T)
            h = quantize_x((silu(g) * u)[None].astype(numpy.float32))[0]
            y[r] += w[r, j] * (h.astype(numpy.float64) @ int4(down[e].T))
    return y


HID, INTER, EXPERTS, TOPK = 256, 128, 16, 3
gate_up = (rng.standard_normal((EXPERTS + 1, 2 * INTER, HID)) * 0.1).astype(
    numpy.float32
)
down = (rng.standard_normal((EXPERTS + 1, HID, INTER)) * 0.1).astype(
    numpy.float32
)
wr = rng.standard_normal((HID, EXPERTS)).astype(numpy.float32)
s_gate = (rng.standard_normal(HID) * 0.2).astype(numpy.float32)
nw = (1 + 0.1 * rng.standard_normal(HID)).astype(numpy.float32)
EPS = 1e-6


def rmsnorm(x, nw, eps):
    x = x.astype(numpy.float64)
    rinv = 1 / numpy.sqrt((x * x).mean(axis=1, keepdims=True) + eps)
    return (x * rinv * nw).astype(numpy.float32)


for shared in (False, True):
    e = EXPERTS + 1 if shared else EXPERTS
    gu_ime, dn_ime = k3_w4.pack_moe_ime(gate_up[:e], down[:e])
    for m, fused in (
        (1, False),
        (8, False),
        (32, False),
        (64, False),
        (1, True),
        (32, True),
    ):
        spec = k3_w4.moe_spec(
            m, HID, INTER, EXPERTS, TOPK, THREADS, shared=shared, ime=True
        )
        extra = [s_gate] if shared else []
        if fused:
            spec = dict(spec, name=spec["name"] + "_rms", norm_eps=EPS)
            extra.append(nw)
        ee = jit([spec], emulate_ime=True)
        x = (3 * rng.standard_normal((m, HID))).astype(numpy.float32)
        (y,) = call(ee, spec["name"], 1, [2], x, wr, gu_ime, dn_ime, *extra)
        xr = rmsnorm(x, nw, EPS) if fused else x
        idx, w = route(xr, wr, TOPK)
        if shared:
            sw = 1 / (1 + numpy.exp(-(xr.astype(numpy.float64) @ s_gate)))
            idx = numpy.concatenate((idx, numpy.full((m, 1), EXPERTS)), axis=1)
            w = numpy.concatenate((w, sw[:, None]), axis=1)
        want = ref_moe(xr, idx, w, gate_up, down)
        label = f"moe ime m{m}{' shared' if shared else ''}{' rms' if fused else ''}"
        report(label, y, want, 1e-2)
# CHECK: moe ime m1: (1, 256) error ok
# CHECK-NEXT: moe ime m8: (8, 256) error ok
# CHECK-NEXT: moe ime m32: (32, 256) error ok
# CHECK-NEXT: moe ime m64: (64, 256) error ok
# CHECK-NEXT: moe ime m1 rms: (1, 256) error ok
# CHECK-NEXT: moe ime m32 rms: (32, 256) error ok
# CHECK-NEXT: moe ime m1 shared: (1, 256) error ok
# CHECK-NEXT: moe ime m8 shared: (8, 256) error ok
# CHECK-NEXT: moe ime m32 shared: (32, 256) error ok
# CHECK-NEXT: moe ime m64 shared: (64, 256) error ok
# CHECK-NEXT: moe ime m1 shared rms: (1, 256) error ok
# CHECK-NEXT: moe ime m32 shared rms: (32, 256) error ok

# RUN: %PYTHON %s buddy-opt %openmp_runtime_dir 2>&1 | FileCheck %s
#
# The causal convolution kernel of graph/transform/k3_w4.py (_conv_fn:
# buddy::causal_conv1d of frontend/Python/linear_attention.py, in front of
# the gated delta rule), lowered with the "kernels" pipeline of
# compile_pipeline.py and run on the host against its PyTorch reference, for
# one decode row and blocks of prefill rows, with dilations 1 and 3: the
# kernel updates its state in place and keeps it at the last valid row
# (n_valid, so that the padding rows of a chunk do not enter it), an n_valid
# past the rows counting as all of them.

import ctypes
import os
import platform
import subprocess
import sys

import numpy
import torch
from buddy.compiler import linear_attention as la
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
for m in (1, 8, 32):
    for taps, d in ((4, 1), (4, 3)):
        span, c = (taps - 1) * d, 256
        xc, wc = torch.randn(m, c), torch.randn(taps, c)
        st = torch.randn(1, 1, span, c)
        nvalid = torch.tensor([max(1, m - 2)])
        want_o, want_s = la.causal_conv1d(xc, st, wc, nvalid, d)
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
# CHECK: m 1: causal_conv1d k4 d1 True state in place True
# CHECK-NEXT: m 1: causal_conv1d k4 d3 True state in place True
# CHECK-NEXT: m 8: causal_conv1d k4 d1 True state in place True
# CHECK-NEXT: m 8: causal_conv1d k4 d3 True state in place True
# CHECK-NEXT: m 32: causal_conv1d k4 d1 True state in place True
# CHECK-NEXT: m 32: causal_conv1d k4 d3 True state in place True

# n_valid past the rows (or negative) is clamped to [0, m]: the state is that
# of n_valid = m (resp. 0), and nothing past the rows is read.
m, taps, d, c = 8, 4, 1, 256
span = (taps - 1) * d
xc, wc = torch.randn(m, c), torch.randn(taps, c)
st = torch.randn(1, 1, span, c)
for given, clamped in ((m + 5, m), (-3, 0)):
    want_o, want_s = la.causal_conv1d(xc, st, wc, torch.tensor([clamped]), d)
    state = st.numpy().copy()
    o, _ = run(
        k3_w4.conv_spec(m, c, taps, d, span, THREADS),
        [2, 4],
        xc.numpy(),
        state,
        wc.numpy(),
        numpy.array([given], dtype=numpy.int64),
    )
    print(
        f"n_valid {given}: as {clamped}",
        close(o, want_o),
        close(state, want_s),
    )
# CHECK-NEXT: n_valid 13: as 8 True True
# CHECK-NEXT: n_valid -3: as 0 True True

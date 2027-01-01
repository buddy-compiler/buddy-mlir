# RUN: %PYTHON %s buddy-opt %openmp_runtime_dir 2>&1 | FileCheck %s
#
# The narrow f32 Linear kernel of graph/transform/k3_w4.py (rewrite_narrow:
# the decay and gate inputs of Qwen4-MoE's linear-attention layers), lowered
# with the "kernels" pipeline of compile_pipeline.py and run on the host
# against numpy: two weights of one input (decode: K split over the
# threads; prefill: blocks of rows), and a weight whose columns do not fill
# a vector (only its n columns are written).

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


rng = numpy.random.default_rng(0)
for m, k, ns in ((1, 2048, [32, 32]), (64, 2048, [32, 32]), (5, 256, [40])):
    spec = k3_w4.narrow_spec(m, k, ns, THREADS)
    ee = jit([spec])
    x = rng.standard_normal((m, k), dtype=numpy.float32)
    ws = [rng.standard_normal((k, n), dtype=numpy.float32) for n in ns]
    packed = numpy.concatenate(
        [numpy.pad(w, ((0, 0), (0, -n % k3_w4.HC_VW))) for w, n in zip(ws, ns)],
        axis=1,
    ).astype(numpy.float32)

    class Result(ctypes.Structure):
        _fields_ = [
            (f"y{i}", make_nd_memref_descriptor(2, ctypes.c_float))
            for i in range(len(ns))
        ]

    res = Result()
    ee.invoke(
        spec["name"],
        ptr(res),
        ptr(get_ranked_memref_descriptor(x)),
        ptr(get_ranked_memref_descriptor(packed)),
    )
    ok = []
    for i, w in enumerate(ws):
        y = ranked_memref_to_numpy([getattr(res, f"y{i}")])
        want = x.astype(numpy.float64) @ w.astype(numpy.float64)
        ok.append(y.shape == want.shape and numpy.abs(y - want).max() < 1e-3)
    print(f"{spec['name']}: split {k3_w4._narrow_split(spec)} ok {all(ok)}")
# CHECK: k3_narrow_m1_k2048_n32_32: split (1, 4) ok True
# CHECK: k3_narrow_m64_k2048_n32_32: split (8, 1) ok True
# CHECK: k3_narrow_m5_k256_n40: split (5, 4) ok True

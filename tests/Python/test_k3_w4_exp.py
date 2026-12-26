# RUN: %PYTHON %s buddy-opt %openmp_runtime_dir 2>&1 | FileCheck %s
#
# The vector exp of the k3_w4 kernels (sigmoid, SiLU, softmax) rounds
# x * log2(e) to the nearest integer, ties to even, with two f32 additions
# of 1.5 * 2^23 instead of math.roundeven. Its results are those of the
# math.roundeven version bit for bit, on the ties (x * log2(e) exactly
# k + 0.5 after its f32 rounding), on signed zeros, at the clamp (|x| = 87)
# and beyond, and on random inputs; and they are exp(x) within 1e-6
# (relative; 4.4e-7 at most here).

import ctypes
import os
import platform
import subprocess
import sys

import numpy

# Import buddy/MLIR first to avoid LLVM option conflicts.
from buddy.compiler.graph.transform import k3_w4
from buddy_mlir import ir
from buddy_mlir.dialects import arith, func, math, memref, scf, vector
from buddy_mlir.execution_engine import ExecutionEngine
from buddy_mlir.runtime import get_ranked_memref_descriptor

sys.path.insert(
    0, os.path.join(os.environ["BUDDY_SRC_ROOT"], "tools", "buddy-codegen")
)
import compile_pipeline  # noqa: E402

BUDDY_OPT, OMP_DIR = sys.argv[1], sys.argv[2]
LANES = 32
L2E = 1.4426950408889634


def exp_roundeven(fn, ty, x, lanes):
    """k3_w4._exp as it was, with math.roundeven."""
    vf, vi = k3_w4._vec(lanes, ty.f32), k3_w4._vec(lanes, ty.i32)
    xd = arith.MinimumFOp(
        arith.MaximumFOp(x, fn.const(vf, -87.0)).result, fn.const(vf, 87.0)
    ).result
    nf = math.RoundEvenOp(k3_w4._mulf(xd, fn.const(vf, L2E))).result
    r = k3_w4._fma(nf, fn.const(vf, -0.6931471805599453), xd)
    coeffs = [1.0 / 720, 1.0 / 120, 1.0 / 24, 1.0 / 6, 0.5, 1.0, 1.0]
    p = fn.const(vf, coeffs[0])
    for c in coeffs[1:]:
        p = k3_w4._fma(p, r, fn.const(vf, c))
    n = arith.FPToSIOp(vi, nf).result
    bits = arith.ShLIOp(
        k3_w4._addi(n, fn.const(vi, 127)), fn.const(vi, 23)
    ).result
    return k3_w4._mulf(p, arith.BitcastOp(vf, bits).result)


def build():
    """exp_new / exp_old (in, out): out[i] = exp(in[i]), LANES at a time."""
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        ty = k3_w4._Types()
        vf = k3_w4._vec(LANES, ty.f32)
        with ir.InsertionPoint(module.body):
            for name, exp in (
                ("exp_new", k3_w4._exp),
                ("exp_old", exp_roundeven),
            ):
                fn = k3_w4._Fn(name, [ty.row, ty.row], [])
                with ir.InsertionPoint(fn.entry):
                    src, dst = fn.args
                    n = memref.DimOp(src, fn.idx(0)).result
                    loop = scf.ForOp(fn.idx(0), n, fn.idx(LANES))
                    with ir.InsertionPoint(loop.body):
                        i = loop.induction_variable
                        x = vector.LoadOp(vf, src, [i]).result
                        vector.StoreOp(exp(fn, ty, x, LANES), dst, [i])
                        scf.YieldOp([])
                    func.ReturnOp([])
        text = str(module)
    stages = compile_pipeline.build_stages("kernels", 1, "", "w4g32")
    passes = next(args for tool, args in stages if tool == "buddy-opt")
    llvm = subprocess.run(
        [BUDDY_OPT, *passes],
        input=text,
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


def run(ee, name, x):
    y = numpy.zeros_like(x)
    ee.invoke(
        name,
        *[
            ctypes.pointer(ctypes.pointer(get_ranked_memref_descriptor(a)))
            for a in (x, y)
        ],
    )
    return y


# Ties: x whose f32 product with log2(e) is exactly k + 0.5 (searched among
# the f32 neighbours of (k + 0.5) / log2(e)).
f32 = numpy.float32
ties = []
for k in range(-126, 125):
    near = f32((k + 0.5) / L2E).view(numpy.int32) + numpy.arange(-64, 65)
    c = near.astype(numpy.int32).view(f32)
    hit = c[c * f32(L2E) == f32(k + 0.5)]
    if hit.size:
        ties.append(hit[0])
rng = numpy.random.default_rng(0)
special = [0.0, -0.0, 1e-30, -1e-30, 87.0, -87.0, 87.5, -87.5, 100.0, -100.0]
x = numpy.concatenate(
    [
        numpy.array(ties, f32),
        numpy.array(special, f32),
        rng.uniform(-90, 90, 1 << 16).astype(f32),
        rng.uniform(-1, 1, 1 << 14).astype(f32),
    ]
)
x = numpy.concatenate([x, numpy.zeros(-len(x) % LANES, f32)])

ee = build()
new, old = run(ee, "exp_new", x), run(ee, "exp_old", x)
print("ties:", len(ties))
print(
    "bit for bit:",
    numpy.array_equal(new.view(numpy.uint32), old.view(numpy.uint32)),
)
inside = numpy.abs(x) <= 87
rel = numpy.abs(new[inside] / numpy.exp(x[inside].astype(numpy.float64)) - 1)
print("exp within 1e-6:", bool(rel.max() < 1e-6))
# CHECK: ties: {{[1-9][0-9]+}}
# CHECK-NEXT: bit for bit: True
# CHECK-NEXT: exp within 1e-6: True

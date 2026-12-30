# RUN: %PYTHON %s buddy-opt %openmp_runtime_dir 2>&1 | FileCheck %s

"""Compare few-row kernels to their one-row kernels and NumPy references."""

import ctypes
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
from buddy.compiler.graph.transform import k3_w4
from buddy_mlir import ir
from buddy_mlir.execution_engine import ExecutionEngine
from buddy_mlir.runtime import (
    get_ranked_memref_descriptor,
    make_nd_memref_descriptor,
    ranked_memref_to_numpy,
)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/buddy-codegen"))
import compile_pipeline  # noqa: E402


def jit(specs, buddy_opt, omp_dir):
    stages = compile_pipeline.build_stages("kernels", 8, "", "w4g32")
    passes = next(args for tool, args in stages if tool == "buddy-opt")
    lowered = subprocess.run(
        [buddy_opt, *passes],
        input=k3_w4.gen_kernels(specs, emulate_ime=True),
        capture_output=True,
        text=True,
    )
    if lowered.returncode:
        raise RuntimeError(lowered.stderr)
    with ir.Context():
        return ExecutionEngine(
            ir.Module.parse(lowered.stdout),
            opt_level=2,
            shared_libs=[str(Path(omp_dir) / "libomp.so")],
            enable_pic=platform.machine().lower() == "riscv64",
        )


def call(engine, spec, *arrays):
    descriptor = make_nd_memref_descriptor(2, ctypes.c_float)
    names = [f"result{i}" for i in range(len(spec.get("ns", [None])))]
    if len(names) == 1:
        out = descriptor()
        result = [out]
    else:

        class Results(ctypes.Structure):
            _fields_ = [(name, descriptor) for name in names]

        out = Results()
        result = [getattr(out, name) for name in names]
    args = [
        ctypes.pointer(ctypes.pointer(get_ranked_memref_descriptor(array)))
        for array in arrays
    ]
    engine.invoke(spec["name"], ctypes.pointer(ctypes.pointer(out)), *args)
    return tuple(ranked_memref_to_numpy([desc]) for desc in result)


def quantized_activation(x):
    groups = x.reshape(len(x), -1, k3_w4.G)
    peak = np.abs(groups).max(axis=2, keepdims=True)
    scales = peak / np.float32(127)
    inv = np.divide(
        np.float32(127),
        peak,
        out=np.zeros_like(peak),
        where=peak != 0,
    )
    values = np.clip(np.rint(groups * inv), -127, 127)
    return (values * scales).reshape(x.shape)


def int4_matrix(weights):
    return k3_w4.dequantize_q4(*k3_w4.quantize_q4(weights))


def assert_matches(label, got, reference, one_row=None):
    err = np.abs(got - reference).max() / np.abs(reference).max()
    if one_row is None:
        print(f"{label}: relative error {err:.6g}", flush=True)
        assert np.isfinite(err) and err < 1e-2, (label, err)
        return
    same = got.tobytes() == one_row.tobytes()
    print(f"{label}: relative error {err:.6g}, identical {same}", flush=True)
    assert np.isfinite(err) and err < 1e-2, (label, err)
    if not same:
        actual, baseline = got.view(np.uint32), one_row.view(np.uint32)
        r, c = np.argwhere(actual != baseline)[0]
        raise AssertionError((label, r, c, got[r, c], one_row[r, c]))


def check_moe(buddy_opt, omp_dir, production):
    rng = np.random.default_rng(506)
    k, inter, experts, topk = (
        (2048, 512, 256, 8) if production else (256, 64, 32, 3)
    )
    widths = (2, 3, 4, 8)
    wr = rng.uniform(-0.0001, 0.0001, (k, experts)).astype(np.float32)
    np.fill_diagonal(wr, 1.0)
    wr_bytes = k3_w4.bf16_bytes(wr)
    wr_ref = (wr_bytes.view("<u2").astype(np.uint32) << 16).view(np.float32)
    wr_ref = wr_ref.reshape(wr.shape).astype(np.float64)
    shared_gate = rng.uniform(-0.02, 0.02, k).astype(np.float32)
    gate = np.zeros(
        (experts + 1, k3_w4.packed_bytes(k, 2 * inter)), dtype=np.int8
    )
    down = np.zeros((experts + 1, k3_w4.packed_bytes(inter, k)), dtype=np.int8)
    gate_ref, down_ref = {}, {}
    # Even the disjoint pattern uses just max(widths) * topk routed experts.
    # Use separate weights at every active expert and at the shared expert.
    for expert in [*range(max(widths) * topk), experts]:
        gu = rng.uniform(-0.035, 0.035, (k, 2 * inter)).astype(np.float32)
        dn = rng.uniform(-0.035, 0.035, (inter, k)).astype(np.float32)
        packed = k3_w4.pack_moe_ime(gu.T[None], dn.T[None])
        gate[expert], down[expert] = packed
        gate_ref[expert], down_ref[expert] = int4_matrix(gu), int4_matrix(dn)

    for threads in (6, 8) if production else (3,):
        specs = [
            k3_w4.moe_spec(
                m,
                k,
                inter,
                experts,
                topk,
                threads,
                shared=True,
                ime=True,
                few=m > 1,
            )
            for m in (1, *widths)
        ]
        for spec in specs:
            spec.update(router_bf16=True, name=spec["name"] + "_rb")
        engine = jit(specs, buddy_opt, omp_dir)
        weights = (wr_bytes, gate.ravel(), down.ravel(), shared_gate)
        for width, spec in zip(widths, specs[1:]):
            for pattern, advance in (
                ("same", 0),
                ("disjoint", topk),
                ("partial", topk // 2),
            ):
                chosen = np.arange(width)[:, None] * advance + np.arange(topk)
                x = rng.uniform(-0.06, 0.06, (width, k)).astype(np.float32)
                x[np.arange(width)[:, None], chosen] = rng.uniform(
                    0.7, 1.4, chosen.shape
                )
                logits = x.astype(np.float64) @ wr_ref
                selected = np.argsort(-logits, axis=1, kind="stable")[:, :topk]
                assert np.array_equal(np.sort(selected, axis=1), chosen)
                exp = np.exp(np.take_along_axis(logits, selected, axis=1))
                coefficients = exp / exp.sum(axis=1, keepdims=True)
                shared = 1 / (1 + np.exp(-(x.astype(np.float64) @ shared_gate)))
                quantized = quantized_activation(x)
                reference = np.zeros(x.shape, dtype=np.float64)
                for r, row in enumerate(selected):
                    for expert, coeff in zip(
                        [*row, experts], [*coefficients[r], shared[r]]
                    ):
                        g, u = np.split(quantized[r] @ gate_ref[expert], 2)
                        h = (g / (1 + np.exp(-g)) * u).astype(np.float32)
                        reference[r] += coeff * (
                            quantized_activation(h[None])[0] @ down_ref[expert]
                        )
                (got,) = call(engine, spec, x, *weights)
                baseline = np.vstack(
                    [
                        call(engine, specs[0], row[None], *weights)[0]
                        for row in x
                    ]
                )
                assert_matches(
                    f"MoE W={width} {pattern} threads={threads}",
                    got,
                    reference,
                    baseline,
                )


def check_dense(buddy_opt, omp_dir, production):
    rng = np.random.default_rng(606)
    if production:
        configurations = (
            ("qkvz", 2048, [8192, 4096], False, False, False),
            ("out", 4096, [2048], False, False, False),
            ("head", 2048, [2048], False, False, False),
            ("low_rank", 8192, [256], False, False, False),
        )
    else:
        configurations = (
            ("qkvz", 128, [256, 128], True, True, False),
            ("out", 4096, [2048], False, False, True),
            ("head", 128, [2048], False, False, False),
            ("low_rank", 128, [128], True, True, True),
        )
    for label, k, ns, bias, norm, residual in configurations:
        kind = "plain" if len(ns) == 1 else "multi"
        threads = 8
        eps = 1e-6
        specs = [
            k3_w4.kernel_spec(kind, m, k, ns, bias, threads, few=m > 1)
            for m in (1, 2, 3, 4)
        ]
        for spec in specs:
            if norm:
                spec.update(norm_eps=eps, name=spec["name"] + "_rms")
            if residual:
                spec.update(residual=True, name=spec["name"] + "_res")
        engine = jit(specs, buddy_opt, omp_dir)
        w = rng.uniform(-0.05, 0.05, (k, sum(ns))).astype(np.float32)
        packed = k3_w4.pack_q4(w)
        w_ref = int4_matrix(w)
        b = rng.uniform(-0.1, 0.1, sum(ns)).astype(np.float32)
        nw = rng.uniform(0.9, 1.1, k).astype(np.float32)
        for spec in specs[1:]:
            m = spec["m"]
            x = rng.uniform(-1.0, 1.0, (m, k)).astype(np.float32)
            res = rng.uniform(-0.1, 0.1, (m, ns[0])).astype(np.float32)
            extra = ([b] if bias else []) + ([nw] if norm else [])
            arr = x.astype(np.float64)
            if norm:
                arr *= nw / np.sqrt(
                    (arr * arr).mean(axis=1, keepdims=True) + eps
                )
            reference = quantized_activation(arr.astype(np.float32)) @ w_ref
            if bias:
                reference += b
            if residual:
                reference += res
            baseline = [
                call(
                    engine,
                    specs[0],
                    x[r : r + 1],
                    packed,
                    *extra,
                    *([res[r : r + 1]] if residual else []),
                )
                for r in range(m)
            ]
            got = call(
                engine, spec, x, packed, *extra, *([res] if residual else [])
            )
            col = 0
            for group, width in enumerate(ns):
                assert_matches(
                    f"dense RVV {label} W={m} output={group}",
                    got[group],
                    reference[:, col : col + width],
                    np.vstack([outputs[group] for outputs in baseline]),
                )
                col += width


if __name__ == "__main__":
    try:
        k3_w4.kernel_spec("plain", 3, 128, [128], False, 8, ime=True, few=True)
    except ValueError as error:
        assert "require RVV" in str(error)
    else:
        raise AssertionError("accepted few-row IME dense kernel")
    modes = sys.argv[3:]
    if not modes or "--production-moe" in modes:
        check_moe(sys.argv[1], sys.argv[2], bool(modes))
        print("few-row MoE checks passed")
    if not modes or "--production-dense" in modes:
        check_dense(sys.argv[1], sys.argv[2], bool(modes))
        print("few-row dense checks passed")
# CHECK: few-row MoE checks passed
# CHECK: few-row dense checks passed

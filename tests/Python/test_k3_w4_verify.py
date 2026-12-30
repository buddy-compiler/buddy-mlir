# RUN: %PYTHON %s buddy-opt %openmp_runtime_dir 2>&1 | FileCheck %s

"""Check that verification and prefix commit match sequential decode."""

import ctypes
import sys

import numpy as np
from buddy.compiler.graph.transform import k3_w4
from buddy_mlir.runtime import (
    get_ranked_memref_descriptor,
    make_nd_memref_descriptor,
    ranked_memref_to_numpy,
)
from test_k3_w4_few_rows import jit

THREADS = 8
EPS = 1e-6
WIDTHS = (2, 3, 4)


def invoke(engine, spec, ranks, *arrays):
    def ptr(value):
        return ctypes.pointer(ctypes.pointer(value))

    args = [ptr(get_ranked_memref_descriptor(a)) for a in arrays]
    descs = [make_nd_memref_descriptor(rank, ctypes.c_float) for rank in ranks]
    if not descs:
        engine.invoke(spec["name"], *args)
        return ()
    if len(ranks) == 1:
        result = descs[0]()
        outputs = [result]
    else:
        fields = [(f"r{i}", desc) for i, desc in enumerate(descs)]
        result = type("Results", (ctypes.Structure,), {"_fields_": fields})()
        outputs = [getattr(result, name) for name, _ in fields]
    engine.invoke(spec["name"], ptr(result), *args)
    return tuple(ranked_memref_to_numpy([out]) for out in outputs)


def identical(label, got, want):
    assert got.shape == want.shape, (label, got.shape, want.shape)
    assert got.dtype == want.dtype == np.float32, label
    if got.tobytes() != want.tobytes():
        a, b = got.view(np.uint32), want.view(np.uint32)
        pos = tuple(np.argwhere(a != b)[0])
        raise AssertionError(f"{label} at {pos}: {a[pos]:08x} != {b[pos]:08x}")


def rand(rng, *shape):
    return rng.standard_normal(shape, dtype=np.float32)


def check_gdr(rng, buddy_opt, omp_dir):
    shape = (16, 32, 128, 128)
    hk, hv, dk, dv = shape
    stock = k3_w4.gdr_spec(1, *shape, THREADS, EPS)
    keep = [
        k3_w4.gdr_spec(m, *shape, THREADS, EPS, keep_state=True) for m in WIDTHS
    ]
    commit = k3_w4.gdr_commit_spec(3, *shape, THREADS)
    engine = jit([stock, *keep, commit], buddy_opt, omp_dir)
    q, k = (rand(rng, 4, hk * dk) for _ in range(2))
    v, z = (rand(rng, 4, hv * dv) for _ in range(2))
    g = -rng.random((4, hv), dtype=np.float32)
    beta = rng.random((4, hv), dtype=np.float32)
    norm = rand(rng, dv)
    initial = rand(rng, 1, hv, dk, dv) * np.float32(0.1)
    initial.ravel()[::13] = -0.0
    state = initial.copy()
    prefix = [initial]
    baseline = []
    for i in range(4):
        row = slice(i, i + 1)
        out, _ = invoke(
            engine,
            stock,
            (2, 4),
            q[row],
            k[row],
            v[row],
            g[row],
            beta[row],
            state,
            z[row],
            norm,
        )
        baseline.append(out)
        prefix.append(state.copy())
    for rows, spec in zip(WIDTHS, keep):
        state = initial.copy()
        (out,) = invoke(
            engine,
            spec,
            (2,),
            q[:rows],
            k[:rows],
            v[:rows],
            g[:rows],
            beta[:rows],
            state,
            z[:rows],
            norm,
        )
        identical(spec["name"], out, np.vstack(baseline[:rows]))
        identical(f"{spec['name']} state", state, initial)
    print("GDR keep m=2,3,4: identical")

    for n in (-1, 0, 1, 2, 3, 4):
        valid = min(3, max(0, n))
        state = initial.copy()
        inputs = [array[:3].copy() for array in (k, v, g, beta)]
        for array in inputs:
            array[valid:] = np.nan
        invoke(engine, commit, (), *inputs, state, np.array([n], np.int64))
        identical(f"GDR commit n={n}", state, prefix[valid])
    print("GDR commit n=0,1,2,3 and clamping: identical")


def check_conv(rng, buddy_opt, omp_dir):
    c, taps = 8192, 4
    for dilation in (1, 3):
        span = (taps - 1) * dilation
        stock = k3_w4.conv_spec(1, c, taps, dilation, span, THREADS)
        keep = [
            k3_w4.conv_spec(
                m, c, taps, dilation, span, THREADS, keep_state=True
            )
            for m in WIDTHS
        ]
        engine = jit([stock, *keep], buddy_opt, omp_dir)
        x, weight = rand(rng, 4, c), rand(rng, taps, c)
        initial = rand(rng, 1, 1, span, c)
        state = initial.copy()
        valid = np.array([1], np.int64)
        baseline = []
        for i in range(4):
            out, _ = invoke(
                engine, stock, (2, 4), x[i : i + 1], state, weight, valid
            )
            baseline.append(out)
        for rows, spec in zip(WIDTHS, keep):
            state = initial.copy()
            (out,) = invoke(engine, spec, (2,), x[:rows], state, weight)
            identical(spec["name"], out, np.vstack(baseline[:rows]))
            identical(f"{spec['name']} state", state, initial)
        print(f"convolution d={dilation} m=2,3,4: identical")


def check_attention(rng, buddy_opt, omp_dir):
    h, kv, dim, ctx = 16, 2, 256, 256
    specs = [
        {
            "name": f"attn_{m}",
            "kind": "attn",
            "m": m,
            "heads": h,
            "kv_heads": kv,
            "dim": dim,
            "ctx": ctx,
            "threads": THREADS,
            "scale": dim**-0.5,
        }
        for m in (1, *WIDTHS)
    ]
    engine = jit(specs, buddy_opt, omp_dir)
    q, k, v = (rand(rng, 4, width * dim) for width in (h, kv, kv))
    inv = np.zeros(dim // 2, np.float32)
    initial = (rand(rng, 1, kv, ctx, dim), rand(rng, 1, kv, ctx, dim))
    ranks = (2, 3, 4, 4)
    for rows, spec in zip(WIDTHS, specs[1:]):
        for start in (0, 5, 13, 15, 16, 100, ctx - rows):
            cache = tuple(a.copy() for a in initial)
            for a in cache:
                a[:, :, start:] = np.nan
            baseline_cache = tuple(a.copy() for a in cache)
            pos = np.arange(start, start + rows, dtype=np.int64)
            got = invoke(
                engine,
                spec,
                ranks,
                q[:rows],
                k[:rows],
                v[:rows],
                *cache,
                pos,
                inv,
            )
            baseline = []
            for i in range(rows):
                row = slice(i, i + 1)
                baseline.append(
                    invoke(
                        engine,
                        specs[0],
                        ranks,
                        q[row],
                        k[row],
                        v[row],
                        *baseline_cache,
                        pos[row],
                        inv,
                    )
                )
            label = f"attention m={rows} start={start}"
            identical(
                f"{label} out", got[0], np.vstack([a[0] for a in baseline])
            )
            identical(
                f"{label} lse",
                got[1],
                np.concatenate([a[1] for a in baseline], 2),
            )
            for i, (actual, reference) in enumerate(
                zip(got[2:], baseline_cache)
            ):
                identical(f"{label} cache {i}", actual, reference)
                identical(f"{label} in-place cache {i}", cache[i], reference)
            assert np.isfinite(got[0]).all(), label
        print(f"attention m={rows}: identical at seven positions")


def check_stateless(rng, buddy_opt, omp_dir):
    m, g, h = 3, 4, 2048
    x, residual = rand(rng, m, g * h), rand(rng, m, g * h)
    y, inj = rand(rng, m, h), rand(rng, m, g)
    options = (g, h)
    cases = [
        (
            k3_w4.grms_spec,
            (*options, EPS, THREADS),
            (x,),
            (rand(rng, g * h),),
            1,
        ),
        (k3_w4.hcmix_spec, (*options, False, THREADS), (x, residual), (), 1),
        (
            k3_w4.hcmix_spec,
            (*options, True, THREADS),
            (x, residual),
            (rand(rng, g, g * h),),
            2,
        ),
        (k3_w4.hcpost_spec, (*options, THREADS), (x, y, inj), (), 1),
        (
            k3_w4.hcpg_spec,
            (*options, EPS, THREADS),
            (x, y, inj),
            (rand(rng, g * h),),
            2,
        ),
        (
            k3_w4.narrow_spec,
            (h, [32, 32], THREADS),
            (y,),
            (rand(rng, h, 64),),
            2,
        ),
    ]
    for make, config, rows, weights, count in cases:
        specs = [make(width, *config) for width in (1, m)]
        engine = jit(specs, buddy_opt, omp_dir)
        compare_rows(engine, specs, count, rows, weights)

    specs = [
        k3_w4.qknr_spec(width, 16, 2, 256, 64, EPS, THREADS) for width in (1, m)
    ]
    engine = jit(specs, buddy_opt, omp_dir)
    qg, k = rand(rng, m, 8192), rand(rng, m, 512)
    qw, kw = rand(rng, 256), rand(rng, 256)
    phase = rand(rng, m, 64)
    cos, sin = np.cos(phase), np.sin(phase)
    got = invoke(engine, specs[1], (2, 2, 2), qg, k, qw, kw, cos, sin)
    baseline = [
        invoke(engine, specs[0], (2, 2, 2), *args[:2], qw, kw, *args[2:])
        for args in zip(*(np.split(a, m) for a in (qg, k, cos, sin)))
    ]
    for i, (actual, reference) in enumerate(zip(got, zip(*baseline))):
        identical(f"qknr output {i}", actual, np.vstack(reference))
    print("grms hcmix hcmix_inj hcpost hcpg qknr narrow m=3: identical")


def compare_rows(engine, specs, count, rows, weights):
    ranks = (2,) * count
    got = invoke(engine, specs[1], ranks, *rows, *weights)
    baseline = [
        invoke(engine, specs[0], ranks, *inputs, *weights)
        for inputs in zip(*(np.split(a, len(a)) for a in rows))
    ]
    for i, (actual, reference) in enumerate(zip(got, zip(*baseline))):
        identical(
            f"{specs[1]['name']} output {i}", actual, np.vstack(reference)
        )


def check_remaining_dense(rng, buddy_opt, omp_dir):
    # These three projection shapes occur in the production graph and were
    # not among the four dense shapes checked by tasks 006 and 009.
    for kind, k, ns in (
        ("plain", 256, [8192]),
        ("multi", 2048, [8192, 2048]),
        ("multi", 2048, [8192, 512, 512]),
    ):
        packed = k3_w4.pack_q4(rand(rng, k, sum(ns)) * np.float32(0.05))
        x = rand(rng, 3, k)
        specs = [
            k3_w4.kernel_spec(kind, m, k, ns, False, THREADS, few=m > 1)
            for m in (1, 3)
        ]
        engine = jit(specs, buddy_opt, omp_dir)
        compare_rows(engine, specs, len(ns), (x,), (packed,))
        print(f"{specs[1]['name']}: identical")


if __name__ == "__main__":
    rng = np.random.default_rng(1010)
    for check in (
        check_gdr,
        check_conv,
        check_attention,
        check_stateless,
        check_remaining_dense,
    ):
        check(rng, *sys.argv[1:3])

# CHECK: GDR keep m=2,3,4: identical
# CHECK: GDR commit n=0,1,2,3 and clamping: identical
# CHECK: convolution d=1 m=2,3,4: identical
# CHECK: convolution d=3 m=2,3,4: identical
# CHECK: attention m=2: identical at seven positions
# CHECK: attention m=3: identical at seven positions
# CHECK: attention m=4: identical at seven positions
# CHECK: grms hcmix hcmix_inj hcpost hcpg qknr narrow m=3: identical
# CHECK: k3_q4_plain_m3_k256_n8192{{.*}}: identical
# CHECK: k3_q4_multi_m3_k2048_n8192_2048{{.*}}: identical
# CHECK: k3_q4_multi_m3_k2048_n8192_512_512{{.*}}: identical

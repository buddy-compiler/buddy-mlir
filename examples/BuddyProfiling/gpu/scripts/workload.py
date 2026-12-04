#!/usr/bin/env python3
"""Experiment A workload: fp16 GEMMs (cuBLAS via torch.matmul, Triton) and an MLP block.

Phases (each one is wrapped in an NVTX range, a torch.profiler.record_function range and,
when Proton is active, a proton.scope, all with the same name):

  gemm_cublas_<shape>        torch.matmul -> cuBLAS
  gemm_triton_<shape>        Triton GEMM, tuned tile (128x256x64, 8 warps, 3 stages)
  gemm_triton_small_<shape>  Triton GEMM, deliberately poor tile (32x32x32, 1 stage)
  mlp_unfused                x@W1 -> +b1 -> tanh-GELU written op by op -> @W2 -> +b2 -> +x
  mlp_torch_ops              addmm (bias in cuBLASLt epilogue) -> F.gelu(tanh) -> addmm -> +x
  mlp_triton_fused           Triton GEMM with bias+GELU epilogue -> Triton GEMM with bias+residual
  mlp_compiled               torch.compile(mlp_unfused) (Inductor fuses the elementwise chain)
  tiny_add_x200              200 tiny in-place adds (launch-bound; shows profiler CPU overhead)

The Triton GEMM is adapted from the official Triton tutorial 03 "Matrix Multiplication"
(python/tutorials/03-matrix-multiplication.py in triton-lang/triton, MIT license,
https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html):
grouped ("super-grouped") program ordering, fp32 accumulator, fused epilogue. The Proton
launch-metadata hook follows tutorial 09 (persistent matmul).

Run standalone (used under nsys / ncu):  python workload.py --iters 10
"""

import argparse
import contextlib
import json
import math
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

# --------------------------------------------------------------------------------------
# Annotation helper: NVTX + record_function (+ Proton scope when enabled)
# --------------------------------------------------------------------------------------
PROTON = None  # set to the triton.profiler module by prof_proton.py


@contextlib.contextmanager
def phase(name):
    torch.cuda.nvtx.range_push(name)
    try:
        with torch.profiler.record_function(name):
            if PROTON is not None:
                with PROTON.scope(name):
                    yield
            else:
                yield
    finally:
        torch.cuda.nvtx.range_pop()


# --------------------------------------------------------------------------------------
# Triton GEMM (adapted from tutorial 03) with optional bias / GELU / residual epilogue
# --------------------------------------------------------------------------------------
def _mm_launch_metadata(grid, kernel, args):
    """Proton launch-metadata hook: kernel label + FLOP and byte counts per launch."""
    M, N, K = args["M"], args["N"], args["K"]
    extra = M * N * 2 if args.get("HAS_RESIDUAL", False) else 0
    return {
        "name": f"{kernel.name} [M={M},N={N},K={K}]",
        "flops16": 2.0 * M * N * K,
        "bytes": 2 * (M * K + K * N + M * N) + extra,
    }


@triton.jit
def _gelu_tanh(x):
    # 0.5*x*(1+tanh(u)) == x*sigmoid(2u),  u = sqrt(2/pi)*(x + 0.044715 x^3)
    u = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    return x * tl.sigmoid(2.0 * u)


@triton.jit
def _mm_tile(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    res_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ACT_GELU: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    # ---- program-id -> tile mapping with L2-friendly grouping (tutorial 03) ----
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (
        offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
    )
    b_ptrs = b_ptr + (
        offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # ---- fused epilogue (all in registers, no extra HBM round trip) ----
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_cn, mask=offs_cn < N, other=0.0).to(
            tl.float32
        )
        acc += bias[None, :]
    if ACT_GELU:
        acc = _gelu_tanh(acc)
    if HAS_RESIDUAL:
        r = tl.load(
            res_ptr
            + stride_cm * offs_cm[:, None]
            + stride_cn * offs_cn[None, :],
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        acc += r
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    tl.store(c_ptrs, acc.to(tl.float16), mask=c_mask)


# Three thin entry points so that every tool (CUPTI, nsys, ncu, Proton) sees distinct kernel
# names instead of one "matmul_kernel" for all configurations.
@triton.jit(launch_metadata=_mm_launch_metadata)
def matmul_kernel_tuned(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    res_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ACT_GELU: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    _mm_tile(
        a_ptr,
        b_ptr,
        c_ptr,
        bias_ptr,
        res_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        GROUP_M,
        HAS_BIAS,
        ACT_GELU,
        HAS_RESIDUAL,
    )


@triton.jit(launch_metadata=_mm_launch_metadata)
def matmul_kernel_smalltile(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    res_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ACT_GELU: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    _mm_tile(
        a_ptr,
        b_ptr,
        c_ptr,
        bias_ptr,
        res_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        GROUP_M,
        HAS_BIAS,
        ACT_GELU,
        HAS_RESIDUAL,
    )


@triton.jit(launch_metadata=_mm_launch_metadata)
def matmul_bias_act_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    res_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ACT_GELU: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    _mm_tile(
        a_ptr,
        b_ptr,
        c_ptr,
        bias_ptr,
        res_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        GROUP_M,
        HAS_BIAS,
        ACT_GELU,
        HAS_RESIDUAL,
    )


# Tile configurations. TUNED is the first fp16 CUDA config of tutorial 03's autotune list
# (fits the 164 KB shared memory of A100/A800); SMALL is deliberately poor.
TUNED = {
    "BLOCK_M": 128,
    "BLOCK_N": 256,
    "BLOCK_K": 64,
    "GROUP_M": 8,
    "num_warps": 8,
    "num_stages": 3,
}
SMALL = {
    "BLOCK_M": 32,
    "BLOCK_N": 32,
    "BLOCK_K": 32,
    "GROUP_M": 1,
    "num_warps": 4,
    "num_stages": 1,
}


def triton_mm(
    a, b, bias=None, residual=None, gelu=False, cfg=TUNED, kernel=None
):
    assert a.shape[1] == b.shape[0] and a.is_contiguous()
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    if kernel is None:
        kernel = (
            matmul_bias_act_kernel
            if (bias is not None or gelu or residual is not None)
            else matmul_kernel_tuned
        )
    meta = dict(cfg)
    grid = (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    kernel[grid](
        a,
        b,
        c,
        bias if bias is not None else c,
        residual if residual is not None else c,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        HAS_BIAS=bias is not None,
        ACT_GELU=gelu,
        HAS_RESIDUAL=residual is not None,
        **meta,
    )
    return c


# --------------------------------------------------------------------------------------
# MLP block variants: T tokens, d model dim, f hidden dim
# --------------------------------------------------------------------------------------
def mlp_unfused(x, w1, b1, w2, b2):
    h = torch.matmul(x, w1)  # GEMM 1 (cuBLAS)
    h = h + b1  # bias        (elementwise kernel)
    inner = h + 0.044715 * torch.pow(h, 3)  # pow, mul, add
    inner = inner * math.sqrt(2.0 / math.pi)  # mul
    g = 0.5 * h * (1.0 + torch.tanh(inner))  # tanh, add, mul, mul
    y = torch.matmul(g, w2)  # GEMM 2 (cuBLAS)
    y = y + b2  # bias
    return y + x  # residual


def mlp_torch_ops(x, w1, b1, w2, b2):
    h = torch.addmm(b1, x, w1)  # bias fused in cuBLASLt epilogue
    g = F.gelu(h, approximate="tanh")  # one elementwise kernel
    return torch.addmm(b2, g, w2) + x


def mlp_triton_fused(x, w1, b1, w2, b2):
    g = triton_mm(x, w1, bias=b1, gelu=True)
    return triton_mm(g, w2, bias=b2, residual=x)


GEMM_SHAPES = [(4096, 4096, 4096), (2048, 2048, 2048), (128, 8192, 8192)]
MLP_SHAPE = {"T": 4096, "d": 2048, "f": 8192}


def shape_tag(M, N, K):
    return f"{M}x{N}x{K}"


def build(compile_mlp=True, seed=0):
    """Return an ordered list of (phase_name, callable, flops, bytes)."""
    torch.manual_seed(seed)
    dev = "cuda"
    phases = []
    for M, N, K in GEMM_SHAPES:
        a = torch.randn(M, K, device=dev, dtype=torch.float16)
        b = torch.randn(K, N, device=dev, dtype=torch.float16)
        fl, by = 2.0 * M * N * K, 2 * (M * K + K * N + M * N)
        tag = shape_tag(M, N, K)
        phases.append(
            (f"gemm_cublas_{tag}", lambda a=a, b=b: torch.matmul(a, b), fl, by)
        )
        phases.append(
            (f"gemm_triton_{tag}", lambda a=a, b=b: triton_mm(a, b), fl, by)
        )
        if (M, N, K) == (4096, 4096, 4096):
            phases.append(
                (
                    f"gemm_triton_small_{tag}",
                    lambda a=a, b=b: triton_mm(
                        a, b, cfg=SMALL, kernel=matmul_kernel_smalltile
                    ),
                    fl,
                    by,
                )
            )
    T, d, f = MLP_SHAPE["T"], MLP_SHAPE["d"], MLP_SHAPE["f"]
    x = torch.randn(T, d, device=dev, dtype=torch.float16)
    w1 = torch.randn(d, f, device=dev, dtype=torch.float16) / math.sqrt(d)
    b1 = torch.randn(f, device=dev, dtype=torch.float16) * 0.1
    w2 = torch.randn(f, d, device=dev, dtype=torch.float16) / math.sqrt(f)
    b2 = torch.randn(d, device=dev, dtype=torch.float16) * 0.1
    mfl = 2.0 * T * d * f * 2
    args = (x, w1, b1, w2, b2)
    phases.append(("mlp_unfused", lambda: mlp_unfused(*args), mfl, 0))
    phases.append(("mlp_torch_ops", lambda: mlp_torch_ops(*args), mfl, 0))
    phases.append(("mlp_triton_fused", lambda: mlp_triton_fused(*args), mfl, 0))
    if compile_mlp:
        cmlp = torch.compile(mlp_unfused)
        phases.append(("mlp_compiled", lambda: cmlp(*args), mfl, 0))
    # launch-bound phase: 200 tiny in-place adds (~2 us kernels) -> exposes per-launch
    # CPU overhead of each profiler, which the GPU-bound phases above hide
    t = torch.zeros(4096, device=dev, dtype=torch.float32)

    def tiny_ops(t=t):
        for _ in range(200):
            t.add_(1.0)

    phases.append(("tiny_add_x200", tiny_ops, 0, 0))
    return phases, args


def check_correctness(args):
    """Numerical sanity check of Triton kernels against eager PyTorch (not profiled)."""
    out = {}
    a = torch.randn(512, 384, device="cuda", dtype=torch.float16)
    b = torch.randn(384, 640, device="cuda", dtype=torch.float16)
    ref = torch.matmul(a, b).float()
    out["triton_tuned_maxerr"] = (
        (triton_mm(a, b).float() - ref).abs().max().item()
    )
    out["triton_small_maxerr"] = (
        (
            triton_mm(a, b, cfg=SMALL, kernel=matmul_kernel_smalltile).float()
            - ref
        )
        .abs()
        .max()
        .item()
    )
    ref_mlp = mlp_unfused(*args).float()
    out["mlp_torch_ops_maxerr"] = (
        (mlp_torch_ops(*args).float() - ref_mlp).abs().max().item()
    )
    out["mlp_triton_fused_maxerr"] = (
        (mlp_triton_fused(*args).float() - ref_mlp).abs().max().item()
    )
    out["mlp_ref_absmax"] = ref_mlp.abs().max().item()
    return out


def warmup(phases, n=3):
    for name, fn, _, _ in phases:
        for _ in range(n):
            fn()
    torch.cuda.synchronize()


def run_phases(phases, iters):
    """Run every phase `iters` times inside its annotation.

    Returns per phase: host wall time per iteration and CUDA-event time per iteration
    (one event between consecutive iterations -> mean / median / min over iterations).
    """
    res = {}
    for name, fn, fl, by in phases:
        evs = [torch.cuda.Event(enable_timing=True) for _ in range(iters + 1)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with phase(name):
            evs[0].record()
            for i in range(iters):
                fn()
                evs[i + 1].record()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        per = [evs[i].elapsed_time(evs[i + 1]) for i in range(iters)]
        med = statistics.median(per)
        res[name] = {
            "wall_ms_per_iter": (t1 - t0) * 1e3 / iters,
            "event_ms_per_iter": sum(per) / iters,
            "event_ms_median": med,
            "event_ms_min": min(per),
            "tflops_median": (fl / (med * 1e-3) / 1e12) if fl else None,
        }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument(
        "--only", default="", help="comma-separated phase-name substrings"
    )
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()
    phases, args = build(compile_mlp=not a.no_compile)
    if a.only:
        keys = a.only.split(",")
        phases = [p for p in phases if any(k in p[0] for k in keys)]
    chk = check_correctness(args)
    warmup(phases)
    torch.cuda.nvtx.range_push("measured_region")
    t0 = time.perf_counter()
    res = run_phases(phases, a.iters)
    total = time.perf_counter() - t0
    torch.cuda.nvtx.range_pop()
    summary = {
        "tool": os.environ.get("EXPA_TOOL", "none"),
        "iters": a.iters,
        "total_wall_s": total,
        "correctness": chk,
        "phases": res,
    }
    print("EXPA_SUMMARY " + json.dumps(summary))
    if a.json_out:
        with open(a.json_out, "w") as fh:
            json.dump(summary, fh, indent=1)


if __name__ == "__main__":
    sys.exit(main())

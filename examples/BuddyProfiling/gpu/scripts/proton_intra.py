#!/usr/bin/env python3
"""Proton intra-kernel instrumentation (backend="instrumentation") on the fused
GEMM+bias+GELU Triton kernel: per-warp cycle counts for the K main loop vs. the epilogue.

In Triton 3.6 only the Gluon DSL is instrumented by default; plain Triton DSL needs
pl.enable_semantic("triton") (Proton warns that compiler rewrites such as software
pipelining can move instructions across scope markers, so numbers are indicative).

Outputs: intra_<name>.hatchet (tree: cycles per scope) and intra_<name>.chrome_trace
(per-warp timeline, loadable in ui.perfetto.dev).
"""

import argparse
import json
import os
import traceback

import torch
import triton
import triton.language as tl
import triton.profiler as proton
import triton.profiler.language as pl
import workload as W

pl.enable_semantic("triton")


@triton.jit
def mm_bias_gelu_instrumented(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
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
):
    pl.enter_scope("kernel")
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
    pl.enter_scope("mainloop")
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    pl.exit_scope("mainloop")
    pl.enter_scope("epilogue")
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    bias = tl.load(bias_ptr + offs_cn, mask=offs_cn < N, other=0.0).to(
        tl.float32
    )
    acc += bias[None, :]
    acc = W._gelu_tanh(acc)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, acc.to(tl.float16), mask=c_mask)
    pl.exit_scope("epilogue")
    pl.exit_scope("kernel")


def launch(x, w, b, cfg):
    M, K = x.shape
    N = w.shape[1]
    c = torch.empty((M, N), device=x.device, dtype=torch.float16)
    grid = (triton.cdiv(M, cfg["BLOCK_M"]) * triton.cdiv(N, cfg["BLOCK_N"]),)
    mm_bias_gelu_instrumented[grid](
        x,
        w,
        c,
        b,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        c.stride(0),
        c.stride(1),
        **cfg,
    )
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/proton")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    T, d, f = W.MLP_SHAPE["T"], W.MLP_SHAPE["d"], W.MLP_SHAPE["f"]
    torch.manual_seed(0)
    x = torch.randn(T, d, device="cuda", dtype=torch.float16)
    w = torch.randn(d, f, device="cuda", dtype=torch.float16) / d**0.5
    b = torch.randn(f, device="cuda", dtype=torch.float16) * 0.1
    # smaller tile than TUNED so the shared-memory profile buffer still fits next to the pipeline
    cfg = {
        "BLOCK_M": 128,
        "BLOCK_N": 128,
        "BLOCK_K": 64,
        "GROUP_M": 8,
        "num_warps": 4,
        "num_stages": 3,
    }
    status = {}

    def ev_time(n=10):
        ts = []
        for _ in range(n):
            e0, e1 = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            e0.record()
            launch(x, w, b, cfg)
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3)
        return sorted(ts)[n // 2]

    # same kernel, compiled without instrumentation (pl.* scopes are no-ops when Proton's
    # instrumentation backend is inactive) -> baseline for the instrumentation overhead
    launch(x, w, b, cfg)
    status["uninstrumented_median_us"] = ev_time()
    for data in ("tree", "trace"):
        name = os.path.join(a.out, f"intra_mm_bias_gelu_{data}")
        try:
            proton.start(name, backend="instrumentation", data=data)
            out = launch(
                x, w, b, cfg
            )  # first launch compiles the instrumented variant
            torch.cuda.synchronize()
            proton.finalize()
            if (
                data == "tree"
            ):  # time instrumented launches (separate session, not saved)
                proton.start(
                    name + "_timing", backend="instrumentation", data=data
                )
                launch(x, w, b, cfg)
                status["instrumented_median_us"] = ev_time()
                proton.finalize()
            err = (
                (out.float() - W.triton_mm(x, w, bias=b, gelu=True).float())
                .abs()
                .max()
                .item()
            )
            status[data] = {
                "ok": True,
                "maxerr_vs_uninstrumented": err,
                "files": [
                    f
                    for f in os.listdir(a.out)
                    if f.startswith(os.path.basename(name))
                ],
            }
        except Exception as e:
            status[data] = {
                "ok": False,
                "error": repr(e),
                "tb": traceback.format_exc()[-2000:],
            }
            try:
                proton.finalize()
            except Exception:
                pass
    with open(os.path.join(a.out, "intra_status.json"), "w") as fh:
        json.dump(status, fh, indent=1)
    print(json.dumps(status, indent=1))


if __name__ == "__main__":
    main()

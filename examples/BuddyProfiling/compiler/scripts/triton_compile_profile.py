#!/usr/bin/env python3
"""Profile Triton-RISCV kernel compilation (triton 3.9 CPU backend
'triton_shared', backend/compiler.py) without modifying the checkout.

Instrumentation, all from the outside:
  * triton.knobs.compilation.listener  -> CompileTimes per compile()
    (ir_initialization, per-stage lowering times, store_results, cache_hit)
  * wrapping CPUBackend.add_stages     -> absolute start/end of each stage
  * wrapping compiler.subprocess / driver.subprocess check_call
                                       -> every external tool invocation
    (triton-shared-opt, buddy-opt, mlir-translate, opt, llc, launcher cc)
    with its exact argv and wall time; its input/output files are copied to
    --capture-dir so that tools can be re-run later with timing flags.

Writes <out-dir>/<run>.json and a Chrome trace <out-dir>/<run>.trace.json.
Run it twice with the same TRITON_CACHE_DIR to compare cold vs cache hit.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import types

T0 = time.perf_counter()
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
from triton import knobs  # noqa: E402

T_IMPORT = time.perf_counter() - T0

import triton.backends.triton_shared.compiler as tsc  # noqa: E402
import triton.backends.triton_shared.driver as tsd  # noqa: E402
from triton.backends.triton_shared.riscv import (  # noqa: E402
    DEFAULT_LLC_FEATURES,
    DEFAULT_TRIPLE,
)

# As python/examples/conftest.py of triton-riscv: select the CPU driver
# explicitly (the NVIDIA backend is also built; never initialise CUDA).
triton.runtime.driver.set_active(tsd.CPUDriver())

EVENTS = []  # chrome trace events (us, relative to T0)
SUBPROCS = []  # recorded external commands
LISTENER = []  # CompileTimes records
CURRENT = {"kernel": None}


def now_us():
    return (time.perf_counter() - T0) * 1e6


# --------------------------------------------------------------- recorders
def make_subprocess_shim(real, who, capture_dir):
    tmp_root = os.path.realpath(tempfile.gettempdir())

    def check_call(cmd, *a, **kw):
        seq = len(SUBPROCS)
        t0 = now_us()
        rc = real.check_call(cmd, *a, **kw)
        t1 = now_us()
        rec = {
            "seq": seq,
            "who": who,
            "kernel": CURRENT["kernel"],
            "argv": [str(x) for x in cmd],
            "ts_us": t0,
            "dur_us": t1 - t0,
            "files": {},
        }
        if capture_dir:
            for x in rec["argv"]:
                if os.path.isfile(x) and os.path.realpath(x).startswith(
                    tmp_root
                ):
                    dst = os.path.join(
                        capture_dir,
                        f"{CURRENT['kernel']}_{seq:02d}_{os.path.basename(x)}",
                    )
                    shutil.copy(x, dst)
                    rec["files"][x] = dst
        SUBPROCS.append(rec)
        EVENTS.append(
            {
                "name": os.path.basename(rec["argv"][0]),
                "ph": "X",
                "pid": 1,
                "tid": 2,
                "ts": t0,
                "dur": t1 - t0,
                "cat": "subprocess",
                "args": {
                    "kernel": CURRENT["kernel"],
                    "argv": " ".join(rec["argv"])[:3000],
                },
            }
        )
        return rc

    shim = types.ModuleType("subprocess_shim")
    for name in dir(real):
        if not name.startswith("__"):
            setattr(shim, name, getattr(real, name))
    shim.check_call = check_call
    return shim


def install(capture_dir):
    import subprocess as real

    tsc.subprocess = make_subprocess_shim(real, "compiler", capture_dir)
    tsd.subprocess = make_subprocess_shim(real, "driver", capture_dir)

    orig_add_stages = tsc.CPUBackend.add_stages

    def add_stages(self, stages, options, language):
        orig_add_stages(self, stages, options, language)
        for name in list(stages):
            fn = stages[name]

            def wrapped(src, metadata, _fn=fn, _name=name):
                t0 = now_us()
                try:
                    return _fn(src, metadata)
                finally:
                    EVENTS.append(
                        {
                            "name": f"stage:{_name}",
                            "ph": "X",
                            "pid": 1,
                            "tid": 1,
                            "ts": t0,
                            "dur": now_us() - t0,
                            "cat": "stage",
                            "args": {"kernel": CURRENT["kernel"]},
                        }
                    )

            stages[name] = wrapped

    tsc.CPUBackend.add_stages = add_stages

    def listener(*, src, metadata, metadata_group, times, cache_hit):
        LISTENER.append(
            {
                "kernel": CURRENT["kernel"],
                "cache_hit": cache_hit,
                "name": metadata.get("name"),
                "ir_initialization_us": times.ir_initialization,
                "lowering_stages_us": times.lowering_stages,
                "store_results_us": times.store_results,
                "total_us": times.total,
            }
        )

    knobs.compilation.listener = listener


# ----------------------------------------------------------------- kernels
@triton.jit
def matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    # python/examples/test_matmul.py of triton-riscv (ACTIVATION removed)
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (
        offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
    )
    b_ptrs = b_ptr + (
        offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
    )
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(
            a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0
        )
        b = tl.load(
            b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0
        )
        accumulator += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk
    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


@triton.jit
def softmax_kernel(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    # python/examples/test_softmax.py of triton-riscv
    row_idx = tl.program_id(0)
    row_start_ptr = input_ptr + row_idx * input_row_stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    row = tl.load(
        row_start_ptr + col_offsets,
        mask=col_offsets < n_cols,
        other=-float("inf"),
    )
    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=0)
    out = numerator / denominator
    tl.store(
        output_ptr + row_idx * output_row_stride + col_offsets,
        out,
        mask=col_offsets < n_cols,
    )


MM = {
    "BLOCK_SIZE_M": 32,
    "BLOCK_SIZE_N": 64,
    "BLOCK_SIZE_K": 16,
    "GROUP_SIZE_M": 8,
}


def mm_args(M=256, N=256, K=256):
    torch.manual_seed(0)
    a = torch.randn((M, K), dtype=torch.float32)
    b = torch.randn((K, N), dtype=torch.float32)
    c = torch.empty((M, N), dtype=torch.float32)
    return (
        a,
        b,
        c,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
    )


def sm_args(R=512, C=781):
    torch.manual_seed(0)
    x = torch.randn(R, C)
    y = torch.empty_like(x)
    return (y, x, x.stride(0), y.stride(0), C), triton.next_power_of_2(C)


def timed(label, fn):
    CURRENT["kernel"] = label
    t0 = now_us()
    res = fn()
    t1 = now_us()
    EVENTS.append(
        {
            "name": f"call:{label}",
            "ph": "X",
            "pid": 1,
            "tid": 0,
            "ts": t0,
            "dur": t1 - t0,
            "cat": "call",
        }
    )
    return res, (t1 - t0) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="label, e.g. cold / warm")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--capture-dir", default=None)
    ap.add_argument("--targets", default="riscv,x86")
    ap.add_argument(
        "--cprofile",
        default=None,
        help="write a cProfile of the kernel calls to this file",
    )
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.capture_dir:
        os.makedirs(args.capture_dir, exist_ok=True)
    install(args.capture_dir)
    calls = []
    targets = args.targets.split(",")
    prof = None
    if args.cprofile:
        import cProfile

        prof = cProfile.Profile()
        prof.enable()

    if "riscv" in targets:
        rv = {
            "target_triple": DEFAULT_TRIPLE,
            "target_features": DEFAULT_LLC_FEATURES,
        }
        a = mm_args()
        _, t = timed(
            "matmul_rv", lambda: matmul_kernel.warmup(*a, **MM, grid=(1,), **rv)
        )
        calls.append(("matmul_rv", "warmup (RISC-V object)", t))
        _, t = timed(
            "matmul_rv_again",
            lambda: matmul_kernel.warmup(*a, **MM, grid=(1,), **rv),
        )
        calls.append(("matmul_rv_again", "same warmup, same process", t))
        s, bs = sm_args()
        _, t = timed(
            "softmax_rv",
            lambda: softmax_kernel.warmup(*s, BLOCK_SIZE=bs, grid=(1,), **rv),
        )
        calls.append(("softmax_rv", "warmup (RISC-V object)", t))

    if "x86" in targets:
        a = mm_args()
        M, N = a[3], a[4]
        grid = (
            triton.cdiv(M, MM["BLOCK_SIZE_M"])
            * triton.cdiv(N, MM["BLOCK_SIZE_N"]),
        )
        _, t = timed("matmul_x86", lambda: matmul_kernel[grid](*a, **MM))
        calls.append(("matmul_x86", "first launch (host x86 JIT)", t))
        err = (a[2] - a[0] @ a[1]).abs().max().item()
        _, t = timed("matmul_x86_again", lambda: matmul_kernel[grid](*a, **MM))
        calls.append(("matmul_x86_again", "second launch, same process", t))
        s, bs = sm_args()
        _, t = timed(
            "softmax_x86",
            lambda: softmax_kernel[(s[1].shape[0],)](*s, BLOCK_SIZE=bs),
        )
        calls.append(("softmax_x86", "first launch (host x86 JIT)", t))
        sm_err = (s[0] - torch.softmax(s[1], dim=1)).abs().max().item()
    else:
        err = sm_err = None
    if prof:
        prof.disable()
        prof.dump_stats(args.cprofile)

    for name, desc in (("process_name", f"triton compile ({args.run})"),):
        EVENTS.append(
            {"name": name, "ph": "M", "pid": 1, "args": {"name": desc}}
        )
    for tid, tname in (
        (0, "python call"),
        (1, "backend stage"),
        (2, "external tool"),
    ):
        EVENTS.append(
            {
                "name": "thread_name",
                "ph": "M",
                "pid": 1,
                "tid": tid,
                "args": {"name": tname},
            }
        )

    with open("/proc/loadavg") as f:
        loadavg = f.read().strip()
    result = {
        "run": args.run,
        "import_triton_torch_s": T_IMPORT,
        "loadavg": loadavg,
        "cache_dir": os.environ.get("TRITON_CACHE_DIR"),
        "env": {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("MLIR_", "LLVM_", "TRITON_"))
        },
        "calls": calls,
        "listener": LISTENER,
        "subprocesses": SUBPROCS,
        "matmul_max_abs_err": err,
        "softmax_max_abs_err": sm_err,
        "triton_file": triton.__file__,
    }
    with open(os.path.join(args.out_dir, f"{args.run}.json"), "w") as f:
        json.dump(result, f, indent=1)
    with open(os.path.join(args.out_dir, f"{args.run}.trace.json"), "w") as f:
        json.dump({"traceEvents": EVENTS}, f)

    print(
        f"[{args.run}] import torch+triton {T_IMPORT:.2f}s  "
        f"loadavg {result['loadavg']}"
    )
    for name, desc, t in calls:
        print(f"  {name:18s} {t * 1e3:9.1f} ms  ({desc})")
    for r in LISTENER:
        st = " ".join(f"{k}={v / 1e3:.1f}" for k, v in r["lowering_stages_us"])
        print(
            f"  listener {r['kernel']:12s} hit={r['cache_hit']!s:5s} "
            f"init={r['ir_initialization_us'] / 1e3:.1f}ms {st} "
            f"store={r['store_results_us'] / 1e3:.1f}ms "
            f"total={r['total_us'] / 1e3:.1f}ms"
        )
    for s in SUBPROCS:
        print(
            f"  subprocess[{s['who']}] {s['kernel']:12s} "
            f"{os.path.basename(s['argv'][0]):18s} {s['dur_us'] / 1e3:8.1f} ms"
        )
    print(f"  matmul max|err| {err}  softmax max|err| {sm_err}")
    sys.stdout.flush()


if __name__ == "__main__":
    main()

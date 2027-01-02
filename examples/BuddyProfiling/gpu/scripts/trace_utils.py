"""Helpers to read a Kineto (PyTorch Profiler) Chrome-trace JSON and attribute GPU kernels
to the record_function phases of workload.py via CUPTI correlation IDs."""

import gzip
import json

import pandas as pd

PHASE_PREFIXES = ("gemm_", "mlp_", "tiny_")


def load_trace(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        return json.load(fh)


def kernel_class(name):
    n = name.lower()
    if n.startswith("matmul_"):
        return "Triton GEMM (ours)"
    if n.startswith("triton_"):
        return "Inductor fused Triton"
    if any(s in n for s in ("gemm", "cutlass", "xmma", "s16816", "s1688")):
        return "cuBLAS GEMM"
    if "elementwise" in n or "vectorized" in n or "unrolled" in n:
        return "eager elementwise"
    return "other"


def kernels_by_phase(trace):
    """DataFrame with one row per GPU kernel: phase, name, class, ts_us, dur_us."""
    ev = [e for e in trace["traceEvents"] if e.get("ph") == "X"]
    phases = [
        e
        for e in ev
        if e.get("cat") == "user_annotation"
        and e["name"].startswith(PHASE_PREFIXES)
    ]
    launches = {}
    for e in ev:
        if e.get("cat") in ("cuda_runtime", "cuda_driver"):
            c = e.get("args", {}).get("correlation")
            if c is not None:
                launches[c] = e["ts"]
    rows = []
    for e in ev:
        if e.get("cat") != "kernel":
            continue
        c = e.get("args", {}).get("correlation")
        t_launch = launches.get(c)
        ph = None
        if t_launch is not None:
            for p in phases:
                if p["ts"] <= t_launch <= p["ts"] + p["dur"]:
                    ph = p["name"]
                    break
        rows.append(
            {
                "phase": ph,
                "name": e["name"],
                "cls": kernel_class(e["name"]),
                "ts_us": float(e["ts"]),
                "dur_us": float(e["dur"]),
                "grid": str(e.get("args", {}).get("grid")),
                "block": str(e.get("args", {}).get("block")),
            }
        )
    return pd.DataFrame(rows)


def short_name(name, n=48):
    return name if len(name) <= n else name[: n - 3] + "..."

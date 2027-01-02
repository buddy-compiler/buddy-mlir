#!/usr/bin/env python3
"""Triton Proton (triton.profiler) runs of the Experiment A workload.

Session 1  expA.hatchet         CUPTI backend, shadow context (scopes = workload phases),
                                hook="triton" so Triton kernels report FLOPs/bytes from
                                launch_metadata (-> tflop16/s, gbyte/s in proton-viewer)
Session 2  expA_python.hatchet  same, context="python" (Python call-stack attribution)
Session 3  expA_trace.chrome_trace  data="trace" (timeline, loadable in ui.perfetto.dev)
Session 4  --pcsampling (separate process): CUPTI PC sampling attempt

Note (Triton 3.6.0): proton.start()'s docstring lists hook options [None, "launch"], but
profile.py only registers the launch-metadata hook for hook == "triton"; hook="launch" is
silently ignored (no FLOP/byte metrics). We therefore pass hook="triton".
"""

import argparse
import json
import os
import shutil
import statistics
import time
import traceback

import torch
import triton.profiler as proton
import workload as W


def total_wall(phases, iters):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = W.run_phases(phases, iters)
    return time.perf_counter() - t0, res


def pcsampling(a):
    """Session 4: CUPTI PC sampling (instruction-level stall reasons; needs counter access)."""
    phases, _ = W.build(compile_mlp=False)
    phases = [p for p in phases if p[0] == "gemm_triton_4096x4096x4096"]
    W.warmup(phases)
    try:
        proton.start(os.path.join(a.out, "expA_pcsampling"), mode="pcsampling")
        total_wall(phases, 2)
        proton.finalize()
        print("PCSAMPLING_OK")
    except Exception as e:
        print("PCSAMPLING_ERROR " + repr(e))
        traceback.print_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--out", default="artifacts/proton")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument(
        "--pcsampling",
        action="store_true",
        help="separate process: try CUPTI PC sampling on one Triton GEMM phase",
    )
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    W.PROTON = proton  # phase() now also opens proton.scope(name)
    if a.pcsampling:
        return pcsampling(a)

    phases, args = W.build(compile_mlp=not a.no_compile)
    chk = W.check_correctness(args)
    W.warmup(phases)
    base = [total_wall(phases, a.iters)[0] for _ in range(2)]
    log = {"correctness": chk, "baseline_wall_s": base}

    # Session 1: CUPTI backend, shadow context, launch-metadata hook
    proton.start(os.path.join(a.out, "expA"), hook="triton")
    wall, res = total_wall(phases, a.iters)
    t0 = time.perf_counter()
    proton.finalize()
    log.update(
        proton_wall_s=wall,
        finalize_s=time.perf_counter() - t0,
        phases_profiled=res,
    )

    # Session 2: python context (call-path attribution)
    try:
        proton.start(
            os.path.join(a.out, "expA_python"), context="python", hook="triton"
        )
        w2, _ = total_wall(phases, a.iters)
        proton.finalize()
        log["python_context_wall_s"] = w2
    except Exception as e:
        log["python_context_error"] = repr(e)

    # Session 3: trace data (timeline)
    try:
        proton.start(
            os.path.join(a.out, "expA_trace"), data="trace", hook="triton"
        )
        w3, r3 = total_wall(phases, a.iters)
        proton.finalize()
        log["trace_mode_wall_s"] = w3
        log["phases_trace"] = r3
    except Exception as e:
        log["trace_mode_error"] = repr(e) + "\n" + traceback.format_exc()

    # Overhead: interleaved A/B repetitions (A = no profiler, B = Proton session 1 settings)
    tmp = os.path.join(a.out, "_overhead_tmp")
    os.makedirs(tmp, exist_ok=True)
    ov_base, ov_prot, t_base, t_prot = [], [], [], []
    for i in range(3):
        w, r = total_wall(phases, a.iters)
        ov_base.append(w)
        t_base.append(r["tiny_add_x200"]["wall_ms_per_iter"])
        proton.start(os.path.join(tmp, f"ov{i}"), hook="triton")
        w, r = total_wall(phases, a.iters)
        proton.finalize()
        ov_prot.append(w)
        t_prot.append(r["tiny_add_x200"]["wall_ms_per_iter"])
    shutil.rmtree(tmp, ignore_errors=True)
    mb, mp = statistics.median(ov_base), statistics.median(ov_prot)
    tb, tp_ = statistics.median(t_base), statistics.median(t_prot)
    log.update(
        ab_baseline_wall_s=ov_base,
        ab_proton_wall_s=ov_prot,
        proton_overhead_pct=100 * (mp / mb - 1),
        tiny_ms_per_iter_median={"none": tb, "proton": tp_},
        tiny_extra_us_per_launch=(tp_ - tb) / 200 * 1e3,
    )
    with open(os.path.join(a.out, "proton_run.json"), "w") as fh:
        json.dump(log, fh, indent=1)
    print(
        json.dumps(
            {k: v for k, v in log.items() if k != "phases_profiled"}, indent=1
        )
    )


if __name__ == "__main__":
    main()

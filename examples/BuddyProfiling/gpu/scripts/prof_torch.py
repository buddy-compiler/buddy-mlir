#!/usr/bin/env python3
"""PyTorch Profiler (Kineto + CUPTI) run of the Experiment A workload.

Outputs (in --out):
  kineto_trace.json        Chrome/Perfetto trace (load in ui.perfetto.dev or chrome://tracing)
  key_averages_device.txt  key_averages() table sorted by device time
  key_averages_shapes.txt  same, grouped by input shape (record_shapes=True)
  key_averages.json        machine-readable per-op stats (used by compare.py)
  overhead.json            wall time of the measured region with vs. without the profiler
                           (interleaved repetitions; medians)
"""

import argparse
import json
import os
import statistics
import time

import torch
import workload as W
from torch.profiler import ProfilerActivity, profile


def total_wall(phases, iters):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = W.run_phases(phases, iters)
    return time.perf_counter() - t0, res


def evt_attr(e, *names):
    for n in names:
        if hasattr(e, n):
            try:
                return getattr(e, n)
            except Exception:  # deprecated attributes may warn/raise
                pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument(
        "--repeats", type=int, default=3, help="interleaved A/B/C repetitions"
    )
    ap.add_argument("--out", default="artifacts/torch_profiler")
    ap.add_argument("--no-compile", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    phases, args = W.build(compile_mlp=not a.no_compile)
    chk = W.check_correctness(args)
    W.warmup(phases)

    # Interleaved A/B/C repetitions (A = no profiler, B = profiler with record_shapes,
    # C = profiler with record_shapes + with_stack) so that co-tenant load drifts affect all
    # three alike; the first B run is the one whose trace and tables are saved.
    acts = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    base, prof_walls, stack_walls, tiny = (
        [],
        [],
        [],
        {"none": [], "prof": [], "stack": []},
    )
    prof, res, t_export = None, None, None
    trace = os.path.join(a.out, "kineto_trace.json")
    for rep in range(a.repeats):
        w, r = total_wall(phases, a.iters)
        base.append(w)
        tiny["none"].append(r["tiny_add_x200"]["wall_ms_per_iter"])
        with profile(
            activities=acts, record_shapes=True, with_stack=False
        ) as p:
            w, r = total_wall(phases, a.iters)
        prof_walls.append(w)
        tiny["prof"].append(r["tiny_add_x200"]["wall_ms_per_iter"])
        if prof is None:
            prof, res = p, r
            t0 = time.perf_counter()
            prof.export_chrome_trace(trace)
            t_export = time.perf_counter() - t0
        with profile(activities=acts, record_shapes=True, with_stack=True):
            w, r = total_wall(phases, a.iters)
        stack_walls.append(w)
        tiny["stack"].append(r["tiny_add_x200"]["wall_ms_per_iter"])

    t0 = time.perf_counter()
    ka = prof.key_averages()
    sort_key = "device_time_total"
    try:
        tbl = ka.table(sort_by=sort_key, row_limit=35, max_name_column_width=70)
    except Exception:
        sort_key = "cuda_time_total"
        tbl = ka.table(sort_by=sort_key, row_limit=35, max_name_column_width=70)
    t_post = time.perf_counter() - t0
    with open(os.path.join(a.out, "key_averages_device.txt"), "w") as fh:
        fh.write(
            f"# torch {torch.__version__}; sort_by={sort_key}; iters={a.iters}\n"
        )
        fh.write(tbl)
    # aten ops grouped by input shape (the rows that carry shapes), as a plain table
    ka_s = [
        e
        for e in prof.key_averages(group_by_input_shape=True)
        if e.key.startswith("aten::")
    ]
    ka_s.sort(
        key=lambda e: (
            -(evt_attr(e, "device_time_total", "cuda_time_total") or 0)
        )
    )
    lines = [
        f"{'Name':<16} {'# Calls':>7} {'CPU total':>11} {'CUDA total':>11}  Input Shapes"
    ]
    for e in ka_s[:30]:
        dev = evt_attr(e, "device_time_total", "cuda_time_total") or 0
        lines.append(
            f"{e.key:<16} {e.count:>7} {e.cpu_time_total / 1e3:>9.3f}ms "
            f"{dev / 1e3:>9.3f}ms  {str(e.input_shapes)[:90]}"
        )
    tbl_s = "\n".join(lines) + "\n"
    with open(os.path.join(a.out, "key_averages_shapes.txt"), "w") as fh:
        fh.write(tbl_s)

    rows = []
    for e in ka:
        rows.append(
            {
                "name": e.key,
                "count": e.count,
                "device_time_total_us": evt_attr(
                    e, "device_time_total", "cuda_time_total"
                ),
                "self_device_time_total_us": evt_attr(
                    e, "self_device_time_total", "self_cuda_time_total"
                ),
                "cpu_time_total_us": e.cpu_time_total,
                "self_cpu_time_total_us": e.self_cpu_time_total,
            }
        )
    with open(os.path.join(a.out, "key_averages.json"), "w") as fh:
        json.dump(rows, fh, indent=1)

    med = statistics.median(base)
    mp, ms = statistics.median(prof_walls), statistics.median(stack_walls)
    tn, tp_, ts_ = (
        statistics.median(tiny[k]) for k in ("none", "prof", "stack")
    )
    ov = {
        "iters": a.iters,
        "repeats": a.repeats,
        "baseline_wall_s": base,
        "baseline_median_s": med,
        "profiled_wall_s_all": prof_walls,
        "profiled_wall_s": mp,
        "profiled_overhead_pct": 100 * (mp / med - 1),
        "with_stack_wall_s_all": stack_walls,
        "with_stack_wall_s": ms,
        "with_stack_overhead_pct": 100 * (ms / med - 1),
        "tiny_ms_per_iter_median": {
            "none": tn,
            "profiler": tp_,
            "with_stack": ts_,
        },
        "tiny_extra_us_per_launch": {
            "profiler": (tp_ - tn) / 200 * 1e3,
            "with_stack": (ts_ - tn) / 200 * 1e3,
        },
        "export_chrome_trace_s": t_export,
        "key_averages_table_s": t_post,
        "trace_bytes": os.path.getsize(trace),
        "correctness": chk,
        "phases_profiled": res,
    }
    with open(os.path.join(a.out, "overhead.json"), "w") as fh:
        json.dump(ov, fh, indent=1)
    print(tbl)
    print(
        json.dumps(
            {k: v for k, v in ov.items() if k != "phases_profiled"}, indent=1
        )
    )


if __name__ == "__main__":
    main()

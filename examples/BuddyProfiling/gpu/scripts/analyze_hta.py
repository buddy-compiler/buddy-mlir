#!/usr/bin/env python3
"""Holistic Trace Analysis (HTA) on the single-GPU Kineto trace.

HTA is designed for distributed traces (one file per rank, rank taken from the
"distributedInfo" metadata that torch.distributed adds). A single-process trace has no such
block; if HTA refuses it, we write a copy with distributedInfo={rank 0, world 1} injected
(documented workaround) and retry.
"""

import argparse
import json
import os
import shutil
import traceback
from pathlib import Path

import pandas as pd
from trace_utils import load_trace


def prep_dir(trace, out, inject):
    d = os.path.join(out, "trace_in")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    dst = os.path.join(d, "rank-0.json")
    if inject:
        t = load_trace(trace)
        t.setdefault(
            "distributedInfo", {"backend": "nccl", "rank": 0, "world_size": 1}
        )
        with open(dst, "w") as fh:
            json.dump(t, fh)
    else:
        shutil.copy(trace, dst)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--out", default="artifacts/hta")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from hta.trace_analysis import TraceAnalysis

    with open(os.path.join(a.out, "hta_log.txt"), "w") as log:
        analyzer, mode = None, None
        t_has_dist = "distributedInfo" in load_trace(a.trace)
        log.write(f"trace has distributedInfo: {t_has_dist}\n")
        for inject in (False, True):
            try:
                analyzer = TraceAnalysis(
                    trace_dir=prep_dir(a.trace, a.out, inject)
                )
                mode = "distributedInfo injected" if inject else "raw trace"
                break
            except Exception as e:
                log.write(f"TraceAnalysis(inject={inject}) failed: {e!r}\n")
                log.write(traceback.format_exc() + "\n")
        if analyzer is None:
            log.write("HTA could not load the trace\n")
            return
        log.write(f"HTA loaded trace ({mode})\n")
        pd.set_option("display.width", 200)
        pd.set_option("display.max_colwidth", 60)

        def show(df):
            df = df.copy()
            for c in df.columns:
                if df[c].dtype == object:
                    df[c] = df[c].astype(str).str.slice(0, 60)
            return df.head(25).to_string()

        def run(label, fn):
            log.write(f"\n## {label}\n")
            try:
                r = fn()
                dfs = r if isinstance(r, (tuple, list)) else [r]
                for i, df in enumerate(dfs):
                    if isinstance(df, dict):  # per-rank dict
                        for k, v in df.items():
                            log.write(f"[rank {k}]\n{show(v)}\n")
                            v.to_csv(
                                os.path.join(a.out, f"{label}_{i}_rank{k}.csv")
                            )
                    elif df is not None:
                        log.write(show(df) + "\n")
                        df.to_csv(os.path.join(a.out, f"{label}_{i}.csv"))
            except Exception as e:
                log.write(f"FAILED: {e!r}\n{traceback.format_exc()}\n")

        run(
            "kernel_breakdown",
            lambda: analyzer.get_gpu_kernel_breakdown(
                visualize=False, num_kernels=8, include_memory_kernels=True
            ),
        )
        run(
            "temporal_breakdown",
            lambda: analyzer.get_temporal_breakdown(visualize=False),
        )
        run(
            "idle_time_breakdown",
            lambda: analyzer.get_idle_time_breakdown(visualize=False),
        )
        run(
            "kernel_launch_stats",
            lambda: analyzer.get_cuda_kernel_launch_stats(visualize=False),
        )
        run(
            "queue_length_summary",
            lambda: analyzer.get_queue_length_summary(ranks=[0]),
        )
    print(Path(os.path.join(a.out, "hta_log.txt")).read_text())


if __name__ == "__main__":
    main()

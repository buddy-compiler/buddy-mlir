#!/usr/bin/env python3
"""Per-phase counters from perf_stat_phases.sh: prefill = run(max-tokens 459), decode = run(586) - run(459).
Averages the repeated runs. Usage: phase_ipc.py <stat dir>"""

import csv
import glob
import os
import re
import sys
from collections import defaultdict

d = sys.argv[1]


def norm(
    ev,
):  # 'cycles:u' -> 'cycles' (perf appends :u to every event under perf_event_paranoid=2)
    return ev[:-2] if ev.endswith(":u") else ev


def load(path):
    vals = {}
    with open(path) as fh:
        for row in csv.reader(fh):
            if len(row) < 3 or row[0].startswith("#") or not row[0].strip():
                continue
            try:
                vals[norm(row[2])] = (
                    float(row[0]),
                    float(row[4] or 100),
                )  # value, % of time counted
            except ValueError:
                vals[norm(row[2])] = (float("nan"), 0.0)
    return vals


runs = defaultdict(list)
for p in sorted(glob.glob(os.path.join(d, "stat_*_*.csv"))):
    n = int(re.search(r"stat_(\d+)_", p).group(1))
    runs[n].append(load(p))


def avg(n):
    keys = runs[n][0].keys()
    return {k: sum(r[k][0] for r in runs[n]) / len(runs[n]) for k in keys}, min(
        min(r[k][1] for r in runs[n]) for k in keys
    )


pf, pf_pct = avg(459)
full, full_pct = avg(586)
dec = {k: full[k] - pf[k] for k in full}
print(
    f"runs: {len(runs[459])} x max-tokens 459, {len(runs[586])} x max-tokens 586; "
    f"min %-time-counted (multiplexing check): {min(pf_pct, full_pct):.1f}%"
)
print(
    f"{'event':28s}{'prefill(459)':>18s}{'decode(586-459)':>18s}{'whole(586)':>18s}"
)
for k in full:
    print(f"{k:28s}{pf[k]:18,.0f}{dec[k]:18,.0f}{full[k]:18,.0f}")


def ratios(v, name):
    c, i = v["cycles"], v["instructions"]
    tc = (
        v["task-clock"] / 1e9
        if v["task-clock"] > 1e6
        else v["task-clock"] / 1e3
    )
    out = [
        f"IPC {i / c:.3f}",
        f"GHz(cycles/task-clock) {c / tc / 1e9:.2f}",
        f"task-clock {tc:.2f} s",
        f"branch-miss {100 * v['branch-misses'] / v['branches']:.2f}%",
        f"L1D-load-miss/kI {1000 * v['L1-dcache-load-misses'] / i:.2f}",
        f"L1D-load-miss ratio {100 * v['L1-dcache-load-misses'] / max(v['L1-dcache-loads'], 1):.2f}%",
        f"backend-stall/cycle {v['stalled-cycles-backend'] / c:.3f}",
        f"frontend-stall/cycle {v['stalled-cycles-frontend'] / c:.3f}",
    ]
    print(f"{name:8s} " + ", ".join(out))


print()
ratios(pf, "prefill")
ratios(dec, "decode")
ratios(full, "whole")

# interval timeline -> also a compact text summary (the plot is made locally by plot_interval.py)
iv = os.path.join(d, "interval_586.csv")
if os.path.exists(iv):
    t = defaultdict(dict)
    with open(iv) as fh:
        for row in csv.reader(fh):
            if len(row) < 4 or row[0].startswith("#") or not row[0].strip():
                continue
            try:
                t[float(row[0])][norm(row[3])] = float(row[1])
            except ValueError:
                pass
    print(
        "\ninterval timeline (100 ms): time_s  task-clock_ms  IPC  L1D-miss/kI  backend-stall/cycle"
    )
    for ts in sorted(t):
        v = t[ts]
        c, i = v.get("cycles", 0), v.get("instructions", 0)
        if c > 0:
            print(
                f"{ts:7.2f} {v.get('task-clock', 0) / 1e6:8.0f} {i / c:6.3f} "
                f"{1000 * v.get('L1-dcache-load-misses', 0) / max(i, 1):7.2f} "
                f"{v.get('stalled-cycles-backend', 0) / c:6.3f}"
            )

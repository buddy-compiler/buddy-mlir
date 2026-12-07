#!/usr/bin/env python3
"""Plot the perf stat -I 100 timeline of buddy-cli (IPC, CPUs busy, L1D misses per k-instr) -> SVG/PNG.
Usage: plot_interval.py stat/interval_586.csv stat/err_interval.txt out.svg   (needs matplotlib; run locally)"""

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

t = defaultdict(dict)
with open(sys.argv[1]) as fh:
    for row in csv.reader(fh):
        if len(row) < 4 or row[0].startswith("#") or not row[0].strip():
            continue
        try:
            t[float(row[0])][row[3].replace(":u", "")] = float(row[1])
        except ValueError:
            pass
err = Path(sys.argv[2]).read_text(errors="replace")
prefill = float(re.search(r"\[Prefill\]\S*\s+([0-9.]+)", err).group(1))
xs, ipc, cpus, mpki = [], [], [], []
for ts in sorted(t):
    v = t[ts]
    if v.get("cycles", 0) > 0:
        xs.append(ts)
        ipc.append(v["instructions"] / v["cycles"])
        cpus.append(
            v["task-clock"] / 1e8
        )  # ns per 100 ms interval -> CPUs busy
        mpki.append(
            1000 * v.get("L1-dcache-load-misses", 0) / v["instructions"]
        )
# inference window: first interval with > 4 CPUs busy (thread pool running)
t0 = next(x for x, c in zip(xs, cpus) if c > 4) - 0.1
sel = [i for i, x in enumerate(xs) if x >= t0 - 0.3]
X = [xs[i] - t0 for i in sel]
fig, ax = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True)
ax[0].plot(X, [ipc[i] for i in sel], color="#2a6fb0")
ax[0].set_ylabel("IPC (all threads)")
ax[1].plot(X, [cpus[i] for i in sel], color="#444")
ax[1].set_ylabel("CPUs busy")
ax[2].plot(X, [mpki[i] for i in sel], color="#b0402a")
ax[2].set_ylabel("L1D load miss / kInstr")
for a in ax:
    a.axvspan(0, prefill, color="#f2c14e", alpha=0.25, lw=0)
    a.grid(alpha=0.3)
ax[0].text(
    prefill / 2,
    max(ipc[i] for i in sel) * 0.95,
    "prefill",
    ha="center",
    va="top",
)
ax[0].text(
    prefill + 1.5,
    max(ipc[i] for i in sel) * 0.95,
    "decode (128 steps)",
    ha="left",
    va="top",
)
ax[2].set_xlabel(
    "seconds since the thread pool started (perf stat -I 100, counters gated to the inference window)"
)
fig.suptitle(
    "buddy-cli Qwen3-1.7B w4g32, K3 8xA100: perf stat interval timeline",
    fontsize=11,
)
fig.tight_layout()
fig.savefig(sys.argv[3])
fig.savefig(sys.argv[3].rsplit(".", 1)[0] + ".png", dpi=110)

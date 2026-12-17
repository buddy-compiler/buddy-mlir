#!/usr/bin/env python3
"""Gantt view of two decode steps from the slices CSV exported by pf_export_slices.py (needs matplotlib)."""

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open(sys.argv[1]) as fh:
    rows = list(csv.DictReader(fh))
steps = [r for r in rows if r["name"] == "decode_step"]
t0 = int(steps[4]["ts_ns"])
t1 = int(steps[5]["ts_ns"]) + int(steps[5]["dur_ns"])
tids = sorted({r["tid"] for r in rows}, key=int)
col = {
    "k_glu_gemv": "#2a6fb0",
    "k_qkv_gemv": "#4fa36b",
    "k_down_gemv": "#d08c2a",
    "barrier_wait": "#c0392b",
    "decode_step": "#999999",
}
fig, ax = plt.subplots(figsize=(11, 3.6))
for r in rows:
    s, d = int(r["ts_ns"]), int(r["dur_ns"])
    if s + d < t0 or s > t1 or r["name"] not in col:
        continue
    y = tids.index(r["tid"]) + (0.42 if r["name"] == "decode_step" else 0)
    h = 0.12 if r["name"] == "decode_step" else 0.75
    ax.broken_barh(
        [((s - t0) / 1e6, d / 1e6)], (y - h / 2, h), color=col[r["name"]], lw=0
    )
ax.set_yticks(
    range(len(tids)),
    [f"tid {t}" + (" (main)" if i == 0 else "") for i, t in enumerate(tids)],
    fontsize=7,
)
ax.set_xlabel(
    "ms (two decode steps of the toy runtime, read back from the .pftrace with trace_processor)"
)
ax.invert_yaxis()
for n, c in col.items():
    ax.plot([], [], color=c, lw=6, label=n)
ax.legend(
    ncol=5,
    fontsize=7,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.18),
    frameon=False,
)
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=110)

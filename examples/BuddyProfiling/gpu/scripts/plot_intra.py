#!/usr/bin/env python3
"""Plot Proton intra-kernel instrumentation (per-warp scope records).

Left: SM x time chart. Each bar is one CTA (warp 0) on one SM ("Core<N>" in Proton's trace),
split into the K main loop and the fused bias+GELU epilogue; CTAs are packed greedily into
lanes. Right: distribution of per-warp cycles of each scope over all warps.

Units: scope durations are clock-cycle counts that Proton writes to the Chrome trace as
microseconds assuming "Frequency (MHz)": 1000, while CTA start offsets appear to come from a
global timer; bars of consecutive CTAs on one SM therefore overlap slightly (see RESULTS.md).
Only unit-free shares are used for conclusions.
"""

import argparse
import json
import os
import re
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument(
        "--out", default="artifacts/images/proton_intra_sm_timeline.png"
    )
    ap.add_argument("--sms", type=int, default=6)
    a = ap.parse_args()
    with open(a.trace) as fh:
        ev = json.load(fh)["traceEvents"]
    by_cta = {}
    for e in ev:
        if e["tid"].startswith("warp 0"):
            m = re.search(r"Core(\d+) CTA(\d+)", e["pid"])
            by_cta.setdefault((int(m.group(1)), int(m.group(2))), {})[
                e["name"]
            ] = e
    fig, (ax, ax2) = plt.subplots(
        1,
        2,
        figsize=(14, 0.75 * a.sms + 2.2),
        gridspec_kw={"width_ratios": [3, 1.2]},
    )
    lanes_used = {}
    for (core, cta), sc in sorted(
        by_cta.items(), key=lambda kv: kv[1]["kernel"]["ts"]
    ):
        if core >= a.sms:
            continue
        k = sc["kernel"]
        lanes = lanes_used.setdefault(core, [])
        lane = next(
            (i for i, end in enumerate(lanes) if end <= k["ts"]), len(lanes)
        )
        if lane == len(lanes):
            lanes.append(0.0)
        lanes[lane] = k["ts"] + k["dur"]
        y = core + 0.27 * lane - 0.27
        ax.barh(y, k["dur"], left=k["ts"], height=0.24, color="#cbd5e0")
        for name, c in (("mainloop", "#2b6cb0"), ("epilogue", "#dd6b20")):
            if name in sc:
                ax.barh(
                    y,
                    sc[name]["dur"],
                    left=sc[name]["ts"],
                    height=0.24,
                    color=c,
                )
    ml = [e["dur"] for e in ev if e["name"] == "mainloop"]
    ep = [e["dur"] for e in ev if e["name"] == "epilogue"]
    kk = [e["dur"] for e in ev if e["name"] == "kernel"]
    share = 100 * sum(ep) / sum(kk)
    ax.set_yticks(range(a.sms))
    ax.set_yticklabels([f"SM {i}" for i in range(a.sms)], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Proton trace time (trace units; durations = kcycles)")
    ax.set_title(f"CTAs (warp 0) on the first {a.sms} SMs", fontsize=10)
    hs = [
        plt.Rectangle((0, 0), 1, 1, color=c)
        for c in ("#2b6cb0", "#dd6b20", "#cbd5e0")
    ]
    ax.legend(
        hs,
        [
            "K main loop (loads + tl.dot)",
            "epilogue (bias+GELU+store)",
            "rest of kernel scope",
        ],
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
    )
    ax2.hist(ml, bins=60, color="#2b6cb0", alpha=0.85, label="main loop")
    ax2.hist(ep, bins=30, color="#dd6b20", alpha=0.85, label="epilogue")
    ax2.set_xlabel("per-warp duration (kcycles)")
    ax2.set_ylabel("warps")
    ax2.set_title(f"all {len(kk)} warps", fontsize=10)
    ax2.legend(fontsize=8)
    fig.suptitle(
        "Proton intra-kernel instrumentation, fused GEMM+bias+GELU 4096x8192x2048 "
        f"(tile 128x128x64, 4 warps)\nmedian per warp: kernel "
        f"{statistics.median(kk):.1f}, main loop {statistics.median(ml):.1f}, "
        f"epilogue {statistics.median(ep):.1f} kcycles -> epilogue = {share:.1f}% of "
        "warp time",
        fontsize=10,
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(
        f"epilogue share {share:.2f}%  mainloop share {100 * sum(ml) / sum(kk):.2f}%  "
        f"ctas={len(by_cta)} max_lanes={max(len(v) for v in lanes_used.values())}"
    )


if __name__ == "__main__":
    main()

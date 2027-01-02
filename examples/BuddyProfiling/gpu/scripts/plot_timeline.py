#!/usr/bin/env python3
"""Matplotlib visualizations from the Kineto trace (no GUI needed).

mlp_gantt.png       GPU-kernel Gantt chart of one iteration of each MLP variant
mlp_breakdown.png   per-iteration GPU kernel time of each MLP variant, stacked by kernel class
gemm_kernels.png    per-launch kernel time of every GEMM phase (cuBLAS vs Triton tiles)
kernels_by_phase.csv  every kernel with its phase (input to compare.py)
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from trace_utils import kernels_by_phase, load_trace  # noqa: E402

COLORS = {
    "cuBLAS GEMM": "#2b6cb0",
    "Triton GEMM (ours)": "#38a169",
    "Inductor fused Triton": "#d69e2e",
    "eager elementwise": "#e53e3e",
    "other": "#a0aec0",
}
MLP_ORDER = ["mlp_unfused", "mlp_torch_ops", "mlp_compiled", "mlp_triton_fused"]


def one_iteration(df, iters):
    """Kernels of the middle iteration of a phase (kernels-per-iteration = n / iters)."""
    df = df.sort_values("ts_us").reset_index(drop=True)
    per = len(df) // iters
    i = iters // 2
    return df.iloc[i * per : (i + 1) * per].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--out", default="artifacts/images")
    ap.add_argument(
        "--csv", default="artifacts/torch_profiler/kernels_by_phase.csv"
    )
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = kernels_by_phase(load_trace(a.trace))
    df.to_csv(a.csv, index=False)
    mlps = [m for m in MLP_ORDER if m in set(df.phase.dropna())]

    # ---------------- Gantt: one iteration per MLP variant ----------------
    fig, ax = plt.subplots(figsize=(12, 0.9 * len(mlps) + 2.0))
    for row, m in enumerate(mlps):
        it = one_iteration(df[df.phase == m], a.iters)
        t0 = it.ts_us.min()
        for _, k in it.iterrows():
            ax.barh(
                row,
                k.dur_us,
                left=k.ts_us - t0,
                height=0.6,
                color=COLORS[k.cls],
                edgecolor="white",
                linewidth=0.6,
            )
        span = (it.ts_us + it.dur_us).max() - t0
        ax.text(
            span + 15,
            row,
            f"{span / 1e3:.2f} ms, {len(it)} kernels",
            va="center",
            fontsize=9,
        )
    ax.set_yticks(range(len(mlps)))
    ax.set_yticklabels(mlps)
    ax.invert_yaxis()
    ax.set_xlabel("time since first kernel of the iteration (us)")
    ax.set_title(
        "GPU kernel timeline of one MLP iteration (T=4096, d=2048, f=8192, fp16)\n"
        "source: PyTorch Profiler / Kineto trace (CUPTI timestamps); shared A800"
    )
    ax.set_xlim(right=ax.get_xlim()[1] * 1.18)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()]
    ax.legend(
        handles,
        COLORS.keys(),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        fontsize=8,
        ncol=5,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "mlp_gantt.png"), dpi=150)
    plt.close(fig)

    # ---------------- stacked breakdown per MLP variant ----------------
    agg = (
        df[df.phase.isin(mlps)].groupby(["phase", "cls"]).dur_us.sum()
        / a.iters
        / 1e3
    )
    agg = agg.unstack(fill_value=0).reindex(mlps)
    fig, ax = plt.subplots(figsize=(9, 4))
    left = pd.Series(0.0, index=agg.index)
    for cls in [c for c in COLORS if c in agg.columns]:
        ax.barh(agg.index, agg[cls], left=left, color=COLORS[cls], label=cls)
        for y, (l, v) in enumerate(zip(left, agg[cls])):
            if v > 0.08:
                ax.text(
                    l + v / 2,
                    y,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8,
                )
        left += agg[cls]
    for y, v in enumerate(left):
        ax.text(v + 0.02, y, f"{v:.2f} ms", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("GPU kernel time per iteration (ms)")
    ax.set_title(
        "MLP block: where the GPU time goes (sum of kernel durations / iteration)"
    )
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xlim(right=left.max() * 1.25)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "mlp_breakdown.png"), dpi=150)
    plt.close(fig)
    agg.to_csv(
        os.path.join(os.path.dirname(a.csv), "mlp_breakdown_ms_per_iter.csv")
    )

    # ---------------- GEMM phases: per-launch kernel durations ----------------
    g = df[df.phase.fillna("").str.startswith("gemm_")]
    phases = list(dict.fromkeys(g.sort_values("ts_us").phase))
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(phases) + 1.5))
    for y, p in enumerate(phases):
        d = g[g.phase == p]
        ax.scatter(
            d.dur_us / 1e3,
            [y] * len(d),
            s=14,
            color=COLORS[d.cls.iloc[0]],
            alpha=0.7,
        )
        med = d.dur_us.median() / 1e3
        ax.plot([med, med], [y - 0.3, y + 0.3], color="black", lw=1.5)
        ax.text(
            d.dur_us.max() / 1e3 * 1.05,
            y,
            f"median {med:.3f} ms",
            va="center",
            fontsize=8,
        )
    ax.set_yticks(range(len(phases)))
    ax.set_yticklabels(phases, fontsize=8)
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.set_xlabel("kernel duration per launch (ms, log scale)")
    ax.set_title(
        "GEMM kernels: every launch (dots) and median (bar); blue=cuBLAS, green=Triton"
    )
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "gemm_kernels.png"), dpi=150)
    plt.close(fig)
    print(agg.round(3).to_string())


if __name__ == "__main__":
    main()

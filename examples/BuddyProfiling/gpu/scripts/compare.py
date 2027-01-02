#!/usr/bin/env python3
"""Cross-tool comparison for Experiment A.

Per-launch kernel durations of the same phases as reported by
  * CUDA events, no profiler (artifacts/plain/run_*.json; per-iteration, so it includes the
    tiny inter-kernel gap and, for multi-kernel phases, all kernels of an iteration)
  * PyTorch Profiler / Kineto (artifacts/torch_profiler/kineto_trace.json)
  * Nsight Systems (artifacts/nsys/stats_nvtx_kern_sum.csv)
  * Proton, trace mode (artifacts/proton/expA_trace.chrome_trace) and tree mode (expA.hatchet)
  * Nsight Compute (artifacts/ncu/*.raw.csv if counters were accessible)
plus the wall-time overhead of each tool and the co-tenant SM activity sampled during each run.

Each tool ran in its own process at a different time on a GPU shared with other tenants, so
medians and minima are reported (time-slicing only ever makes a kernel look longer).
Writes compare/compare.md, compare/*.csv and images/cross_tool.png.
"""

import argparse
import glob
import json
import os
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from trace_utils import kernels_by_phase, load_trace  # noqa: E402

GEMM_PHASES = [
    "gemm_cublas_4096x4096x4096",
    "gemm_triton_4096x4096x4096",
    "gemm_triton_small_4096x4096x4096",
    "gemm_cublas_2048x2048x2048",
    "gemm_triton_2048x2048x2048",
    "gemm_cublas_128x8192x8192",
    "gemm_triton_128x8192x8192",
    "tiny_add_x200",
]
MLP_PHASES = [
    "mlp_unfused",
    "mlp_torch_ops",
    "mlp_compiled",
    "mlp_triton_fused",
]


def jload(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except Exception:
        return None


def per_launch(df):
    """df: phase, name, dur_us -> per phase: dominant kernel, n, median, min, sum."""
    out = {}
    for ph, g in df.groupby("phase"):
        tot = g.groupby("name").dur_us.sum()
        k = tot.idxmax()
        d = g[g.name == k].dur_us
        out[ph] = {
            "kernel": k,
            "n": len(d),
            "med": d.median(),
            "min": d.min(),
            "sum_all": g.dur_us.sum(),
        }
    return out


def torch_stats(art):
    df = kernels_by_phase(
        load_trace(os.path.join(art, "torch_profiler", "kineto_trace.json"))
    )
    return per_launch(df.dropna(subset=["phase"]))


def nsys_stats(art):
    p = os.path.join(art, "nsys", "stats_nvtx_kern_sum.csv")
    if not os.path.exists(p):
        return {}
    df = pd.read_csv(p)
    df = df[df["NVTX Range"].fillna("").str.startswith(":")]
    df["phase"] = df["NVTX Range"].str[1:]
    out = {}
    for ph, g in df.groupby("phase"):
        r = g.loc[g["Total Time (ns)"].idxmax()]
        out[ph] = {
            "kernel": r["Kernel Name"],
            "n": int(r["Kern Inst"]),
            "med": r["Med (ns)"] / 1e3,
            "min": r["Min (ns)"] / 1e3,
            "sum_all": g["Total Time (ns)"].sum() / 1e3,
        }
    return out


def proton_trace_stats(art):
    t = jload(os.path.join(art, "proton", "expA_trace.chrome_trace"))
    if not t:
        return {}
    rows = []
    for e in t["traceEvents"]:
        cs = e.get("args", {}).get("call_stack", [])
        if e.get("ph") == "X" and len(cs) >= 2:
            rows.append(
                {
                    "phase": cs[1],
                    "name": re.sub(r" \[M=.*\]$", "", e["name"]),
                    "dur_us": float(e["dur"]),
                }
            )
    return per_launch(pd.DataFrame(rows)) if rows else {}


def proton_tree_stats(art):
    t = jload(os.path.join(art, "proton", "expA.hatchet"))
    if not t:
        return {}
    out = {}
    for ph in t[0]["children"]:
        best, tot = None, 0.0
        for k in ph["children"]:
            m = k["metrics"]
            if m.get("time (ns)") and (
                best is None or m["time (ns)"] > best[1]
            ):
                best = (k["frame"]["name"], m["time (ns)"], m["count"])
            tot += m.get("time (ns)", 0)
        if best:
            out[ph["frame"]["name"]] = {
                "kernel": best[0],
                "n": best[2],
                "avg": best[1] / best[2] / 1e3,
                "sum_all": tot / 1e3,
            }
    return out


def ncu_stats(art):
    out, status = {}, "not run"
    logs = glob.glob(os.path.join(art, "ncu", "*.log"))
    if logs:
        txt = "".join(Path(p).read_text() for p in logs)
        status = "ERR_NVGPUCTRPERM" if "ERR_NVGPUCTRPERM" in txt else "ok"
    for p in glob.glob(os.path.join(art, "ncu", "*.raw.csv")):
        try:
            df = pd.read_csv(p)
            v = float(
                str(df["gpu__time_duration.sum"].iloc[1]).replace(",", "")
            )
            out[os.path.basename(p)] = v
        except Exception:
            pass
    return out, status


def plain_stats(art):
    runs = [
        jload(p)
        for p in sorted(glob.glob(os.path.join(art, "plain", "run_*.json")))
    ]
    runs = [r for r in runs if r]
    out = {}
    for ph in runs[0]["phases"] if runs else []:
        meds = [r["phases"][ph]["event_ms_median"] for r in runs]
        mins = [r["phases"][ph]["event_ms_min"] for r in runs]
        out[ph] = {
            "med": statistics.median(meds) * 1e3,
            "min": min(mins) * 1e3,
            "spread": (min(meds) * 1e3, max(meds) * 1e3),
            "wall": statistics.median(
                r["phases"][ph]["wall_ms_per_iter"] for r in runs
            ),
        }
    return out, runs


def cotenant(art, label):
    """Mean / max SM% of pre-existing GPU processes sampled by nvidia-smi pmon during a step."""
    p = os.path.join(art, "env", f"pmon_{label}.txt")
    if not os.path.exists(p):
        return None
    lines = Path(p).read_text().splitlines()
    pids = (
        set(lines[0].split(":", 1)[1].split())
        if lines and "cotenant_pids" in lines[0]
        else set()
    )
    vals = {}
    n = 0
    for ln in lines[1:]:
        f = ln.split()
        if len(f) >= 4 and not ln.startswith("#") and f[1] in pids:
            sm = int(f[3]) if f[3].isdigit() else 0
            vals.setdefault(f[1], []).append(sm)
            n += 1
    if not vals:
        return None
    # sum over co-tenant processes per sample, then mean/max over samples
    per_sample = [
        sum(v[i] for v in vals.values() if i < len(v))
        for i in range(max(map(len, vals.values())))
    ]
    return {
        "mean": sum(per_sample) / len(per_sample),
        "max": max(per_sample),
        "samples": len(per_sample),
    }


def clocks(art, label):
    """Median SM clock (MHz) and board power (W) sampled by nvidia-smi dmon during a step."""
    p = os.path.join(art, "env", f"dmon_{label}.txt")
    if not os.path.exists(p):
        return None
    pw, pc = [], []
    with open(p) as fh:
        for ln in fh:
            f = ln.split()
            if (
                ln.startswith("#")
                or len(f) < 6
                or not f[1].isdigit()
                or not f[5].isdigit()
            ):
                continue
            pw.append(int(f[1]))
            pc.append(int(f[5]))
    return (
        {"sm_mhz": statistics.median(pc), "power_w": statistics.median(pw)}
        if pc
        else None
    )


def fmt(x, nd=1):
    return (
        "n/a"
        if x is None or (isinstance(x, float) and x != x)
        else f"{x:.{nd}f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default="artifacts")
    ap.add_argument("--iters", type=int, default=10)
    a = ap.parse_args()
    out_dir = os.path.join(a.art, "compare")
    os.makedirs(out_dir, exist_ok=True)
    tp, ns, pt, ptree = (
        torch_stats(a.art),
        nsys_stats(a.art),
        proton_trace_stats(a.art),
        proton_tree_stats(a.art),
    )
    ncu, ncu_status = ncu_stats(a.art)
    plain, runs = plain_stats(a.art)
    md = []

    # ---------------- table 1: per-launch kernel duration ----------------
    rows = []
    for ph in GEMM_PHASES:
        r = {"phase": ph, "kernel": (tp.get(ph) or {}).get("kernel", "")[:60]}
        for tag, src in (("torchprof", tp), ("nsys", ns), ("proton_trace", pt)):
            s = src.get(ph)
            r[f"{tag}_med_us"] = s["med"] if s else None
            r[f"{tag}_min_us"] = s["min"] if s else None
        r["proton_tree_avg_us"] = (ptree.get(ph) or {}).get("avg")
        r["torchprof_n"] = (tp.get(ph) or {}).get("n")
        r["cuda_event_med_us"] = (plain.get(ph) or {}).get("med")
        r["cuda_event_min_us"] = (plain.get(ph) or {}).get("min")
        r["ncu_us"] = None
        rows.append(r)
    t1 = pd.DataFrame(rows)
    t1.to_csv(os.path.join(out_dir, "per_launch_kernel_us.csv"), index=False)
    md.append(
        "### Per-launch kernel duration (us): median / min over the launches of each phase\n"
    )
    md.append(
        "| phase | dominant kernel | CUDA events, no profiler | PyTorch Profiler | nsys | "
        "Proton (trace) | Proton (tree, avg) | ncu |"
    )
    md.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        sp = (plain.get(r["phase"]) or {}).get("spread")
        ev = (
            f"{fmt(r['cuda_event_med_us'])} / {fmt(r['cuda_event_min_us'])}"
            + (f" (run medians {sp[0]:.0f}-{sp[1]:.0f})" if sp else "")
        )
        if (
            r["phase"] == "tiny_add_x200"
        ):  # events wrap 200 launches per iteration
            ev = f"({fmt(r['cuda_event_med_us'] / 200 if r['cuda_event_med_us'] else None, 2)} per op incl. launch gap)"
        md.append(
            f"| {r['phase']} | `{r['kernel'][:42]}` | {ev} | "
            f"{fmt(r['torchprof_med_us'])} / {fmt(r['torchprof_min_us'])} | "
            f"{fmt(r['nsys_med_us'])} / {fmt(r['nsys_min_us'])} | "
            f"{fmt(r['proton_trace_med_us'])} / {fmt(r['proton_trace_min_us'])} | "
            f"{fmt(r['proton_tree_avg_us'])} | {ncu_status} |"
        )

    cts = []
    for lab, label in (
        ("plain runs", "plain_1"),
        ("PyTorch Profiler", "torch_profiler"),
        ("nsys", "nsys"),
        ("Proton", "proton"),
    ):
        labels = (
            [f"plain_{i}" for i in (1, 2, 3)]
            if lab == "plain runs"
            else [label]
        )
        vals = [cotenant(a.art, lb) for lb in labels]
        cts.append(
            f"{lab}: "
            + ", ".join(
                f"{fmt(v['mean'], 0)}/{fmt(v['max'], 0)}" if v else "n/a"
                for v in vals
            )
        )
    md.append(
        "\nCo-tenant SM% (mean/max of `nvidia-smi pmon` 1 s samples) during each run: "
        + "; ".join(cts)
        + "."
    )

    clk = []
    for lab, label in (
        ("plain runs", None),
        ("PyTorch Profiler", "torch_profiler"),
        ("nsys", "nsys"),
        ("Proton", "proton"),
    ):
        labels = [f"plain_{i}" for i in (1, 2, 3)] if label is None else [label]
        vals = [clocks(a.art, lb) for lb in labels]
        clk.append(
            f"{lab}: "
            + ", ".join(
                f"{v['sm_mhz']:.0f} MHz/{v['power_w']:.0f} W" if v else "n/a"
                for v in vals
            )
        )
    md.append(
        "\nMedian SM clock / board power (`nvidia-smi dmon`, 1 s samples, whole step incl. "
        "start-up) during each run: " + "; ".join(clk) + "."
    )

    # ---------------- same-run check: tool kernel time vs CUDA events in that process ------
    same = {}
    tpo_ = jload(os.path.join(a.art, "torch_profiler", "overhead.json"))
    nsr_ = jload(os.path.join(a.art, "nsys", "run_summary.json"))
    pr_ = jload(os.path.join(a.art, "proton", "proton_run.json"))
    if tpo_:
        same["PyTorch Profiler"] = (tp, tpo_["phases_profiled"])
    if nsr_:
        same["nsys"] = (ns, nsr_["phases"])
    if pr_ and "phases_trace" in pr_:
        same["Proton (trace)"] = (pt, pr_["phases_trace"])
    md.append(
        "\n### Same-process check: tool's median kernel time vs. CUDA-event median per "
        "iteration recorded in the *same* run (us; difference in %)\n"
    )
    md.append("| phase | " + " | ".join(same) + " |")
    md.append("|---|" + "---|" * len(same))
    rows_same = []
    for ph in [p for p in GEMM_PHASES if p != "tiny_add_x200"]:
        cells = []
        for tool, (kst, phs) in same.items():
            k = (kst.get(ph) or {}).get("med")
            e = (phs.get(ph) or {}).get("event_ms_median")
            e = e * 1e3 if e is not None else None
            if k and e:
                cells.append(f"{k:.1f} vs {e:.1f} ({100 * (k / e - 1):+.1f}%)")
                rows_same.append(
                    {
                        "phase": ph,
                        "tool": tool,
                        "kernel_med_us": k,
                        "event_med_us": e,
                    }
                )
            else:
                cells.append("n/a")
        md.append(f"| {ph} | " + " | ".join(cells) + " |")
    pd.DataFrame(rows_same).to_csv(
        os.path.join(out_dir, "same_run_check.csv"), index=False
    )

    # ---------------- table 2: MLP per-iteration GPU kernel time ----------------
    rows2 = []
    for ph in MLP_PHASES:
        rows2.append(
            {
                "phase": ph,
                "cuda_event_med_ms": (plain.get(ph) or {}).get(
                    "med", float("nan")
                )
                / 1e3,
                "torchprof_ms": (tp.get(ph) or {}).get("sum_all", float("nan"))
                / a.iters
                / 1e3,
                "nsys_ms": (ns.get(ph) or {}).get("sum_all", float("nan"))
                / a.iters
                / 1e3,
                "proton_tree_ms": (ptree.get(ph) or {}).get(
                    "sum_all", float("nan")
                )
                / a.iters
                / 1e3,
                "proton_trace_ms": (pt.get(ph) or {}).get(
                    "sum_all", float("nan")
                )
                / a.iters
                / 1e3,
            }
        )
    t2 = pd.DataFrame(rows2)
    t2.to_csv(os.path.join(out_dir, "mlp_per_iter_ms.csv"), index=False)
    md.append(
        "\n### MLP block: GPU kernel time per iteration (ms, sum of kernel durations / iters)\n"
    )
    md.append(
        "| phase | CUDA events (median iter, no profiler) | PyTorch Profiler | nsys | "
        "Proton tree | Proton trace |"
    )
    md.append("|---|---|---|---|---|---|")
    for r in rows2:
        md.append(
            f"| {r['phase']} | {fmt(r['cuda_event_med_ms'], 3)} | {fmt(r['torchprof_ms'], 3)} | "
            f"{fmt(r['nsys_ms'], 3)} | {fmt(r['proton_tree_ms'], 3)} | "
            f"{fmt(r['proton_trace_ms'], 3)} |"
        )

    # ---------------- table 3: overhead ----------------
    ov = []
    base_tot = (
        statistics.median(r["total_wall_s"] for r in runs) if runs else None
    )
    base_tiny = (
        statistics.median(
            r["phases"]["tiny_add_x200"]["wall_ms_per_iter"] for r in runs
        )
        if runs
        else None
    )

    def add(tool, how, base, tool_s, extra_us, label):
        ct = cotenant(a.art, label) if label else None
        ov.append(
            {
                "tool": tool,
                "how": how,
                "base_s": base,
                "tool_s": tool_s,
                "overhead_pct": (100 * (tool_s / base - 1))
                if (base and tool_s)
                else None,
                "extra_us_per_launch": extra_us,
                "cotenant": f"{fmt(ct['mean'], 0)} / {fmt(ct['max'], 0)}"
                if ct
                else "n/a",
            }
        )

    for i, r in enumerate(runs, 1):
        add(
            f"none (plain run {i})",
            "separate process",
            base_tot,
            r["total_wall_s"],
            (r["phases"]["tiny_add_x200"]["wall_ms_per_iter"] - base_tiny)
            / 200
            * 1e3,
            f"plain_{i}",
        )
    tpo = jload(os.path.join(a.art, "torch_profiler", "overhead.json"))
    if tpo:
        add(
            "PyTorch Profiler (CPU+CUDA, record_shapes)",
            f"in-process, interleaved x{tpo['repeats']}, medians",
            tpo["baseline_median_s"],
            tpo["profiled_wall_s"],
            tpo["tiny_extra_us_per_launch"]["profiler"],
            "torch_profiler",
        )
        add(
            "PyTorch Profiler (+ with_stack)",
            f"in-process, interleaved x{tpo['repeats']}, medians",
            tpo["baseline_median_s"],
            tpo["with_stack_wall_s"],
            tpo["tiny_extra_us_per_launch"]["with_stack"],
            "torch_profiler",
        )
    nsr = jload(os.path.join(a.art, "nsys", "run_summary.json"))
    if nsr:
        add(
            "Nsight Systems (-t cuda,nvtx,osrt,cublas)",
            "separate process vs median plain run",
            base_tot,
            nsr["total_wall_s"],
            (nsr["phases"]["tiny_add_x200"]["wall_ms_per_iter"] - base_tiny)
            / 200
            * 1e3,
            "nsys",
        )
    pr = jload(os.path.join(a.art, "proton", "proton_run.json"))
    if pr and "ab_baseline_wall_s" in pr:
        add(
            "Proton (CUPTI, shadow ctx, hook=triton)",
            "in-process, interleaved x3, medians",
            statistics.median(pr["ab_baseline_wall_s"]),
            statistics.median(pr["ab_proton_wall_s"]),
            pr["tiny_extra_us_per_launch"],
            "proton",
        )
        if "python_context_wall_s" in pr:
            add(
                "Proton (python context)",
                "in-process, single run",
                statistics.median(pr["ab_baseline_wall_s"]),
                pr["python_context_wall_s"],
                None,
                "proton",
            )
    t3 = pd.DataFrame(ov)
    t3.to_csv(os.path.join(out_dir, "overhead.csv"), index=False)
    md.append(
        "\n### Wall time of the measured region (all phases x iters) and per-launch "
        "host overhead (tiny_add_x200: 200 launches of a ~2 us kernel)\n"
    )
    md.append(
        "| tool | how measured | no-tool wall (s) | with-tool wall (s) | overhead | "
        "extra host time per launch (us) | co-tenant SM% mean / max during step |"
    )
    md.append("|---|---|---|---|---|---|---|")
    for r in ov:
        md.append(
            f"| {r['tool']} | {r['how']} | {fmt(r['base_s'], 3)} | {fmt(r['tool_s'], 3)} | "
            f"{fmt(r['overhead_pct'])}% | {fmt(r['extra_us_per_launch'], 2)} | "
            f"{r['cotenant']} |"
        )
    intra = jload(os.path.join(a.art, "proton", "intra_status.json"))
    if intra and "instrumented_median_us" in intra:
        md.append(
            f"\nProton intra-kernel instrumentation: CUDA-event time around one launch "
            f"{intra['uninstrumented_median_us']:.0f} us uninstrumented vs "
            f"{intra['instrumented_median_us']:.0f} us instrumented (includes Proton's "
            f"per-launch profile-buffer handling between the two events)."
        )
    md.append(f"\nNsight Compute status: **{ncu_status}**")
    with open(os.path.join(out_dir, "compare.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))

    # ---------------- figure ----------------
    ph = [p for p in GEMM_PHASES if p != "tiny_add_x200"]
    tools = [
        ("CUDA events (no profiler)", "cuda_event_med_us", "#718096"),
        ("PyTorch Profiler", "torchprof_med_us", "#2b6cb0"),
        ("Nsight Systems", "nsys_med_us", "#38a169"),
        ("Proton (trace)", "proton_trace_med_us", "#d69e2e"),
    ]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    w = 0.2
    sub = t1.set_index("phase").loc[ph]
    for i, (lab, col, c) in enumerate(tools):
        ax.bar(
            [x + (i - 1.5) * w for x in range(len(ph))],
            sub[col] / 1e3,
            w,
            label=lab,
            color=c,
        )
    ax.set_xticks(range(len(ph)))
    ax.set_xticklabels(
        [
            p.replace("gemm_", "")
            .replace("x4096x4096", "^3")
            .replace("x2048x2048", "^3")
            for p in ph
        ],
        rotation=20,
        fontsize=8,
    )
    ax.set_yscale("log")
    ax.set_ylabel("median kernel time per launch (ms, log)")
    ax.set_title(
        "Same GEMM kernels, four measurement paths (each in its own run; shared A800)"
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.art, "images", "cross_tool.png"), dpi=150)


if __name__ == "__main__":
    main()

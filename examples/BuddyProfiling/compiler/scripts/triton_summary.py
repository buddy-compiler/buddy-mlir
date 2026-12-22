#!/usr/bin/env python3
"""Summarise repeated triton_compile_profile.py runs (cold = fresh cache
directory, warm = on-disk cache hit in a new process) as Markdown tables:
medians over repeats of the CompileTimes listener records and call times,
plus the per-tool split of the cold compiles."""

import json
import os
import statistics
import sys
from pathlib import Path


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    data = [json.loads(Path(p).read_text()) for p in runs]
    md = []
    groups = {}
    for d in data:
        groups.setdefault(d["run"].rstrip("0123456789"), []).append(d)

    for g, ds in groups.items():
        md.append(
            f"\n### {g} runs (n={len(ds)}; loadavg: "
            + "; ".join(d["loadavg"].split()[0] for d in ds)
            + ")\n"
        )
        md.append(
            f"import torch+triton: median "
            f"{med([d['import_triton_torch_s'] for d in ds]):.2f} s\n"
        )
        kernels = [r["kernel"] for r in ds[0]["listener"]]
        stages = []
        for r in ds[0]["listener"]:
            for s, _ in r["lowering_stages_us"]:
                if s not in stages:
                    stages.append(s)
        cols = (
            ["kernel", "cache hit", "ir_init (ms)"]
            + [f"{s} (ms)" for s in stages]
            + ["store (ms)", "compile() total (ms)", "python call (ms)"]
        )
        md.append("| " + " | ".join(cols) + " |")
        md.append("|---|---|" + "---:|" * (len(cols) - 2))
        for k in kernels:
            recs = [r for d in ds for r in d["listener"] if r["kernel"] == k]
            calls = [t for d in ds for (n, _desc, t) in d["calls"] if n == k]
            row = [
                k,
                "/".join(sorted({str(r["cache_hit"]) for r in recs})),
                f"{med([r['ir_initialization_us'] for r in recs]) / 1e3:.1f}",
            ]
            for s in stages:
                v = [dict(r["lowering_stages_us"]).get(s) for r in recs]
                v = [x for x in v if x is not None]
                row.append(f"{med(v) / 1e3:.1f}" if v else "-")
            row.append(
                f"{med([r['store_results_us'] for r in recs]) / 1e3:.1f}"
            )
            row.append(f"{med([r['total_us'] for r in recs]) / 1e3:.1f}")
            row.append(f"{1e3 * med(calls):.1f}" if calls else "-")
            md.append("| " + " | ".join(row) + " |")
        extra = sorted(
            {n for d in ds for (n, _x, _t) in d["calls"]} - set(kernels)
        )
        for n in extra:
            ts = [t for d in ds for (m, _x, t) in d["calls"] if m == n]
            md.append(
                f"\n{n}: python call median {1e3 * med(ts):.2f} ms "
                "(in-memory JIT cache, no compile())"
            )

        sub = [s for d in ds for s in d["subprocesses"]]
        if sub:
            md.append(
                "\nExternal tool time per kernel (median over runs, ms):\n"
            )
            tools = []
            for s in sub:
                t = os.path.basename(s["argv"][0])
                t = "launcher-cc" if s["who"] == "driver" else t
                if t not in tools:
                    tools.append(t)
            md.append("| kernel | " + " | ".join(tools) + " | sum tools |")
            md.append("|---|" + "---:|" * (len(tools) + 1))
            for k in kernels:
                cells, tot = [], []
                for t in tools:
                    per_run = []
                    for d in ds:
                        v = sum(
                            s["dur_us"]
                            for s in d["subprocesses"]
                            if s["kernel"] == k
                            and (
                                "launcher-cc"
                                if s["who"] == "driver"
                                else os.path.basename(s["argv"][0])
                            )
                            == t
                        )
                        per_run.append(v)
                    cells.append(f"{med(per_run) / 1e3:.1f}")
                for d in ds:
                    tot.append(
                        sum(
                            s["dur_us"]
                            for s in d["subprocesses"]
                            if s["kernel"] == k and s["who"] == "compiler"
                        )
                    )
                md.append(
                    f"| {k} | "
                    + " | ".join(cells)
                    + f" | {med(tot) / 1e3:.1f} (compiler only) |"
                )
            md.append(
                "\n(triton-shared-opt and buddy-opt appear twice per "
                "kernel; their columns are the sum of both calls.)"
            )
    with open(out, "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

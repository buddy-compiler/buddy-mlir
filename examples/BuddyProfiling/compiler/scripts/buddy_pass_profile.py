#!/usr/bin/env python3
"""Pass-level profiling of the Buddy model "Stage 2" commands recorded by
buddy_stages.py (stages.json): re-runs each tool with the MLIR / LLVM timing
facilities and writes reports plus Chrome traces.

  * every buddy-opt / mlir-opt invocation:
      -mlir-timing -mlir-timing-display=list --mlir-output-format=json
      --profile-actions-to=<entry>_sN.actions.json   (Chrome trace events)
  * the hot MLIR invocation (slowest median wall in stages.json), additionally:
      tree / list text, tree JSON, list JSON x --repeat (median per pass),
      -mlir-disable-threading, -mlir-pass-statistics, single-pass ablations
  * every mlir-translate / buddy-translate: -mlir-timing (list)
  * every llc: -time-passes, --time-trace --time-trace-file=...
  * threading semantics demo on the k3_kernels buddy-opt (many functions):
      tree timing with and without -mlir-disable-threading
"""

import argparse
import gzip
import json
import os
import re
import shlex
import statistics
import subprocess
import time
from pathlib import Path

MLIR_OPT_TOOLS = ("buddy-opt", "mlir-opt")
TRANSLATE_TOOLS = ("mlir-translate", "buddy-translate")


def run(cmd, stderr_path, cwd=None):
    t0 = time.perf_counter()
    with open(stderr_path, "w") as err:
        rc = subprocess.call(
            cmd, stdout=subprocess.DEVNULL, stderr=err, cwd=cwd
        )
    return rc, time.perf_counter() - t0


def with_output(cmd, new_out):
    """Replace the '-o <file>' of a recorded command."""
    cmd = list(cmd)
    i = cmd.index("-o")
    cmd[i + 1] = new_out
    return cmd


def load_json_lenient(path):
    txt = Path(path).read_text()
    # MLIR's JSON timing output is a top-level array; tolerate a trailing
    # comma / partial writes if any.
    txt = re.sub(r",\s*\]", "]", txt)
    return json.loads(txt)


def flatten_tree(nodes, depth=0, out=None):
    out = [] if out is None else out
    for n in nodes:
        if not n:
            continue
        out.append(
            (depth, n["name"], n["wall"]["duration"], n["user"]["duration"])
        )
        flatten_tree(n.get("passes", []), depth + 1, out)
    return out


def parse_time_passes(path):
    """Parse LLVM -time-passes output into {report title: [(name, wall)]}.
    llc prints several TimerGroups: 'Pass execution timing report' (the
    pass manager) and nested groups such as 'Instruction Selection and
    Scheduling' and 'Register Allocation' whose timers run *inside* passes
    of the first report (so they must not be added to it)."""
    reports, title, lines = {}, None, Path(path).read_text().splitlines()
    pat = re.compile(
        r"^\s+([\d.]+) \(\s*[\d.]+%\)\s+([\d.]+) \(\s*[\d.]+%\)"
        r"\s+([\d.]+) \(\s*[\d.]+%\)\s+([\d.]+) \(\s*[\d.]+%\)"
        r"\s+(.+)$"
    )
    for i, line in enumerate(lines):
        if (
            line.startswith("===-")
            and i + 2 < len(lines)
            and lines[i + 2].startswith("===-")
        ):
            title = lines[i + 1].strip()
            reports[title] = []
            continue
        m = pat.match(line)
        if m and title and m.group(5).strip() != "Total":
            reports[title].append((m.group(5).strip(), float(m.group(4))))
    return reports


MLIR_CONTAINERS = re.compile(
    r"^(root|Total|'.*' Pipeline|Pipeline Collection.*)$"
)


def merge_traces(paths_by_label, out_path, label_key="entry"):
    """Merge Chrome traces (array or object form) into one gz file, one pid
    per label."""
    events = []
    for pid, (label, path) in enumerate(paths_by_label, start=1):
        data = load_json_lenient(path)
        evs = data["traceEvents"] if isinstance(data, dict) else data
        for e in evs:
            if e.get("ph") == "M":
                continue
            e = dict(e)
            e["pid"] = pid
            events.append(e)
        events.append(
            {
                "name": "process_name",
                "ph": "M",
                "pid": pid,
                "args": {"name": label},
            }
        )
    with gzip.open(out_path, "wt") as f:
        json.dump({"traceEvents": events}, f)
    return len(events)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--trace-granularity-us", type=int, default=50)
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir)
    os.makedirs(out, exist_ok=True)
    scratch = os.path.join(out, "scratch")
    os.makedirs(scratch, exist_ok=True)

    with open(os.path.join(args.stages_dir, "stages.json")) as f:
        st = json.load(f)
    cmds = [c for group in st["commands"] for c in group]
    for c in cmds:
        c["argv"] = shlex.split(c["cmd"])
        walls = [
            r["wall_s"]
            for r in st["results"]
            if r["entry"] == c["entry"] and r["stage"] == c["stage"]
        ]
        c["median_wall"] = statistics.median(walls)

    md = []  # markdown report
    md.append(
        f"loadavg at start: {Path('/proc/loadavg').read_text().strip()}\n"
    )

    # ---------------------------------------------------------------- MLIR
    mlir_cmds = [c for c in cmds if c["tool"] in MLIR_OPT_TOOLS]
    hot = max(mlir_cmds, key=lambda c: c["median_wall"])
    tag = lambda c: f"{c['entry']}_s{c['stage']}_{c['tool']}"  # noqa: E731

    all_rows, action_traces = [], []
    for c in mlir_cmds:
        jpath = os.path.join(out, f"{tag(c)}.timing_list.json")
        apath = os.path.join(scratch, f"{tag(c)}.actions.json")
        argv = with_output(c["argv"], os.path.join(scratch, "o.mlir"))
        rc, _ = run(
            argv
            + [
                "-mlir-timing",
                "-mlir-timing-display=list",
                "--mlir-output-format=json",
            ],
            jpath,
        )
        assert rc == 0, c["cmd"]
        rc, _ = run(
            argv + [f"--profile-actions-to={apath}"],
            os.path.join(scratch, "actions.stderr"),
        )
        assert rc == 0, c["cmd"]
        action_traces.append((tag(c), apath))
        for row in load_json_lenient(jpath):
            if MLIR_CONTAINERS.match(row["name"]):
                continue
            all_rows.append(
                (c["entry"], c["stage"], row["name"], row["wall"]["duration"])
            )
    n = merge_traces(
        action_traces, os.path.join(out, "mlir_actions_all.trace.json.gz")
    )
    md.append(
        f"MLIR action traces of {len(action_traces)} invocations merged "
        f"into mlir_actions_all.trace.json.gz ({n} events)\n"
    )

    # model-wide pass ranking (sum over all MLIR invocations)
    agg = {}
    for entry, stage, name, wall in all_rows:
        a = agg.setdefault(name, [0.0, 0, set()])
        a[0] += wall
        a[1] += 1
        a[2].add(entry)
    total = sum(v[0] for v in agg.values())
    md.append(
        "\n### Model-wide MLIR pass ranking (sum of wall time over all "
        f"{len(mlir_cmds)} buddy-opt/mlir-opt invocations; list display)"
        "\n"
    )
    md.append("| pass | total wall (s) | % | #invocations | entries |")
    md.append("|---|---:|---:|---:|---|")
    for name, (w, k, ents) in sorted(agg.items(), key=lambda x: -x[1][0])[:15]:
        md.append(
            f"| {name} | {w:.3f} | {100 * w / total:.1f} | {k} | "
            f"{', '.join(sorted(ents))} |"
        )
    md.append(f"\nSum of all MLIR pass timers: {total:.3f} s\n")

    # ---- hot invocation details
    h = tag(hot)
    argv = with_output(hot["argv"], os.path.join(scratch, "o.mlir"))
    md.append(
        f"\n### Hot MLIR invocation: {h} (median wall in stage re-run "
        f"{hot['median_wall']:.3f} s)\n"
    )
    md.append("```\n" + hot["cmd"] + "\n```\n")
    variants = {
        "timing_tree.txt": ["-mlir-timing", "-mlir-timing-display=tree"],
        "timing_list.txt": ["-mlir-timing", "-mlir-timing-display=list"],
        "timing_tree.json": [
            "-mlir-timing",
            "-mlir-timing-display=tree",
            "--mlir-output-format=json",
        ],
        "timing_list_nothreads.txt": [
            "-mlir-disable-threading",
            "-mlir-timing",
            "-mlir-timing-display=list",
        ],
        "pass_statistics.txt": [
            "-mlir-pass-statistics",
            "-mlir-pass-statistics-display=list",
        ],
    }
    for fname, extra in variants.items():
        rc, wall = run(argv + extra, os.path.join(out, f"{h}.{fname}"))
        md.append(
            f"- `{' '.join(extra)}` -> `{h}.{fname}` (rc={rc}, "
            f"process wall {wall:.2f} s, "
            f"{os.path.getsize(os.path.join(out, f'{h}.{fname}'))} B)"
        )
    # hot actions trace kept separately (ungzipped copy is small)
    with (
        open(dict(action_traces)[h], "rb") as src,
        gzip.open(os.path.join(out, f"{h}.actions.trace.json.gz"), "wb") as dst,
    ):
        dst.write(src.read())

    # repeated list JSON -> median per pass
    reps = {}
    for r in range(args.repeat):
        p = os.path.join(scratch, f"{h}.rep{r}.json")
        run(
            argv
            + [
                "-mlir-timing",
                "-mlir-timing-display=list",
                "--mlir-output-format=json",
            ],
            p,
        )
        for row in load_json_lenient(p):
            reps.setdefault(row["name"], []).append(row["wall"]["duration"])
    root = statistics.median(reps["root"])
    reps = {k: v for k, v in reps.items() if not MLIR_CONTAINERS.match(k)}
    md.append(
        f"\nPer-pass wall time of {h}, median of {args.repeat} runs "
        f"(total {root:.3f} s):\n"
    )
    md.append("| pass | median wall (s) | min | max | % of total |")
    md.append("|---|---:|---:|---:|---:|")
    for name, vals in sorted(
        reps.items(), key=lambda x: -statistics.median(x[1])
    )[:10]:
        m = statistics.median(vals)
        md.append(
            f"| {name} | {m:.4f} | {min(vals):.4f} | {max(vals):.4f} | "
            f"{100 * m / root:.1f} |"
        )

    # ablation: which part of the bufferization is expensive?
    abl_start = len(md)
    md.append("\nAblation on the same input (each line = one buddy-opt run):\n")
    md.append("| passes | rc | Total Execution Time (s) |")
    md.append("|---|---:|---:|")
    inp = hot["argv"][1]
    tool = hot["argv"][0]
    for passes in (
        ["-eliminate-empty-tensors"],
        ["-one-shot-bufferize=bufferize-function-boundaries"],
        ["-one-shot-bufferize"],
        [
            "-eliminate-empty-tensors",
            "-empty-tensor-to-alloc-tensor",
            "-one-shot-bufferize=bufferize-function-boundaries",
        ],
    ):
        p = os.path.join(scratch, "ablation.txt")
        rc, _ = run(
            [
                tool,
                inp,
                *passes,
                "-o",
                os.path.join(scratch, "a.mlir"),
                "-mlir-timing",
                "-mlir-timing-display=list",
            ],
            p,
        )
        txt = Path(p).read_text()
        m = re.search(r"Total Execution Time: ([\d.]+)", txt)
        md.append(
            f"| `{' '.join(passes)}` | {rc} | {m.group(1) if m else 'n/a'} |"
        )
    with open(os.path.join(out, f"{h}.ablation.txt"), "w") as f:
        f.write("\n".join(md[abl_start:]) + "\n")

    # ---- threading semantics on a multi-function module (k3_kernels)
    k3 = [c for c in mlir_cmds if c["entry"] == "k3_kernels"]
    if k3:
        c = k3[0]
        argv_k = with_output(c["argv"], os.path.join(scratch, "k.mlir"))
        md.append(
            f"\n### Threading semantics: {tag(c)} "
            f"({Path(c['argv'][1]).read_text().count('func.func')} "
            "func.func in input)\n"
        )
        for label, extra in (
            ("threaded", []),
            ("disable-threading", ["-mlir-disable-threading"]),
        ):
            p = os.path.join(out, f"{tag(c)}.timing_tree_{label}.txt")
            rc, wall = run(
                argv_k + extra + ["-mlir-timing", "-mlir-timing-display=tree"],
                p,
            )
            txt = Path(p).read_text()
            tot = re.search(r"Total Execution Time: ([\d.]+)", txt)
            totline = [
                ln for ln in txt.splitlines() if ln.strip().endswith("Total")
            ]
            md.append(
                f"- {label}: process wall {wall:.3f} s, "
                f"Total Execution Time {tot.group(1) if tot else 'n/a'}"
                f" s; last row `{totline[-1].strip() if totline else ''}`"
            )

    # ---------------------------------------------------------- translate
    md.append("\n### mlir-translate / buddy-translate (-mlir-timing)\n")
    md.append("| entry | tool | Total (s) | translate (s) |")
    md.append("|---|---|---:|---:|")
    for c in [c for c in cmds if c["tool"] in TRANSLATE_TOOLS]:
        p = os.path.join(out, f"{tag(c)}.timing.txt")
        run(
            with_output(c["argv"], os.path.join(scratch, "t.ll"))
            + ["-mlir-timing", "-mlir-timing-display=list"],
            p,
        )
        txt = Path(p).read_text()
        tot = re.search(r"Total Execution Time: ([\d.]+)", txt)
        tr = re.search(r"([\d.]+) \(\s*[\d.]+%\)\s+Translate", txt)
        md.append(
            f"| {c['entry']} | {c['tool']} | "
            f"{tot.group(1) if tot else 'n/a'} | "
            f"{tr.group(1) if tr else 'n/a'} |"
        )

    # ---------------------------------------------------------------- llc
    llc_cmds = [c for c in cmds if c["tool"] == "llc"]
    llc_traces, llc_agg, hot_llc_reports = [], {}, None
    md.append("\n### llc (-time-passes, --time-trace)\n")
    md.append(
        "| entry | process wall (s) | sum of pass timers (s) | top-3 "
        "passes (wall s) |"
    )
    md.append("|---|---:|---:|---|")
    for c in llc_cmds:
        tp = os.path.join(out, f"{tag(c)}.time_passes.txt")
        tt = os.path.join(scratch, f"{tag(c)}.time_trace.json")
        rc, wall = run(
            with_output(c["argv"], os.path.join(scratch, "x.o"))
            + [
                "-time-passes",
                "--time-trace",
                f"--time-trace-file={tt}",
                f"--time-trace-granularity={args.trace_granularity_us}",
            ],
            tp,
        )
        assert rc == 0, c["cmd"]
        llc_traces.append((c["entry"], tt))
        reports = parse_time_passes(tp)
        rows = reports.get("Pass execution timing report", [])
        if c["entry"] == hot["entry"]:
            hot_llc_reports = (tag(c), reports)
        for name, w in rows:
            # strip the '#N' instance suffix for aggregation
            base = re.sub(r" #\d+$", "", name)
            llc_agg[base] = llc_agg.get(base, 0.0) + w
        rows.sort(key=lambda r: -r[1])
        md.append(
            f"| {c['entry']} | {wall:.3f} | {sum(r[1] for r in rows):.3f}"
            f" | " + "; ".join(f"{n} {w:.3f}" for n, w in rows[:3]) + " |"
        )
    n = merge_traces(llc_traces, os.path.join(out, "llc_all.trace.json.gz"))
    md.append(
        f"\nllc time traces merged into llc_all.trace.json.gz ({n} "
        f"events, granularity {args.trace_granularity_us} us)\n"
    )
    tot = sum(llc_agg.values())
    md.append(
        "\nModel-wide llc pass ranking (sum over all llc invocations, "
        "'#N' instances merged):\n"
    )
    md.append("| pass | total wall (s) | % |")
    md.append("|---|---:|---:|")
    for name, w in sorted(llc_agg.items(), key=lambda x: -x[1])[:12]:
        md.append(f"| {name} | {w:.3f} | {100 * w / tot:.1f} |")
    md.append(f"\nSum of all llc pass timers: {tot:.3f} s")
    if hot_llc_reports:
        name, reports = hot_llc_reports
        for title, rows in reports.items():
            if title == "Pass execution timing report" or not rows:
                continue
            rows = sorted(rows, key=lambda r: -r[1])[:6]
            md.append(
                f"\n{name}: nested report '{title}' (timers inside "
                "the passes above): "
                + "; ".join(f"{n} {w:.3f} s" for n, w in rows)
            )
    md.append(f"\nloadavg at end: {Path('/proc/loadavg').read_text().strip()}")

    with open(os.path.join(out, "pass_profile.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

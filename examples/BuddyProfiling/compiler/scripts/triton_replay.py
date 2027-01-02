#!/usr/bin/env python3
"""Re-run the external tool invocations recorded by triton_compile_profile.py
(<run>.json, captured input files) with MLIR/LLVM timing flags, and measure
the fixed per-process cost of each tool on an empty module.

  MLIR tools (triton-shared-opt, buddy-opt, mlir-translate):
      -mlir-timing -mlir-timing-display=list   (+ tree for --tree-kernel)
  opt / llc (buddy-llc):
      -time-passes  --time-trace --time-trace-file=<f>.json
"""

import argparse
import gzip
import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

MLIR_TOOLS = ("triton-shared-opt", "buddy-opt", "mlir-translate")
LLVM_TOOLS = ("opt", "buddy-llc", "llc")


def wall(cmd, stderr=subprocess.DEVNULL, stdin=None):
    t0 = time.perf_counter()
    rc = subprocess.call(
        cmd, stdout=subprocess.DEVNULL, stderr=stderr, stdin=stdin
    )
    return rc, time.perf_counter() - t0


def remap(rec, out_dir, kernel):
    """argv with captured inputs and fresh outputs."""
    argv = list(rec["argv"])
    files = rec["files"]
    out_idx = argv.index("-o") + 1 if "-o" in argv else None
    for i, a in enumerate(argv):
        if i == out_idx:
            argv[i] = os.path.join(
                out_dir, f"{kernel}_{rec['seq']:02d}_out_" + os.path.basename(a)
            )
        elif a in files:
            argv[i] = files[a]
    return argv


def total_exec(path):
    """'Total Execution Time' of the MLIR report, or of LLVM's 'Pass
    execution timing report' (opt also prints an analysis report first)."""
    txt = Path(path).read_text()
    if "Pass execution timing report" in txt:
        txt = txt.split("Pass execution timing report", 1)[1]
    m = re.search(r"Total Execution Time: ([\d.]+)", txt)
    return float(m.group(1)) if m else float("nan")


def top_rows(path, n=4, llvm=False):
    txt = Path(path).read_text()
    if llvm:
        sec = txt.split("Pass execution timing report", 1)[-1]
        sec = sec.split("===-", 2)[1] if sec.count("===-") >= 2 else sec
        pat = re.compile(
            r"^\s+[\d.]+ \(\s*[\d.]+%\)\s+[\d.]+ \(\s*[\d.]+%\)"
            r"\s+[\d.]+ \(\s*[\d.]+%\)\s+([\d.]+) \(\s*[\d.]+%\)"
            r"\s+(\S.*)$",
            re.M,
        )
        rows = [(float(w), name.strip()) for w, name in pat.findall(sec)]
    else:
        rows = [
            (float(w), name.strip())
            for w, name in re.findall(
                r"^\s+(?:[\d.]+ \(\s*[\d.]+%\)\s+)?([\d.]+) \(\s*[\d.]+%\)"
                r"\s+(\S.*)$",
                txt,
                re.M,
            )
        ]
    rows = [
        r
        for r in rows
        if not re.match(
            r"^(root|Total|Rest|'.*' Pipeline|Pipeline Collection.*)$", r[1]
        )
    ]
    rows.sort(key=lambda r: -r[0])
    return rows[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--tree-kernel", default="matmul_rv")
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir)
    os.makedirs(out, exist_ok=True)
    with open(args.run_json) as f:
        run = json.load(f)
    md = [f"loadavg at start: {Path('/proc/loadavg').read_text().strip()}\n"]

    # fixed per-process cost: each tool on an empty module / empty IR
    empty_mlir = os.path.join(out, "empty.mlir")
    Path(empty_mlir).write_text("module {}\n")
    empty_ll = os.path.join(out, "empty.ll")
    Path(empty_ll).write_text("")
    tools = {}
    for rec in run["subprocesses"]:
        if rec["who"] == "compiler":
            tools.setdefault(os.path.basename(rec["argv"][0]), rec["argv"][0])
    md.append(
        "### Fixed cost per tool process (empty input, median of "
        f"{args.repeat})\n"
    )
    md.append("| tool | median wall (ms) | min (ms) |")
    md.append("|---|---:|---:|")
    floor = {}
    for name, exe in tools.items():
        if name in MLIR_TOOLS:
            cmd = [exe, empty_mlir, "-o", os.devnull]
            if name == "mlir-translate":
                cmd.insert(2, "--mlir-to-llvmir")
        elif name == "opt":
            cmd = [exe, "-O3", "-S", empty_ll, "-o", os.devnull]
        else:  # llc
            cmd = [
                exe,
                empty_ll,
                "-filetype=obj",
                "-mtriple=riscv64-unknown-linux-gnu",
                "-o",
                os.devnull,
            ]
        ws = [wall(cmd)[1] for _ in range(args.repeat)]
        floor[name] = statistics.median(ws)
        md.append(f"| {name} | {1e3 * floor[name]:.1f} | {1e3 * min(ws):.1f} |")

    md.append(
        "\n### Replayed tool invocations (process wall = median of "
        f"{args.repeat} plain re-runs; pass timers from one timed run)\n"
    )
    md.append(
        "| kernel | # | tool | recorded wall in compile (ms) | replay "
        "process wall (ms) | empty-input floor (ms) | timer total (ms) | "
        "top passes (ms) |"
    )
    md.append("|---|---:|---|---:|---:|---:|---:|---|")
    traces = []
    for rec in run["subprocesses"]:
        if rec["who"] != "compiler":
            continue
        kernel = rec["kernel"]
        name = os.path.basename(rec["argv"][0])
        argv = remap(rec, out, kernel)
        ws = []
        for _ in range(args.repeat):
            rc, w = wall(argv)
            assert rc == 0, " ".join(argv)
            ws.append(w)
        rep = os.path.join(out, f"{kernel}_{rec['seq']:02d}_{name}.timing.txt")
        if name in MLIR_TOOLS:
            flags = ["-mlir-timing", "-mlir-timing-display=list"]
            with open(rep, "w") as f:
                rc, _ = wall(argv + flags, stderr=f)
            if kernel == args.tree_kernel and name != "mlir-translate":
                tr = rep.replace(".timing.txt", ".timing_tree.txt")
                with open(tr, "w") as f:
                    wall(
                        argv + ["-mlir-timing", "-mlir-timing-display=tree"],
                        stderr=f,
                    )
            rows, llvm = top_rows(rep), False
        else:
            tt = os.path.join(
                out, f"{kernel}_{rec['seq']:02d}_{name}.time_trace.json"
            )
            flags = [
                "-time-passes",
                "--time-trace",
                f"--time-trace-file={tt}",
                "--time-trace-granularity=10",
            ]
            with open(rep, "w") as f:
                rc, _ = wall(argv + flags, stderr=f)
            traces.append((f"{kernel}:{name}", tt))
            rows, llvm = top_rows(rep, llvm=True), True
        assert rc == 0, " ".join(argv + flags)
        md.append(
            f"| {kernel} | {rec['seq']} | {name} | {rec['dur_us'] / 1e3:.1f} | "
            f"{1e3 * statistics.median(ws):.1f} | {1e3 * floor[name]:.1f} | "
            f"{1e3 * total_exec(rep):.1f} | "
            + "; ".join(f"{n} {1e3 * w:.1f}" for w, n in rows)
            + " |"
        )

    # merge LLVM time traces (opt + llc) into one Perfetto-loadable file
    events = []
    for pid, (label, path) in enumerate(traces, start=1):
        for e in json.loads(Path(path).read_text())["traceEvents"]:
            if e.get("ph") == "M":
                continue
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
    with gzip.open(
        os.path.join(out, "triton_llvm_all.trace.json.gz"), "wt"
    ) as f:
        json.dump({"traceEvents": events}, f)
    md.append(
        f"\nopt/llc time traces merged: triton_llvm_all.trace.json.gz "
        f"({len(events)} events)"
    )
    md.append(f"\nloadavg at end: {Path('/proc/loadavg').read_text().strip()}")
    with open(os.path.join(out, "replay.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

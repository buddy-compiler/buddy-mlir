#!/usr/bin/env python3
"""Turn the .ninja_log of the last build session into
  (1) a Chrome trace-event JSON (one lane per concurrently running edge), and
  (2) a Markdown stage table for the targets that match --filter.

ninja log v5 lines: <start_ms> <end_ms> <mtime_ns> <output> <cmdhash>.
Start/end are relative to the start of *that* ninja invocation; the log is
append-only, so the last session is picked by the restat mtime: an edge of
the last session wrote its output after (last_mtime - last_end_ms).
Edges with several outputs appear once per output and share start/end/hash;
they are merged into one event.
"""

import argparse
import json
import os
from pathlib import Path


def load(path):
    rows = []
    with open(path) as f:
        header = f.readline().strip()
        if not header.startswith("# ninja log v"):
            raise SystemExit(f"not a ninja log: {header}")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 5:
                continue
            start, end, mtime, out, h = parts
            rows.append((int(start), int(end), int(mtime), out, h))
    return header, rows


def last_session(rows):
    last = rows[-1]
    session_start_ns = last[2] - last[1] * 1_000_000
    # 2 s slack for clock granularity / restat
    return [r for r in rows if r[2] >= session_start_ns - 2_000_000_000]


def merge_edges(rows):
    edges = {}
    for start, end, _mtime, out, h in rows:
        key = (start, end, h)
        edges.setdefault(key, []).append(out)
    merged = []
    for (start, end, _h), outs in edges.items():
        # keep log order, relative spellings first (absolute duplicates last)
        outs = list(
            dict.fromkeys(o for o in outs if not o.startswith("/"))
        ) + list(dict.fromkeys(o for o in outs if o.startswith("/")))
        merged.append({"start": start, "end": end, "outputs": outs})
    merged.sort(key=lambda e: (e["start"], e["end"]))
    return merged


def assign_lanes(edges):
    lanes = []  # end time of the last edge in each lane
    for e in edges:
        for i, lane_end in enumerate(lanes):
            if lane_end <= e["start"]:
                lanes[i] = e["end"]
                e["lane"] = i
                break
        else:
            lanes.append(e["end"])
            e["lane"] = len(lanes) - 1
    return edges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ninja_log")
    ap.add_argument("--trace", required=True, help="output Chrome trace JSON")
    ap.add_argument("--table", required=True, help="output Markdown table")
    ap.add_argument(
        "--filter",
        default="models/deepseek_r1",
        help="substring of outputs listed in the table",
    )
    args = ap.parse_args()

    header, rows = load(args.ninja_log)
    edges = assign_lanes(merge_edges(last_session(rows)))
    events = []
    for e in edges:
        name = os.path.basename(e["outputs"][0])
        nrel = len([o for o in e["outputs"] if not o.startswith("/")])
        if nrel > 1:
            name += f" (+{nrel - 1} outputs)"
        events.append(
            {
                "name": name,
                "cat": "ninja",
                "ph": "X",
                "pid": 1,
                "tid": e["lane"],
                "ts": e["start"] * 1000,
                "dur": (e["end"] - e["start"]) * 1000,
                "args": {"outputs": e["outputs"][:8]},
            }
        )
    events.append(
        {
            "name": "process_name",
            "ph": "M",
            "pid": 1,
            "args": {"name": "ninja (last build session)"},
        }
    )
    with open(args.trace, "w") as f:
        json.dump({"traceEvents": events, "displayTimeUnit": "ms"}, f)

    sel = [e for e in edges if any(args.filter in o for o in e["outputs"])]
    span = max(e["end"] for e in edges) - min(e["start"] for e in edges)
    with open(args.table, "w") as f:
        f.write(
            f"Source: {header}; last session = {len(edges)} edges, "
            f"wall {span / 1000:.2f} s\n\n"
        )
        f.write("| start (s) | end (s) | dur (s) | edge (first output) |\n")
        f.write("|---:|---:|---:|---|\n")
        for e in sel:
            out = e["outputs"][0]
            short = out.split(args.filter, 1)[-1].lstrip("/") or out
            nrel = len([o for o in e["outputs"] if not o.startswith("/")])
            if nrel > 1:
                short += f" (+{nrel - 1} more outputs of the same edge)"
            f.write(
                f"| {e['start'] / 1000:.2f} | {e['end'] / 1000:.2f} | "
                f"{(e['end'] - e['start']) / 1000:.2f} | {short} |\n"
            )
    print(Path(args.table).read_text())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Load the compiler traces produced by this experiment into Perfetto's
trace_processor (pip package `perfetto`) and rank passes / tools / Python
functions with SQL. Every query and its result is written to
<out-dir>/perfetto_sql.md (and one CSV per query).

Traces (Chrome JSON, optionally gzipped):
  llc      : Buddy model, 6 llc runs merged    (--time-trace; RunPass slices)
  mlir     : Buddy model, all buddy-opt/mlir-opt runs merged
             (--profile-actions-to; pass-execution / apply-pattern slices)
  ninja    : Buddy model build, last ninja session (.ninja_log)
  triton   : Triton-RISCV cold compile (stage + external-tool slices)
  tritonllvm: Triton opt + llc runs merged     (--time-trace)
  frontend : Buddy import_model.py, py-spy chrometrace (Python stacks)
"""

import argparse
import csv
import os
import time

from perfetto.trace_processor import TraceProcessor

SELF = """(s.dur - IFNULL((SELECT SUM(c.dur) FROM slice c
                         WHERE c.parent_id = s.id), 0))"""

QUERIES = {
    "llc": [
        (
            "Passes ranked by total duration (llc --time-trace, RunPass slices, "
            "all 6 llc invocations)",
            """SELECT EXTRACT_ARG(arg_set_id, 'args.detail') AS pass,
                   COUNT(*) AS n, ROUND(SUM(dur) / 1e6, 2) AS total_ms,
                   ROUND(MAX(dur) / 1e6, 2) AS max_ms
            FROM slice WHERE name = 'RunPass'
            GROUP BY pass ORDER BY total_ms DESC LIMIT 12""",
        ),
        (
            "Per llc process: wall of the codegen pipeline (OptModule / "
            "CodeGen slices)",
            """SELECT p.name AS process, s.name, ROUND(SUM(s.dur) / 1e6, 1) AS ms
            FROM slice s JOIN thread_track tt ON s.track_id = tt.id
            JOIN thread USING (utid) JOIN process p USING (upid)
            WHERE s.depth = 0 AND s.name NOT LIKE 'Total %'
            GROUP BY p.name, s.name ORDER BY ms DESC LIMIT 12""",
        ),
    ],
    "mlir": [
        (
            "MLIR passes ranked by total duration (action profile, "
            "pass-execution slices, all MLIR invocations of the model)",
            """SELECT STR_SPLIT(EXTRACT_ARG(arg_set_id, 'args.desc'), '`', 3)
                     AS pass,
                   COUNT(*) AS n, ROUND(SUM(dur) / 1e6, 2) AS total_ms
            FROM slice WHERE name = 'pass-execution'
            GROUP BY pass ORDER BY total_ms DESC LIMIT 10""",
        ),
        (
            "MLIR tool invocations ranked by time inside pass-execution "
            "actions (one Perfetto process per invocation)",
            """SELECT p.name AS invocation, COUNT(*) AS passes,
                   ROUND(SUM(s.dur) / 1e6, 1) AS ms
            FROM slice s JOIN thread_track tt ON s.track_id = tt.id
            JOIN thread USING (utid) JOIN process p USING (upid)
            WHERE s.name = 'pass-execution' AND s.depth = 0
            GROUP BY p.name ORDER BY ms DESC LIMIT 6""",
        ),
        (
            "Self time by action kind (time not covered by nested actions)",
            f"""SELECT s.name, COUNT(*) AS n,
                    ROUND(SUM({SELF}) / 1e6, 2) AS self_ms
             FROM slice s GROUP BY s.name ORDER BY self_ms DESC LIMIT 6""",
        ),
        (
            "Most expensive rewrite patterns (apply-pattern actions)",
            """SELECT SUBSTR(EXTRACT_ARG(arg_set_id, 'args.desc'), 1, 110)
                     AS pattern,
                   COUNT(*) AS n, ROUND(SUM(dur) / 1e6, 2) AS total_ms
            FROM slice WHERE name = 'apply-pattern'
            GROUP BY pattern ORDER BY total_ms DESC LIMIT 6""",
        ),
    ],
    "ninja": [
        (
            "Build edges of the model build ranked by duration (ninja log)",
            """SELECT name, ROUND(dur / 1e9, 2) AS dur_s,
                   ROUND(ts / 1e9, 2) AS start_s
            FROM slice ORDER BY dur DESC LIMIT 8""",
        ),
    ],
    "triton": [
        (
            "Triton-RISCV cold compile: backend stages (sum over 4 compiles)",
            """SELECT name, COUNT(*) AS n, ROUND(SUM(dur) / 1e6, 1) AS total_ms
            FROM slice WHERE name LIKE 'stage:%'
            GROUP BY name ORDER BY total_ms DESC""",
        ),
        (
            "Triton-RISCV cold compile: external tools ranked by total duration",
            """SELECT name, COUNT(*) AS n, ROUND(SUM(dur) / 1e6, 1) AS total_ms,
                   ROUND(AVG(dur) / 1e6, 1) AS avg_ms
            FROM slice WHERE category = 'subprocess'
            GROUP BY name ORDER BY total_ms DESC""",
        ),
        (
            "Python-side share of each kernel call (call minus tool time)",
            """SELECT c.name, ROUND(c.dur / 1e6, 1) AS call_ms,
                   ROUND(IFNULL(SUM(t.dur), 0) / 1e6, 1) AS tools_ms,
                   ROUND((c.dur - IFNULL(SUM(t.dur), 0)) / 1e6, 1)
                     AS python_ms
            FROM slice c LEFT JOIN slice t
              ON t.category = 'subprocess' AND t.ts >= c.ts
             AND t.ts + t.dur <= c.ts + c.dur
            WHERE c.name LIKE 'call:%'
            GROUP BY c.id ORDER BY c.ts""",
        ),
    ],
    "tritonllvm": [
        (
            "Triton opt/llc passes ranked by self time (llc: RunPass slices "
            "keyed by args.detail; opt new PM: slice name = pass, args.detail = "
            "function). Self time avoids double counting nested pass managers",
            f"""SELECT CASE WHEN s.name = 'RunPass'
                         THEN EXTRACT_ARG(s.arg_set_id, 'args.detail')
                         ELSE s.name END AS pass,
                    COUNT(*) AS n, ROUND(SUM(s.dur) / 1e6, 2) AS total_ms,
                    ROUND(SUM({SELF}) / 1e6, 2) AS self_ms
             FROM slice s
             WHERE s.name NOT LIKE 'Total %'
             GROUP BY pass ORDER BY self_ms DESC LIMIT 12""",
        ),
    ],
    "frontend": [
        (
            "Buddy frontend (import_model.py): Python functions ranked by "
            "inclusive sampled time (py-spy, 25 Hz)",
            """SELECT name, EXTRACT_ARG(arg_set_id, 'args.filename') AS file,
                   ROUND(SUM(dur) / 1e9, 2) AS incl_s, MIN(depth) AS depth
            FROM slice
            WHERE depth BETWEEN 1 AND 6
            GROUP BY name, file ORDER BY incl_s DESC LIMIT 14""",
        ),
        (
            "Buddy frontend: functions ranked by self (exclusive) sampled time",
            f"""SELECT s.name,
                    SUBSTR(EXTRACT_ARG(s.arg_set_id, 'args.filename'), -60)
                      AS file,
                    ROUND(SUM({SELF}) / 1e9, 2) AS self_s
             FROM slice s GROUP BY s.name, file
             ORDER BY self_s DESC LIMIT 12""",
        ),
    ],
}


def md_table(rows, cols):
    out = [
        "| " + " | ".join(cols) + " |",
        "|" + "|".join("---" for _ in cols) + "|",
    ]
    for r in rows:
        out.append(
            "| "
            + " | ".join(str(r[c]).replace("|", "\\|") for c in cols)
            + " |"
        )
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    for k in QUERIES:
        ap.add_argument(f"--{k}", default=None)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    md = ["# Perfetto trace_processor SQL on compiler traces\n"]
    for key, queries in QUERIES.items():
        path = getattr(args, key)
        if not path:
            continue
        t0 = time.time()
        tp = TraceProcessor(trace=path)
        md.append(
            f"\n## `{os.path.basename(path)}` ({key}; loaded in "
            f"{time.time() - t0:.1f} s)\n"
        )
        n = next(iter(tp.query("SELECT COUNT(*) AS n FROM slice"))).n
        md.append(f"{n} slices\n")
        for i, (title, sql) in enumerate(queries):
            rows = [dict(r.__dict__) for r in tp.query(sql)]
            cols = list(rows[0].keys()) if rows else []
            with open(
                os.path.join(args.out_dir, f"{key}_q{i}.csv"), "w", newline=""
            ) as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)
            md.append(
                f"\n### {title}\n\n```sql\n{' '.join(sql.split())}\n```\n"
            )
            md.append(md_table(rows, cols) if rows else "(no rows)")
        tp.close()
    with open(os.path.join(args.out_dir, "perfetto_sql.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

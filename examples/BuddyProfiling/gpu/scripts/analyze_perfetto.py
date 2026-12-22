#!/usr/bin/env python3
"""Load the Kineto JSON trace into Perfetto trace_processor and find the hotspot with SQL.

The `perfetto` Python package downloads a prebuilt trace_processor_shell on first use
(or uses --bin). Output: perfetto_queries.txt plus one CSV per query.
"""

import argparse
import os
import time

from perfetto.trace_processor import TraceProcessor, TraceProcessorConfig

PHASE_KERNELS = """
        WITH k AS (
          SELECT s.ts, s.dur, s.name, extract_arg(s.arg_set_id, 'args.correlation') AS corr,
            CASE WHEN s.name LIKE 'matmul_%' THEN 'triton_gemm'
                 WHEN s.name LIKE 'triton_%' THEN 'inductor_fused'
                 WHEN s.name LIKE '%gemm%' OR s.name LIKE '%cutlass%' OR s.name LIKE '%xmma%'
                   THEN 'cublas_gemm'
                 WHEN s.name LIKE '%elementwise%' THEN 'elementwise'
                 ELSE 'other' END AS cls
          FROM slice s WHERE s.category = 'kernel'),
        l AS (SELECT s.ts, s.track_id, extract_arg(s.arg_set_id, 'args.correlation') AS corr
              FROM slice s WHERE s.category IN ('cuda_runtime', 'cuda_driver')),
        p AS (SELECT name AS phase, ts, dur, track_id FROM slice
              WHERE category = 'user_annotation'
                AND (name LIKE 'mlp_%' OR name LIKE 'gemm_%' OR name LIKE 'tiny_%')),
        kp AS (SELECT p.phase, k.* FROM k JOIN l USING (corr)
               JOIN p ON l.track_id = p.track_id AND l.ts BETWEEN p.ts AND p.ts + p.dur)
"""

QUERIES = {
    # 1. which GPU kernels dominate (all phases together)
    "top_kernels": """
        SELECT s.name AS kernel, COUNT(*) AS n, ROUND(SUM(s.dur)/1e6, 3) AS total_ms,
               ROUND(AVG(s.dur)/1e3, 1) AS avg_us, ROUND(MAX(s.dur)/1e3, 1) AS max_us
        FROM slice s WHERE s.category = 'kernel'
        GROUP BY s.name ORDER BY SUM(s.dur) DESC LIMIT 15""",
    # 2. busy time per track (CPU threads vs. GPU stream)
    "per_track": """
        SELECT p.name AS process, t.name AS thread, t.tid AS tid, s.category AS category,
               COUNT(*) AS n, ROUND(SUM(s.dur)/1e6, 3) AS total_ms
        FROM slice s JOIN thread_track tt ON s.track_id = tt.id
        JOIN thread t USING (utid) LEFT JOIN process p USING (upid)
        WHERE s.depth = 0
        GROUP BY s.track_id, s.category ORDER BY SUM(s.dur) DESC LIMIT 20""",
    # 3. GPU kernel time per phase, split by kernel class. Kernels are attributed to the
    #    CPU-side record_function phase through the CUPTI correlation id stored in the args
    #    table (kernel <-> cudaLaunchKernel/cuLaunchKernelEx), so nesting does not matter.
    "phase_breakdown": PHASE_KERNELS
    + """
        SELECT phase, cls, COUNT(*) AS n_kernels, ROUND(SUM(dur)/1e6, 3) AS kernel_ms
        FROM kp WHERE phase LIKE 'mlp_%'
        GROUP BY phase, cls ORDER BY phase, kernel_ms DESC""",
    # 4. the unfused MLP: per-kernel cost (the hotspot)
    "mlp_unfused_kernels": PHASE_KERNELS
    + """
        SELECT name AS kernel, cls, COUNT(*) AS n, ROUND(SUM(dur)/1e6, 3) AS total_ms,
               ROUND(AVG(dur)/1e3, 1) AS avg_us
        FROM kp WHERE phase = 'mlp_unfused'
        GROUP BY name ORDER BY SUM(dur) DESC""",
    # 4b. per-phase median-free summary of every phase (input for cross-tool comparison)
    "phase_kernel_stats": PHASE_KERNELS
    + """
        SELECT phase, name AS kernel, COUNT(*) AS n, ROUND(AVG(dur)/1e3, 2) AS avg_us,
               ROUND(MIN(dur)/1e3, 2) AS min_us, ROUND(MAX(dur)/1e3, 2) AS max_us
        FROM kp GROUP BY phase, name ORDER BY phase, SUM(dur) DESC""",
    # 5. GPU busy share of each phase's GPU-side span (launch-bound or not?). Uses Kineto's
    #    gpu_user_annotation slices; note Kineto emits them only for the innermost
    #    record_function, so mlp_compiled (which wraps Inductor's own annotation) is absent.
    "gpu_busy_vs_span": """
        WITH a AS (SELECT name AS phase, ts, dur FROM slice
                   WHERE category = 'gpu_user_annotation'
                     AND (name LIKE 'mlp_%' OR name LIKE 'tiny_%'))
        SELECT a.phase, ROUND(a.dur/1e6, 3) AS span_ms,
               ROUND(SUM(k.dur)/1e6, 3) AS kernel_busy_ms,
               ROUND(100.0 * SUM(k.dur) / a.dur, 1) AS busy_pct
        FROM a JOIN slice k ON k.category = 'kernel'
             AND k.ts >= a.ts AND k.ts + k.dur <= a.ts + a.dur
        GROUP BY a.phase ORDER BY a.phase""",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--out", default="artifacts/perfetto")
    ap.add_argument("--bin", default=os.environ.get("TRACE_PROCESSOR_BIN"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.perf_counter()
    cfg = TraceProcessorConfig(bin_path=a.bin) if a.bin else None
    tp = (
        TraceProcessor(trace=a.trace, config=cfg)
        if cfg
        else TraceProcessor(trace=a.trace)
    )
    t_load = time.perf_counter() - t0
    with open(os.path.join(a.out, "perfetto_queries.txt"), "w") as fh:
        fh.write(
            f"# trace: {os.path.basename(a.trace)}  load+parse time: {t_load:.2f} s\n"
        )
        for name, sql in QUERIES.items():
            t1 = time.perf_counter()
            df = tp.query(sql).as_pandas_dataframe()
            dt = time.perf_counter() - t1
            df.to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
            fh.write(f"\n## {name}  ({dt * 1e3:.0f} ms)\n{sql.strip()}\n\n")
            fh.write(df.to_string(index=False, max_colwidth=110) + "\n")
            print(f"## {name}\n" + df.to_string(index=False, max_colwidth=110))
    tp.close()


if __name__ == "__main__":
    main()

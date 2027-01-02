#!/usr/bin/env python3
"""Load traces recorded on the K3 into Perfetto trace_processor and query them with SQL.
  pf_query.py demo <trace_demo.pftrace>     Perfetto SDK track-event trace (slices + PMU args + counter)
  pf_query.py perf <perf_script.txt>        `perf script` text output (trace_processor's perf text importer)
Needs `pip install perfetto` (downloads trace_processor_shell; needs glibc >= 2.34 on x86-64)."""

import sys

from perfetto.trace_processor import TraceProcessor


def show(tp, title, q):
    print(f"\n-- {title}\n{q.strip()}")
    rows = list(tp.query(q))
    if not rows:
        print("(no rows)")
        return
    cols = list(rows[0].__dict__.keys())
    print(" | ".join(cols))
    for r in rows:
        print(
            " | ".join(
                f"{v:.4g}" if isinstance(v, float) else str(v)
                for v in r.__dict__.values()
            )
        )


mode, path = sys.argv[1], sys.argv[2]
tp = TraceProcessor(trace=path)
if mode == "demo":
    show(tp, "threads", "select utid, tid, name from thread order by tid")
    show(
        tp,
        "slices per name (all threads)",
        """
        select name, category, count(*) as n, round(sum(dur) / 1e6, 2) as total_ms, round(avg(dur) / 1e3, 1) as avg_us
        from slice group by name, category order by total_ms desc""",
    )
    show(
        tp,
        "PMU args per kernel slice -> IPC (debug annotations written by the app)",
        """
        select name, count(*) as n,
               sum(extract_arg(arg_set_id, 'debug.cycles')) as cycles,
               sum(extract_arg(arg_set_id, 'debug.instructions')) as instructions,
               round(1.0 * sum(extract_arg(arg_set_id, 'debug.instructions')) /
                     sum(extract_arg(arg_set_id, 'debug.cycles')), 3) as ipc,
               round(sum(dur) / 1e6, 2) as total_ms
        from slice where category = 'kernel' and name like 'k_%' group by name order by total_ms desc""",
    )
    show(
        tp,
        "barrier wait per thread (load imbalance)",
        """
        select t.tid, round(sum(s.dur) / 1e6, 2) as barrier_ms, count(*) as n
        from slice s join thread_track tt on s.track_id = tt.id join thread t using (utid)
        where s.name = 'barrier_wait' group by t.tid order by t.tid""",
    )
    show(
        tp,
        "nesting: decode_step -> kernels (depth)",
        """
        select depth, count(*) as n from slice group by depth order by depth""",
    )
    show(
        tp,
        "counter track",
        """
        select t.name, count(*) as n, round(avg(c.value), 1) as avg, round(min(c.value), 1) as min, round(max(c.value), 1) as max
        from counter c join counter_track t on c.track_id = t.id group by t.name""",
    )
else:
    show(
        tp,
        "samples imported",
        "select count(*) as samples from cpu_profile_stack_sample",
    )
    show(
        tp,
        "top leaf frames",
        """
        select f.name, count(*) as samples
        from cpu_profile_stack_sample s
        join stack_profile_callsite c on s.callsite_id = c.id
        join stack_profile_frame f on c.frame_id = f.id
        group by f.name order by samples desc limit 12""",
    )
    show(
        tp,
        "samples per thread",
        """
        select t.tid, count(*) as samples from cpu_profile_stack_sample s join thread t using (utid)
        group by t.tid order by t.tid""",
    )
tp.close()

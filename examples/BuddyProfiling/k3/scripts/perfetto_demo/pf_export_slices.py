#!/usr/bin/env python3
"""Export the slices of a .pftrace (via trace_processor SQL) to CSV for plotting: ts_ns,dur_ns,tid,depth,name"""

import sys

from perfetto.trace_processor import TraceProcessor

tp = TraceProcessor(trace=sys.argv[1])
q = """select s.ts, s.dur, t.tid, s.depth, s.name from slice s
       join thread_track tt on s.track_id = tt.id join thread t using (utid) order by s.ts"""
with open(sys.argv[2], "w") as o:
    o.write("ts_ns,dur_ns,tid,depth,name\n")
    for r in tp.query(q):
        o.write(f"{r.ts},{r.dur},{r.tid},{r.depth},{r.name}\n")
tp.close()

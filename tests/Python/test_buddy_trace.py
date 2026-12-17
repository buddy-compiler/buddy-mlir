# RUN: %PYTHON %s buddy-opt 2>&1 | FileCheck %s
#
# End-to-end test for runtime/trace/BuddyTrace.c with buddy-opt
# -convert-trace-to-llvm="cycle-trace":
# 1. Disabled (unset or empty BUDDY_TRACE): produces no output file.
# 2. Enabled (BUDDY_TRACE=<file>): produces valid Chrome-Trace JSON with
#    nested id_path events and per-thread tid isolation across pthreads.

import json
import os
import shutil
import subprocess
import sys
import tempfile

from Inputs.runtime_test_utils import llc_target_args

SRC = os.environ.get("BUDDY_SRC_ROOT") or os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
sys.path.insert(0, os.path.join(SRC, "tools", "buddy-codegen"))
import compile_pipeline  # noqa: E402

MLIR = """
module {
  func.func @kernel(%arg0: memref<2x2xf32>) {
    buddy_trace.start {id = 1 : i64, id_path = [1], tag = "outer"}
    buddy_trace.start {id = 2 : i64, id_path = [1, 2], tag = "inner"}
    %0 = buddy_trace.end %arg0 {id = 2 : i64, id_path = [1, 2], tag = "inner"} : memref<2x2xf32>
    %1 = buddy_trace.end %0 {id = 1 : i64, id_path = [1], tag = "outer"} : memref<2x2xf32>
    return
  }
}
"""

DRIVER = r"""
#include <pthread.h>
#include <stdint.h>
#include <unistd.h>

typedef struct {
  float *allocated;
  float *aligned;
  intptr_t offset;
  intptr_t sizes[2];
  intptr_t strides[2];
} MemRef2D;

extern void _mlir_ciface_kernel(MemRef2D *buf);

static void *worker(void *arg) {
  (void)arg;
  float data[4] = {0.0f, 1.0f, 2.0f, 3.0f};
  MemRef2D buf = {data, data, 0, {2, 2}, {2, 1}};
  for (int i = 0; i < 2; ++i) {
    _mlir_ciface_kernel(&buf);
    usleep(500);
  }
  return NULL;
}

int main(void) {
  pthread_t t1, t2;
  pthread_create(&t1, NULL, worker, NULL);
  pthread_create(&t2, NULL, worker, NULL);
  pthread_join(t1, NULL);
  pthread_join(t2, NULL);
  return 0;
}
"""

buddy_opt = sys.argv[1] if len(sys.argv) > 1 else shutil.which("buddy-opt")
mlir_translate = shutil.which("mlir-translate")
llc = shutil.which("llc")
cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")

with tempfile.TemporaryDirectory() as work:

    def p(name):
        return os.path.join(work, name)

    passes = [
        "-convert-trace-to-llvm=cycle-trace",
        *compile_pipeline.lower_to_llvm(arena=False),
    ]
    lowered_mlir = subprocess.run(
        [buddy_opt, *passes],
        input=MLIR,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    llvm_ir = subprocess.run(
        [mlir_translate, "-mlir-to-llvmir"],
        input=lowered_mlir,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    with open(p("kernel.ll"), "w") as f:
        f.write(llvm_ir)

    subprocess.run(
        [llc, "-filetype=obj", "-relocation-model=pic"]
        + llc_target_args()
        + [p("kernel.ll"), "-o", p("kernel.o")],
        check=True,
    )
    with open(p("driver.c"), "w") as f:
        f.write(DRIVER)

    subprocess.run(
        [
            cc,
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            p("driver.c"),
            p("kernel.o"),
            os.path.join(SRC, "runtime", "trace", "BuddyTrace.c"),
            "-lpthread",
            "-o",
            p("run_trace"),
        ],
        check=True,
    )

    # 1. Disabled when BUDDY_TRACE is unset or empty.
    env_unset = dict(os.environ)
    env_unset.pop("BUDDY_TRACE", None)
    subprocess.run([p("run_trace")], env=env_unset, check=True)

    trace_path = p("trace.json")
    env_empty = dict(os.environ)
    env_empty["BUDDY_TRACE"] = ""
    subprocess.run([p("run_trace")], env=env_empty, check=True)
    assert not os.path.exists(trace_path)
    print("disabled: zero output")
    # CHECK: disabled: zero output

    # 2. Enabled: verify JSON structure, nested id_path, and multi-thread tid.
    env_on = dict(os.environ)
    env_on["BUDDY_TRACE"] = trace_path
    subprocess.run([p("run_trace")], env=env_on, check=True)
    assert os.path.exists(trace_path)

    with open(trace_path) as f:
        data = json.load(f)

    events = data["traceEvents"]
    assert len(events) == 16, f"expected 16 events, got {len(events)}"

    by_tid = {}
    for ev in events:
        assert ev["cat"] == "buddy_trace"
        assert ev["ph"] in ("B", "E")
        assert ev["ts"] >= 0.0
        assert (
            "id" in ev["args"]
            and "depth" in ev["args"]
            and "path" in ev["args"]
        )
        by_tid.setdefault(ev["tid"], []).append(ev)

    assert len(by_tid) == 2, f"expected 2 distinct tids, got {len(by_tid)}"

    for tid, tevs in by_tid.items():
        assert len(tevs) == 8
        stack = []
        prev_ts = -1.0
        for ev in tevs:
            assert ev["ts"] >= prev_ts
            prev_ts = ev["ts"]
            if ev["ph"] == "B":
                stack.append((ev["args"]["id"], ev["args"]["path"]))
            else:
                top_id, top_path = stack.pop()
                assert top_id == ev["args"]["id"]
                assert top_path == ev["args"]["path"]
        assert not stack
        assert tevs[0]["args"]["path"] == [1]
        assert tevs[1]["args"]["path"] == [1, 2]

    print(f"enabled: events {len(events)}, tids {len(by_tid)}, nested ok")
    # CHECK: enabled: events 16, tids 2, nested ok

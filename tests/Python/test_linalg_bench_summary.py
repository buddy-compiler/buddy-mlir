# RUN: %PYTHON %s | FileCheck %s
#
# A failed case must not make the other kernels appear faster.

import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "LinalgBench")
)
from run_linalg_bench import print_summary, row  # noqa: E402

csv_path = Path("results.csv")
op = Path("case.mlir")
fast = row("fast", op, "success", 0, stdout="elapsed_s\n0.25\n1")
slow = row("slow", op, "success", 0, stdout="elapsed_s\n0.75\n1")
failed = row("failed", op, "lower-failed", 0, stderr="lowering failed")

print_summary([fast, slow], csv_path, 10)
# CHECK: summary: 2/2 succeeded; avg kernel/iter 50.000 ms

print_summary([fast, failed], csv_path, 10)
# CHECK: summary: 1/2 succeeded, 1 failed; avg kernel/iter 25.000 ms
# CHECK: failed: lowering failed

# A runner can exit unsuccessfully after printing its timing.
partial = row("partial", op, "run-failed", 0, stdout="elapsed_s\n1\n0")
missing = row("missing", op, "success", 0)
print_summary([fast, partial, missing], csv_path, 10)
# CHECK: summary: 2/3 succeeded, 1 failed; avg kernel/iter 25.000 ms

print_summary([failed], csv_path, 10)
# CHECK: summary: 0/1 succeeded, 1 failed; avg kernel/iter -

invalid = [
    row("invalid", op, "success", 0, stdout=f"elapsed_s\n{value}\n1")
    for value in ("n/a", "nan", "-1")
]
print_summary(invalid, csv_path, 10)
# CHECK: summary: 3/3 succeeded; avg kernel/iter -

zero = row("zero", op, "success", 0, stdout="elapsed_s\n0\n1")
print_summary([zero], csv_path, 10)
# CHECK: summary: 1/1 succeeded; avg kernel/iter 0.000 ns

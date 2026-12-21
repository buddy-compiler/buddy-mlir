# RUN: %PYTHON %s | FileCheck %s
# CHECK: Pipeline partition tests passed

import itertools
import os
import sys

sys.path.insert(
    0, os.path.join(os.environ["BUDDY_SRC_ROOT"], "tools", "buddy-codegen")
)
from plan_pipeline_layers import plan  # noqa: E402

assert plan([1] * 4, [1, 3]) == [(0, 1), (1, 4)]
assert plan([1] * 4, [4, 4], min_first=3) == [(0, 3), (3, 4)]
assert plan([1] * 4, [4, 4], link_costs=[2, 0]) == [(0, 1), (1, 4)]
assert plan([1] * 3, [3, 3]) == [(0, 1), (1, 3)]

for kwargs in (
    {"speeds": [0, 1]},
    {"layer_costs": [1]},
    {"min_first": 4},
    {"link_costs": [float("nan"), 0]},
    {"min_first": 3},
):
    try:
        plan([1] * 4, [2, 2], **kwargs)
    except ValueError:
        continue
    raise AssertionError(kwargs)


def score(parts, weights, limits, times, speeds):
    assert len(parts) == len(limits)
    if any(sum(weights[a:b]) > limits[r] for r, (a, b) in enumerate(parts)):
        return float("inf")
    return max(sum(times[a:b]) / speeds[r] for r, (a, b) in enumerate(parts))


# Compare with exhaustive cut enumeration on small heterogeneous devices.
for n in range(1, 9):
    weights = [1 + i % 3 for i in range(n)]
    times = [3 - i % 3 for i in range(n)]
    for ranks in range(1, n + 1):
        speeds = list(range(1, ranks + 1))
        for cap in range(1, 17):
            limits = [cap + i for i in range(ranks)]

            opts = []
            for cuts in itertools.combinations(range(1, n), ranks - 1):
                opts.append(
                    score(
                        list(zip((0, *cuts), (*cuts, n))),
                        weights,
                        limits,
                        times,
                        speeds,
                    )
                )
            try:
                parts = plan(weights, limits, layer_costs=times, speeds=speeds)
            except ValueError:
                assert min(opts) == float("inf")
            else:
                assert parts[0][0] == 0 and parts[-1][1] == n
                assert all(a < b for a, b in parts)
                assert all(a[1] == b[0] for a, b in zip(parts, parts[1:]))
                assert (
                    score(parts, weights, limits, times, speeds)
                    == min(opts)
                    < float("inf")
                )
print("Pipeline partition tests passed")

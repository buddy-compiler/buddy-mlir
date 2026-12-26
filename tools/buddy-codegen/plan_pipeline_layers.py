#!/usr/bin/env python3
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ===----------------------------------------------------------------------===//
"""Choose contiguous decoder stages under ordered device memory budgets."""

import argparse
import json
import math
from pathlib import Path


def plan(
    layer_bytes,
    budgets,
    *,
    layer_costs=None,
    speeds=None,
    link_costs=None,
    min_first=1,
):
    """Minimize peak stage cost. Budgets exclude fixed per-device allocations."""
    n, count = len(layer_bytes), len(budgets)
    if (
        not 1 <= count <= n
        or type(min_first) is not int
        or not 1 <= min_first <= n
    ):
        raise ValueError("invalid stage count or minimum first stage")
    for size in [*layer_bytes, *budgets]:
        if type(size) is not int or size <= 0:
            raise ValueError("expected positive integer bytes")
    costs = layer_bytes if layer_costs is None else layer_costs
    speeds = [1] * count if speeds is None else speeds
    links = [0] * count if link_costs is None else link_costs
    if len(costs) != n or len(speeds) != count or len(links) != count:
        raise ValueError("inconsistent profile lengths")
    for seq, zero_ok in [(costs, False), (speeds, False), (links, True)]:
        for x in seq:
            if (
                type(x) not in (float, int)
                or not math.isfinite(x)
                or x < 0
                or (not zero_ok and x == 0)
            ):
                raise ValueError("invalid layer cost, speed or link cost")

    # Each prefix needs only the lowest bottleneck at its end position.
    # Enumerating starts in order makes ties deterministic.
    prev = {0: 0}
    parents = []
    for rank, budget in enumerate(budgets):
        best, cuts = {}, {}
        for start in sorted(prev):
            used, work = 0, 0
            for end in range(start + 1, n - (count - rank - 1) + 1):
                used += layer_bytes[end - 1]
                if used > budget:
                    break
                work += costs[end - 1]
                if rank == 0 and end < min_first:
                    continue
                score = max(prev[start], work / speeds[rank] + links[rank])
                if not math.isfinite(score):
                    raise ValueError("non-finite stage cost")
                if end not in best or score < best[end]:
                    best[end], cuts[end] = score, start
        parents.append(cuts)
        prev = best
    if n not in prev:
        raise ValueError("no feasible contiguous partition")
    end = n
    result = []
    for cuts in reversed(parents):
        start = cuts[end]
        result.append((start, end))
        end = start
    return result[::-1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    data = json.loads(parser.parse_args().profile.read_text())
    try:
        print(",".join(f"{a}:{b}" for a, b in plan(**data)))
    except (ValueError, TypeError) as error:
        parser.error(str(error))

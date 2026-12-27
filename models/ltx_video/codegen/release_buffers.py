# ===- release_buffers.py - Free each buffer after its last use -----------===//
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
#
# Inserts the deallocations of a bufferized stage: reads MLIR on stdin, writes
# it to stdout. Run instead of -ownership-based-buffer-deallocation, which
# frees all buffers at the end of the function (and decides at run time which
# ones, for the results of external functions): the VAE decoder would hold all
# its activations at once.
#
# A stage is one block of code. Its buffers are the memref.alloc and the
# results of the kernels, which always return a new buffer. An op with a
# memref operand and a memref result makes an alias (subview, cast, reshape).
#
# ===----------------------------------------------------------------------===//

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_PACKAGES = os.path.join(_HERE, "../../../build/python_packages")
if os.path.isdir(_PACKAGES):
    sys.path.insert(0, _PACKAGES)

from buddy_mlir import ir  # noqa: E402
from buddy_mlir.dialects import memref  # noqa: E402


def _name(op):
    # not op.name: for a func.func that is its symbol
    return op.operation.name


def _memrefs(values):
    return [v for v in values if isinstance(v.type, ir.MemRefType)]


def _uses(op):
    """The memref operands of op and of the ops nested in it."""
    found = _memrefs(op.operands)
    for region in op.regions:
        for block in region:
            for inner in block:
                if _name(inner) in ("memref.alloc", "func.call"):
                    raise RuntimeError(f"nested allocation: {_name(inner)}")
                found += _uses(inner)
    return found


def release(func):
    block = func.regions[0].blocks[0]
    ops = list(block)
    root = {}  # value -> the value of its buffer
    last = {}  # buffer -> index of the op that uses it last
    for index, op in enumerate(ops):
        used = {root[v] for v in _uses(op) if v in root}
        for r in used:
            last[r] = index
        results = _memrefs(op.results)
        fresh = _name(op) in ("memref.alloc", "func.call")
        for v in results:
            if fresh:
                root[v] = v
                last[v] = index
            elif len(used) == 1:
                root[v] = next(iter(used))
            elif used:
                raise RuntimeError(f"{_name(op)} aliases several buffers")
    count = 0
    for r, index in last.items():
        if _name(ops[index]) == "func.return":
            continue
        memref.dealloc(r, ip=ir.InsertionPoint(ops[index + 1]))
        count += 1
    return count


def main():
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = False
        module = ir.Module.parse(sys.stdin.read())
        stages = [
            op
            for op in module.body
            if _name(op) == "func.func" and len(op.regions[0].blocks)
        ]
        if len(stages) != 1:
            raise RuntimeError(f"expected one function, got {len(stages)}")
        release(stages[0])
        module.operation.verify()
        print(module)


if __name__ == "__main__":
    main()

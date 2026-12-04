# ===- kernel_builder.py - Shared MLIR kernel construction ----------------===//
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

"""Build kernel functions and their common MLIR operations."""

from buddy_mlir import ir
from buddy_mlir.dialects import arith, func, scf, vector


def memref_type(shape, t, strides=None):
    """Build a memref type with identity layout or the given strides.

    When strides are supplied, the offset and any None stride are dynamic.
    """
    if strides is None:
        return ir.MemRefType.get(shape, t)
    dyn = ir.ShapedType.get_dynamic_stride_or_offset()
    layout = ir.StridedLayoutAttr.get(
        dyn, [dyn if s is None else s for s in strides]
    )
    return ir.MemRefType.get(shape, t, layout=layout)


class KernelFunction:
    """One func.func under construction: its arguments, and constants
    created once each at the start of its body, in creation order."""

    def __init__(self, name, args, results, public=True):
        self.op = func.FuncOp(name, ir.FunctionType.get(args, results))
        if public:
            self.op.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
        else:
            self.op.attributes["sym_visibility"] = ir.StringAttr.get("private")
        self.entry = self.op.add_entry_block()
        self.args = list(self.entry.arguments)
        self._consts = {}

    def const(self, t, value):
        """A scalar constant, or a splat if `t` is a vector type."""
        key = (str(t), value)
        if key not in self._consts:
            is_vector = isinstance(t, ir.VectorType)
            elt = t.element_type if is_vector else t
            if isinstance(elt, ir.FloatType):
                attr = ir.FloatAttr.get(elt, value)
            else:
                attr = ir.IntegerAttr.get(elt, int(value))
            if is_vector:
                attr = ir.DenseElementsAttr.get_splat(t, attr)
            # after the constants created before, in creation order
            ops = self.entry.operations
            n = len(self._consts)
            ip = (
                ir.InsertionPoint(ops[n])
                if n < len(ops)
                else ir.InsertionPoint(self.entry)
            )
            with ip:
                self._consts[key] = arith.ConstantOp(t, attr).result
        return self._consts[key]

    def idx(self, value):
        return self.const(ir.IndexType.get(), value)


def transfer_read(t, mem, indices, pad, column=False):
    """Read an in-bounds 1-D vector along the last axis or a 2-D column."""
    rank = ir.MemRefType(mem.type).rank
    perm = (
        ir.AffineMap.get(2, 0, [ir.AffineDimExpr.get(0)])
        if column
        else ir.AffineMap.get_minor_identity(rank, 1)
    )
    return vector.TransferReadOp(t, mem, indices, perm, pad, [True]).result


def transfer_write(v, mem, indices, column=False):
    """Write an in-bounds 1-D vector along the last axis or a 2-D column."""
    rank = ir.MemRefType(mem.type).rank
    perm = (
        ir.AffineMap.get(2, 0, [ir.AffineDimExpr.get(0)])
        if column
        else ir.AffineMap.get_minor_identity(rank, 1)
    )
    vector.TransferWriteOp(None, v, mem, indices, perm, [True])


def parallel_loop(fn, his):
    """Build an scf.parallel over [0, hi) and return its block and indices.

    The caller terminates the block with scf.ReduceOp([], 0).
    """
    n = len(his)
    op = scf.ParallelOp([], [fn.idx(0)] * n, his, [fn.idx(1)] * n, [])
    block = op.region.blocks.append(*[ir.IndexType.get()] * n)
    return block, list(block.arguments)

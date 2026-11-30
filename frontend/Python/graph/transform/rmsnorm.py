# ===- rmsnorm.py - Shared RMSNorm matching and lowering ----------------===//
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

"""Match and emit RMSNorm independently of model-specific argument layouts."""

from buddy_mlir import ir
from buddy_mlir.dialects import arith, math, memref, scf, vector

from ..operation import (
    AddOp,
    MeanOp,
    MulOp,
    PlaceholderOp,
    PowOp,
    RsqrtOp,
    ViewOp,
)


def match_rmsnorm(graph, name: str):
    """Match a weighted RMSNorm chain ending at ``name``.

    Return ``(input_name, weight_name, epsilon)`` or ``None``. The result
    checks the graph connections, with an optional View and aliases at the
    output. Callers should check the exponent, reduction axes, and tensor
    layout for their kernels.
    """
    nodes = graph.node_table
    v = nodes.get(name)
    if isinstance(v, ViewOp):
        v = nodes.get(str(v.args[0]))
    while v is not None and type(v).__name__ == "AliasOp":
        v = nodes.get(str(v.args[0]))
    if not isinstance(v, MulOp):
        return None
    a, b = (nodes.get(str(x)) for x in v.args[:2])
    w, inner = (a, b) if isinstance(a, PlaceholderOp) else (b, a)
    if not isinstance(w, PlaceholderOp) or not isinstance(inner, MulOp):
        return None
    x = nodes.get(str(inner.args[0]))
    r = nodes.get(str(inner.args[1]))
    if not isinstance(r, RsqrtOp):
        return None
    ad = nodes.get(str(r.args[0]))
    if not isinstance(ad, AddOp):
        return None
    mean = nodes.get(str(ad.args[0]))
    if not isinstance(mean, MeanOp):
        return None
    pw = nodes.get(str(mean.args[0]))
    if not (isinstance(pw, PowOp) and str(pw.args[0]) == x.name):
        return None
    return x.name, w.name, float(ad.args[1])


def emit_rmsnorm(
    x,
    weight,
    *,
    rows: int,
    width: int,
    epsilon: float,
    vector_size: int,
    output=None,
):
    """Emit F32 ``x * rsqrt(mean(x*x) + epsilon) * weight`` and return its buffer.

    Emit at the current insertion point, with contiguous columns in rank-two
    ``x``/``output`` and a contiguous rank-one ``weight``. Width must be a
    multiple of the explicit vector size. One row runs serially; multiple
    rows run in scf.parallel. Squares accumulate with FMA per vector lane,
    followed by an add reduction with reassociation, as in the K3 kernels.

    Write directly into ``output`` when supplied. Otherwise allocate a
    128-byte-aligned buffer; the caller owns its lifetime in either case.
    """
    if rows < 1 or vector_size < 1 or width < 1 or width % vector_size:
        raise ValueError(
            "RMSNorm requires positive rows/width and width divisible by vector_size"
        )
    f32 = ir.F32Type.get()
    values = [(x, (rows, width)), (weight, (width,))]
    if output is not None:
        values.append((output, (rows, width)))
    for value, shape in values:
        ty = ir.MemRefType(value.type)
        if ty.element_type != f32 or ty.rank != len(shape):
            raise ValueError("RMSNorm requires F32 matrix and weight memrefs")
        if any(
            actual >= 0 and actual != expected
            for actual, expected in zip(ty.shape, shape)
        ):
            raise ValueError("RMSNorm memref shape differs from rows/width")

    index_type = ir.IndexType.get()
    lanes = ir.VectorType.get([vector_size], f32)

    def index(value):
        return arith.ConstantOp(
            index_type, ir.IntegerAttr.get(index_type, value)
        ).result

    def scalar(value):
        return arith.ConstantOp(f32, ir.FloatAttr.get(f32, value)).result

    c0, c1 = index(0), index(1)
    count, step = index(width // vector_size), index(vector_size)
    zero, divisor, eps = scalar(0.0), scalar(float(width)), scalar(epsilon)
    vector_zero = arith.ConstantOp(
        lanes, ir.DenseElementsAttr.get_splat(lanes, ir.FloatAttr.get(f32, 0.0))
    ).result
    if output is None:
        output = memref.AllocOp(
            ir.MemRefType.get([rows, width], f32), [], [], alignment=128
        ).result

    if rows == 1:
        loop = scf.ForOp(c0, c1, c1)
        body, row = loop.body, loop.induction_variable
    else:
        loop = scf.ParallelOp([], [c0], [index(rows)], [c1], [])
        body = loop.region.blocks.append(index_type)
        row = body.arguments[0]
    with ir.InsertionPoint(body):
        squares = scf.ForOp(c0, count, c1, [vector_zero])
        with ir.InsertionPoint(squares.body):
            column = arith.MulIOp(squares.induction_variable, step).result
            xv = vector.TransferReadOp(
                lanes,
                x,
                [row, column],
                ir.AffineMap.get_minor_identity(2, 1),
                zero,
                [True],
            ).result
            scf.YieldOp([math.FmaOp(xv, xv, squares.inner_iter_args[0]).result])
        total = vector.ReductionOp(
            f32,
            ir.Attribute.parse("#vector.kind<add>"),
            squares.results[0],
            fastmath=ir.Attribute.parse("#arith.fastmath<reassoc>"),
        ).result
        mean = arith.DivFOp(total, divisor).result
        inverse = math.RsqrtOp(arith.AddFOp(mean, eps).result).result
        inverse = vector.BroadcastOp(lanes, inverse).result
        columns = scf.ForOp(c0, count, c1)
        with ir.InsertionPoint(columns.body):
            column = arith.MulIOp(columns.induction_variable, step).result
            xv = vector.TransferReadOp(
                lanes,
                x,
                [row, column],
                ir.AffineMap.get_minor_identity(2, 1),
                zero,
                [True],
            ).result
            normalized = arith.MulFOp(xv, inverse).result
            wv = vector.TransferReadOp(
                lanes,
                weight,
                [column],
                ir.AffineMap.get_minor_identity(1, 1),
                zero,
                [True],
            ).result
            vector.StoreOp(
                arith.MulFOp(normalized, wv).result, output, [row, column]
            )
            scf.YieldOp([])
        if rows == 1:
            scf.YieldOp([])
        else:
            scf.ReduceOp([], 0)
    return output

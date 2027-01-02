# ===- ltx_kernels.py - RVV kernels of LTX-Video, generated as MLIR -------===//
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
# Operations of the LTX-Video graphs as MLIR functions:
#
#   linear  x [M, K] f32, weights bf16, bias f32       -> [M, N] f32
#   conv3d  x [F, H, W, C] f32, 3 x 3 x 3 filter bf16  -> [F, H, W, N] f32
#   attn    q [M, D], k [S, D], v [S, D] (, bias [S])  -> [M, D] f32
#
# Everything else in the graphs (norms, activations, residuals, rotary
# embedding, ...) is compiled from PyTorch by Linalg -> VIR and needs no
# kernel. These three stay for what the compiler lacks. On the K3 (A100 cores,
# 8 threads), the compiled op against the kernel for the matrix engine
# (ltx_ime.py), and the memory that each one needs. The compiled products are
# the tiled matmul of LinalgToVIR (target-vector-bits=1024), with its rows
# distributed over the threads, which LinalgToVIR does not do by itself:
#
#   linear 1008 x 2048 -> 2048   418 ms / 84 ms
#   linear 1008 x 2048 -> 8192  5775 ms / 324 ms
#       no packing of the weights, no blocking of K, no bf16 weights: they
#       take twice the memory as f32
#   attn 1008 x 1008, 32 heads   311 ms, 296 MB / 174 ms, 36 MB
#       the ops are lowered one by one: all scores are kept, not one tile
#   conv3d                       the frontend cannot import Conv3d
#
# The code is VLEN-agnostic: scalable vectors, valid for a VLEN of 128 to
# 1024 bits, so that one library runs on the X100 (256) and on the A100
# (1024) cores of the SpacemiT K3.
#
# Weights stay in the bf16 of the checkpoint (exact); products are summed in
# f32. They are packed once, at import, in panels of PANEL output columns:
#
#   u32 [N / PANEL][K / 2][PANEL],  word = bf16(w[k]) << 16 | bf16(w[k + 1])
#
# One load gives the f32 weights of two rows, by a mask and a shift. A vector
# of [8] x f32 (LMUL 4) covers a panel at VLEN 1024 and an integral part of
# it at a smaller VLEN. The filter of a convolution is the matrix
# [27 * C, N] applied to the 27 neighbours of a voxel.
#
# ===----------------------------------------------------------------------===//

from math import prod

import numpy
from buddy_mlir import ir
from buddy_mlir.dialects import arith, func, llvm, math, memref, scf, vector

PANEL = 128  # output columns of a weight panel
ROWS = 5  # rows of a register tile: 5 * 4 accumulators + 2 * 4 weights
KC = 2048  # K steps per cache block
MC = 32 * ROWS  # rows of x per parallel unit of `linear`

# The types are built once, in the context of all the kernels.
LOC = ir.Location.unknown(ir.Context())
with LOC:
    PTR, INDEX = llvm.PointerType.get(), ir.IndexType.get()
    I1, I32, I64 = (ir.IntegerType.get_signless(n) for n in (1, 32, 64))
    F16, F32 = ir.F16Type.get(), ir.F32Type.get()


def vec(n: int, ty: ir.Type) -> ir.VectorType:
    """vector<[n] x ty>"""
    return ir.VectorType.get([n], ty, scalable=[True], loc=LOC)


V8F, V8I, V4F = vec(8, F32), vec(8, I32), vec(4, F32)


def pad(n: int, to: int) -> int:
    return -(-n // to) * to


def bf16_bits(a: numpy.ndarray) -> numpy.ndarray:
    """The bf16 bit patterns of f32 values that are bf16 values."""
    bits = numpy.ascontiguousarray(a, numpy.float32).view(numpy.uint32)
    if (bits & 0xFFFF).any():
        raise ValueError("a weight is not a bf16 value")
    return bits >> 16


def pack_matrix(w: numpy.ndarray) -> numpy.ndarray:
    """w [K, N] (f32 holding bf16 values) -> the panels, as f32 words."""
    k, n = w.shape
    if k % 2:
        raise ValueError(f"odd K {k}")
    full = numpy.zeros((k, pad(n, PANEL)), numpy.uint32)
    full[:, :n] = bf16_bits(w)
    words = (full[0::2] << 16) | full[1::2]
    words = words.reshape(k // 2, -1, PANEL).transpose(1, 0, 2)
    return numpy.ascontiguousarray(words).view(numpy.float32)


def pack_bias(b: numpy.ndarray) -> numpy.ndarray:
    out = numpy.zeros(pad(b.size, PANEL), numpy.float32)
    out[: b.size] = b
    return out


class Body:
    """Builds the body of a function with the MLIR Python bindings: index
    arithmetic that folds constants, memory accesses, and structured control
    flow that is opened and closed by calls. Ops go to the innermost open
    region, constants to the entry of the function."""

    def __init__(self, entry):
        self.entry, self.consts, self.last_const = entry, {}, None
        self.open = []  # (insertion point, op) per open region
        self._enter(entry)

    def _enter(self, block, op=None):
        ip = ir.InsertionPoint(block)
        ip.__enter__()
        self.open.append((ip, op))

    def leave(self):
        """Closes the innermost region; returns its op."""
        ip, op = self.open.pop()
        ip.__exit__(None, None, None)
        return op

    def const(self, value, ty):
        key = (repr(value), ty)
        if key not in self.consts:
            vector_type = isinstance(ty, ir.VectorType)
            element = ty.element_type if vector_type else ty
            if element == F32:
                attr = ir.FloatAttr.get(element, float(value))
            else:
                attr = ir.IntegerAttr.get(element, value)
            if vector_type:
                attr = ir.DenseElementsAttr.get_splat(ty, attr)
            if self.last_const is None:
                ip = ir.InsertionPoint.at_block_begin(self.entry)
            else:
                ip = ir.InsertionPoint.after(self.last_const)
            self.last_const = arith.ConstantOp(ty, attr, ip=ip)
            self.consts[key] = self.last_const.result
        return self.consts[key]

    # index arithmetic
    def x(self, v):
        return self.const(v, INDEX) if isinstance(v, int) else v

    def bin(self, name, a, b):
        if isinstance(a, int) and isinstance(b, int):
            return {
                "addi": a + b,
                "subi": a - b,
                "muli": a * b,
                "minsi": min(a, b),
                "maxsi": max(a, b),
                "divui": a // b if b else 0,
                "remui": a % b if b else 0,
            }[name]
        if (name, b) in (("addi", 0), ("muli", 1), ("divui", 1)):
            return a
        if (name, a) in (("addi", 0), ("muli", 1)):
            return b
        return getattr(arith, name)(self.x(a), self.x(b))

    def add(self, a, b):
        return self.bin("addi", a, b)

    def sub(self, a, b):
        return self.bin("subi", a, b)

    def mul(self, a, b):
        return self.bin("muli", a, b)

    def min(self, a, b):
        return self.bin("minsi", a, b)

    def cmp(self, pred, a, b):
        pred = getattr(arith.CmpIPredicate, pred)
        return arith.cmpi(pred, self.x(a), self.x(b))

    def select(self, cond, a, b):
        return arith.select(cond, self.x(a), self.x(b))

    # memory: pointers, offsets in 4-byte elements
    def ptr(self, base, off=0):
        if isinstance(off, int) and off == 0:
            return base
        i = arith.index_cast(I64, self.x(off))
        dynamic = [-(2**31)]  # one index, a value
        return llvm.getelementptr(PTR, base, [i], dynamic, F32, 0)

    def load(self, base, off, ty):
        return llvm.load(ty, self.ptr(base, off), alignment=4)

    def store(self, v, base, off):
        llvm.store(v, self.ptr(base, off), alignment=4)

    def splat(self, s, ty):
        return vector.broadcast(ty, s)

    def lanes(self, per_vscale):
        return self.mul(vector.vscale(), per_vscale)

    def address(self, mem):
        """The address of a memref's first element; the kernels take
        contiguous memrefs."""
        base = memref.extract_aligned_pointer_as_index(mem)
        offset = memref.ExtractStridedMetadataOp(mem).offset
        a = self.add(base, self.mul(offset, 4))
        return llvm.inttoptr(PTR, arith.index_cast(I64, a))

    def scratch(self, elements):
        """A heap buffer; free with self.free."""
        ty = ir.MemRefType.get([elements], F32)
        buf = memref.alloc(ty, [], [], alignment=64)
        return buf, self.address(buf)

    def free(self, buf):
        memref.dealloc(buf)

    def call(self, name, *args, results=()):
        """Calls a function; an int is an index, a float an f32."""
        args = [
            self.const(a, F32) if isinstance(a, float) else self.x(a)
            for a in args
        ]
        return func.CallOp(list(results), name, args).results

    # structure
    def loop(self, lo, hi, step=1, inits=()):
        """Opens an scf.for; returns (iv, iter args, results)."""
        op = scf.ForOp(self.x(lo), self.x(hi), self.x(step), list(inits))
        self._enter(op.body, op)
        return op.induction_variable, list(op.inner_iter_args), op.results

    def end(self, values=()):
        scf.YieldOp(list(values))
        self.leave()

    def parallel(self, n):
        lo, hi, step = self.x(0), self.x(n), self.x(1)
        op = scf.ParallelOp([], [lo], [hi], [step], [])
        block = op.regions[0].blocks.append(INDEX, arg_locs=[LOC])
        self._enter(block, op)
        return block.arguments[0]

    def end_parallel(self):
        scf.ReduceOp([], 0)
        self.leave()

    def when(self, cond):
        op = scf.IfOp(cond)
        self._enter(op.then_block, op)

    def otherwise(self):
        scf.YieldOp([])
        op = self.leave()
        self._enter(op.regions[1].blocks.append(), op)


def function(name, inputs, build, results=(), **options) -> func.FuncOp:
    """A function that is in no module yet: build(body, *arguments) makes its
    body and returns the result, if it has one."""
    ty = ir.FunctionType.get(list(inputs), list(results))
    fn = func.FuncOp(name, ty, ip=False, **options)
    entry = fn.add_entry_block()
    f = Body(entry)
    try:
        value = build(f, *entry.arguments)
        func.ReturnOp([] if value is None else [value])
    finally:
        while f.open:
            f.leave()
    return fn


def mem(shape):
    """A contiguous memref at any offset: all that the kernels take."""
    strides = [prod(shape[i + 1 :]) for i in range(len(shape))]
    offset = ir.ShapedType.get_dynamic_stride_or_offset()
    layout = ir.StridedLayoutAttr.get(offset, strides)
    return ir.MemRefType.get(shape, F32, layout)


def _kernel(name, in_shapes, out_shape, build) -> func.FuncOp:
    """A function of memrefs, the last one for the result: the buffer is the
    caller's, so that the compiler sees where it is allocated and frees it."""
    fn = function(
        name,
        [mem(s) for s in (*in_shapes, out_shape)],
        lambda f, *args: build(f, *[f.address(a) for a in args]),
    )
    fn.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
    return fn


def _reduce(kind, v, reassoc=False):
    """The `kind` of the elements of v, an f32."""
    kind = ir.Attribute.parse(f"#vector.kind<{kind}>")
    fast = ir.Attribute.parse("#arith.fastmath<reassoc>") if reassoc else None
    return vector.reduction(F32, kind, v, fastmath=fast)


# ---------------------------------------------------------------------------
# Matrix product
# ---------------------------------------------------------------------------


def _tile(f, r, x, xs, w, b, out, os, k, first):
    """`r` rows of one strip of a panel over k (even, > 0) K steps."""
    accs = []
    for i in range(r):
        old = f.load(out, f.mul(os, i), V8F)
        bias = f.load(b, 0, V8F)
        accs.append(arith.select(first, bias, old))
    half = f.bin("divui", k, 2)
    kk, a, res = f.loop(0, half, 1, accs)
    v = f.load(w, f.mul(kk, PANEL), V8I)
    lo = arith.shli(v, f.const(16, V8I))
    hi = arith.andi(v, f.const(-65536, V8I))
    hi = arith.bitcast(V8F, hi)
    lo = arith.bitcast(V8F, lo)
    k2 = f.mul(kk, 2)
    for j, wv in enumerate((hi, lo)):
        a = [
            math.fma(
                f.splat(f.load(x, f.add(f.add(f.mul(xs, i), k2), j), F32), V8F),
                wv,
                a[i],
            )
            for i in range(r)
        ]
    f.end(a)
    for i in range(r):
        f.store(res[i], out, f.mul(os, i))


def gemm_block(name) -> func.FuncOp:
    """name(x, x row stride, w (one panel), b, out, out row stride, m, k):
    out[m, PANEL] = x[m, k] w + b. Strides in elements."""

    def build(f, x, xs, w, b, out, os, m, k):
        lanes = f.lanes(8)
        k0, _, _ = f.loop(0, k, KC)
        kn = f.min(f.sub(k, k0), KC)
        first = f.cmp("eq", k0, 0)
        s, _, _ = f.loop(0, PANEL, lanes)
        # word [k / 2][PANEL]: k * PANEL / 2
        w = f.ptr(w, f.add(f.mul(k0, PANEL // 2), s))
        b = f.ptr(b, s)
        full = f.mul(f.bin("divui", m, ROWS), ROWS)

        def rows(i, r):
            xr = f.ptr(x, f.add(f.mul(i, xs), k0))
            to = f.ptr(out, f.add(f.mul(i, os), s))
            _tile(f, r, xr, xs, w, b, to, os, kn, first)

        i, _, _ = f.loop(0, full, ROWS)
        rows(i, ROWS)
        f.end()
        rest = f.sub(m, full)
        for r in range(1, ROWS):
            f.when(f.cmp("eq", rest, r))
            rows(full, r)
            f.end()
        f.end()
        f.end()

    args = [PTR, INDEX, PTR, PTR, PTR, INDEX, INDEX, INDEX]
    return function(name, args, build, visibility="private")


def linear(name, gemm, m, k, n) -> func.FuncOp:
    if n % PANEL or k % 2:
        raise ValueError(f"linear {k} -> {n}")
    panels, blocks = n // PANEL, -(-m // MC)

    def build(f, x, w, b, out):
        u = f.parallel(panels * blocks)
        p, i = f.bin("divui", u, blocks), f.bin("remui", u, blocks)
        m0 = f.mul(i, MC)
        f.call(
            gemm,
            f.ptr(x, f.mul(m0, k)),
            k,
            f.ptr(w, f.mul(p, k // 2 * PANEL)),
            f.ptr(b, f.mul(p, PANEL)),
            f.ptr(out, f.add(f.mul(m0, n), f.mul(p, PANEL))),
            n,
            f.min(f.sub(m, m0), MC),
            k,
        )
        f.end_parallel()

    shapes = [[m, k], [panels, k // 2, PANEL], [n]]
    return _kernel(name, shapes, [m, n], build)


# ---------------------------------------------------------------------------
# Convolution
# ---------------------------------------------------------------------------


def _copy(f, src, dst, n):
    """n (a constant multiple of 128, or any constant) f32."""
    whole = n // PANEL * PANEL
    if whole:
        i, _, _ = f.loop(0, whole, f.lanes(8))
        f.store(f.load(src, i, V8F), dst, i)
        f.end()
    if whole < n:
        i, _, _ = f.loop(whole, n)
        f.store(f.load(src, i, F32), dst, i)
        f.end()


def _zero(f, dst, n):
    if n % PANEL:
        raise ValueError(n)
    i, _, _ = f.loop(0, n, f.lanes(8))
    f.store(f.const(0.0, V8F), dst, i)
    f.end()


def conv3d(name, gemm, fr, h, w, c, n) -> func.FuncOp:
    """3 x 3 x 3, stride 1; zeros around each frame, the first and the last
    frame repeated in time (the non-causal CausalConv3d of the decoder)."""
    if c % PANEL:
        raise ValueError(f"conv3d of {c} channels")
    k, np = 27 * c, pad(n, PANEL)

    def build(f, x, wt, b, out):
        u = f.parallel(fr * h)
        t, y = f.bin("divui", u, h), f.bin("remui", u, h)
        buf, col = f.scratch(w * k)
        tmp = None
        if np != n:
            tmp, wide = f.scratch(w * np)
        # col[xi][kt, ky, kx, c]
        for kt in range(3):
            tt = f.bin("maxsi", f.bin("minsi", f.add(t, kt - 1), fr - 1), 0)
            for ky in range(3):
                yy = f.add(y, ky - 1)
                inside = arith.andi(f.cmp("sge", yy, 0), f.cmp("slt", yy, h))
                off = (kt * 9 + ky * 3) * c
                xi, _, _ = f.loop(0, w)
                f.when(inside)
                line = f.mul(f.add(f.mul(tt, h), yy), w)
                for kx in range(3):
                    dst = f.ptr(col, f.add(f.mul(xi, k), off + kx * c))
                    xx = f.add(xi, kx - 1)
                    if kx != 1:
                        ok = f.cmp(
                            "sge" if kx == 0 else "slt",
                            xx,
                            0 if kx == 0 else w,
                        )
                        f.when(ok)
                    _copy(f, f.ptr(x, f.mul(f.add(line, xx), c)), dst, c)
                    if kx != 1:
                        f.otherwise()
                        _zero(f, dst, c)
                        f.end()
                f.otherwise()
                _zero(f, f.ptr(col, f.add(f.mul(xi, k), off)), 3 * c)
                f.end()
                f.end()
        row = f.ptr(out, f.mul(u, w * n))
        p, _, _ = f.loop(0, np // PANEL)
        f.call(
            gemm,
            col,
            k,
            f.ptr(wt, f.mul(p, k // 2 * PANEL)),
            f.ptr(b, f.mul(p, PANEL)),
            f.ptr(wide if tmp else row, f.mul(p, PANEL)),
            np,
            w,
            k,
        )
        f.end()
        if tmp:
            xi, _, _ = f.loop(0, w)
            _copy(f, f.ptr(wide, f.mul(xi, np)), f.ptr(row, f.mul(xi, n)), n)
            f.end()
            f.free(tmp)
        f.free(buf)
        f.end_parallel()

    shapes = [[fr, h, w, c], [np // PANEL, k // 2, PANEL], [np]]
    return _kernel(name, shapes, [fr, h, w, n], build)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


def _exp(f, x):
    """exp(x), x clamped to [-87, 88]: 2^n p(r), p of degree 6 on
    |r| <= ln(2) / 2 (relative error about 1e-7)."""
    x = arith.maxnumf(x, f.const(-87.0, V8F))
    x = arith.minnumf(x, f.const(88.0, V8F))
    magic = f.const(12582912.0, V8F)
    # round to nearest through the mantissa: no conversion with a set mode
    t = math.fma(x, f.const(1.4426950408889634, V8F), magic)
    n = arith.subf(t, magic)
    r = math.fma(n, f.const(-0.693145751953125, V8F), x)
    r = math.fma(n, f.const(-1.428606765330187e-06, V8F), r)
    coef = [1 / 720, 1 / 120, 1 / 24, 1 / 6, 0.5, 1.0, 1.0]
    p = f.const(coef[0], V8F)
    for c in coef[1:]:
        p = math.fma(p, r, f.const(c, V8F))
    # the integer n is in the low bits of t
    e = arith.bitcast(V8I, t)
    e = arith.shli(e, f.const(23, V8I))
    q = arith.bitcast(V8I, p)
    q = arith.addi(q, e)
    return arith.bitcast(V8F, q)


def _exp_or_zero(f, x):
    """exp(x), 0 for x < -87."""
    far = arith.cmpf(arith.CmpFPredicate.OLT, x, f.const(-87.0, V8F))
    e = _exp(f, x)
    return arith.select(far, f.const(0.0, V8F), e)


def attention(name, m, s, d, heads, bias) -> func.FuncOp:
    """softmax(q k^T / sqrt(hd) + bias) v per head. bias: None, "column" (a
    tensor [s], added to every row of the scores) or "pair" ([heads, m, s])."""
    hd = 64
    if d != heads * hd:
        raise ValueError(f"{heads} heads of {d} elements")
    sp = pad(s, PANEL)
    r = ROWS

    def build(f, q, k, v, *rest):
        out = rest[-1]
        h = f.parallel(heads)
        h0 = f.mul(h, hd)
        kb, kt = f.scratch(hd * sp)
        vb, vv = f.scratch(s * hd)
        sb, sc = f.scratch(r * sp)
        # k transposed: [hd][sp], the padding zero
        i, _, _ = f.loop(0, s)
        src = f.ptr(k, f.add(f.mul(i, d), h0))
        dst = f.ptr(kt, i)
        j, _, _ = f.loop(0, hd)
        f.store(f.load(src, j, F32), dst, f.mul(j, sp))
        f.end()
        src = f.ptr(v, f.add(f.mul(i, d), h0))
        dst = f.ptr(vv, f.mul(i, hd))
        j, _, _ = f.loop(0, hd, f.lanes(4))
        f.store(f.load(src, j, V4F), dst, j)
        f.end()
        f.end()
        if sp != s:
            j, _, _ = f.loop(0, hd)
            i, _, _ = f.loop(s, sp)
            f.store(f.const(0.0, F32), kt, f.add(f.mul(j, sp), i))
            f.end()
            f.end()

        def rows(i0, n):
            bias_row = f.mul(f.add(f.mul(h, m), i0), s)
            qp = f.ptr(q, f.add(f.mul(i0, d), h0))
            op = f.ptr(out, f.add(f.mul(i0, d), h0))
            lanes = f.lanes(8)
            c, _, _ = f.loop(0, sp, lanes)
            zero = f.const(0.0, V8F)
            kk, a, res = f.loop(0, hd, 1, [zero] * n)
            kv = f.load(kt, f.add(f.mul(kk, sp), c), V8F)
            a = [
                math.fma(
                    f.splat(f.load(qp, f.add(kk, t * d), F32), V8F), kv, a[t]
                )
                for t in range(n)
            ]
            f.end(a)
            scale = f.const(hd**-0.5, V8F)
            for t in range(n):
                val = arith.mulf(res[t], scale)
                f.store(val, sc, f.add(c, t * sp))
            f.end()
            for t in range(n):
                row = f.ptr(sc, t * sp)
                if bias:
                    line = rest[0]
                    if bias == "pair":
                        line = f.ptr(line, f.add(bias_row, t * s))
                    i, _, _ = f.loop(0, s)
                    val = arith.addf(f.load(row, i, F32), f.load(line, i, F32))
                    f.store(val, row, i)
                    f.end()
                if sp != s:
                    i, _, _ = f.loop(s, sp)
                    f.store(f.const(-1.0e30, F32), row, i)
                    f.end()
                # softmax over [0, sp): the padding has weight 0
                low = f.const(-1.0e30, V8F)
                c, a, res = f.loop(0, sp, lanes, [low])
                mx = arith.maxnumf(a[0], f.load(row, c, V8F))
                f.end([mx])
                top = _reduce("maxnumf", res[0])
                topv = f.splat(top, V8F)
                c, a, res = f.loop(0, sp, lanes, [f.const(0.0, V8F)])
                e = arith.subf(f.load(row, c, V8F), topv)
                e = _exp_or_zero(f, e)
                f.store(e, row, c)
                f.end([arith.addf(a[0], e)])
                tot = _reduce("add", res[0], reassoc=True)
                inv = f.splat(arith.divf(f.const(1.0, F32), tot), V8F)
                c, _, _ = f.loop(0, sp, lanes)
                val = arith.mulf(f.load(row, c, V8F), inv)
                f.store(val, row, c)
                f.end()
            c, _, _ = f.loop(0, hd, f.lanes(4))
            zero = f.const(0.0, V4F)
            i, a, res = f.loop(0, s, 1, [zero] * n)
            val = f.load(vv, f.add(f.mul(i, hd), c), V4F)
            a = [
                math.fma(
                    f.splat(f.load(sc, f.add(i, t * sp), F32), V4F), val, a[t]
                )
                for t in range(n)
            ]
            f.end(a)
            for t in range(n):
                f.store(res[t], op, f.add(c, t * d))
            f.end()

        full = m // r * r
        i0, _, _ = f.loop(0, full, r)
        rows(i0, r)
        f.end()
        if full < m:
            rows(full, m - full)
        for buf in (kb, vb, sb):
            f.free(buf)
        f.end_parallel()

    shapes = [[m, d], [s, d], [s, d]] + BIAS_SHAPES[bias](heads, m, s)
    return _kernel(name, shapes, [m, d], build)


BIAS_SHAPES = {
    None: lambda heads, m, s: [],
    "column": lambda heads, m, s: [[s]],
    "pair": lambda heads, m, s: [[heads, m, s]],
}
ATTENTION = {"attn": None, "attn_bias": "column", "attn_pair": "pair"}


class KernelSet:
    """The kernels a graph calls, each generated once."""

    def __init__(self, prefix, ime=False):
        """ime: the matrix products on the matrix engine of the SpacemiT K3
        A100 cores (ltx_ime.py)."""
        self.prefix, self.parts, self.ime = prefix, {}, ime
        self._module = ir.Module.create(LOC)
        if ime:
            import ltx_ime

            with LOC:
                for fn in ltx_ime.runtime_functions():
                    self._module.body.append(fn)

    def _add(self, name, make, *args, **options):
        """Generates the function `name`, after the helpers it asks for."""
        with LOC:
            fn = make(name, *args, **options)
            self._module.body.append(fn)
        self.parts[name] = fn

    def _gemm(self):
        name = f"{self.prefix}_gemm_block"
        if name not in self.parts:
            self._add(name, gemm_block)
        return name

    def _helper(self, kind):
        import ltx_ime

        name = f"{self.prefix}_{kind}"
        if name not in self.parts:
            self._add(name, ltx_ime.HELPERS[kind])
        return name

    def get(self, kind, *args, tcm=None) -> str:
        """The name of the kernel `kind` for the shapes `args`. tcm: the words
        of TCM per thread for a conv3d on the matrix engine, if not all."""
        if any(a <= 0 for a in args):
            raise ValueError(f"{kind} of shape {args}")
        tag = "x".join(str(a) for a in args)
        name = f"{self.prefix}_{kind}_{tag}"
        options = {}
        if tcm is not None:
            if not self.ime or kind != "conv3d":
                raise ValueError(f"{kind} with a TCM size")
            name, options = f"{name}_tcm{tcm}", {"tcm": tcm}
        if name not in self.parts:
            if self.ime and kind in ("linear", "conv3d", *ATTENTION):
                import ltx_ime

                if kind in ATTENTION:
                    args += (ATTENTION[kind],)
                make = getattr(ltx_ime, "attn" if kind in ATTENTION else kind)
                self._add(name, make, self._helper, *args, **options)
            elif kind == "linear":
                self._add(name, linear, self._gemm(), *args)
            elif kind == "conv3d":
                self._add(name, conv3d, self._gemm(), *args)
            elif kind in ATTENTION:
                self._add(name, attention, *args, bias=ATTENTION[kind])
            else:
                raise ValueError(kind)
        return name

    def module(self) -> str:
        self._module.operation.verify()
        return str(self._module)

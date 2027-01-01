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

import math

import numpy

PANEL = 128  # output columns of a weight panel
ROWS = 5  # rows of a register tile: 5 * 4 accumulators + 2 * 4 weights
KC = 2048  # K steps per cache block
MC = 32 * ROWS  # rows of x per parallel unit of `linear`
PTR = "!llvm.ptr"

V8F, V8I = "vector<[8]xf32>", "vector<[8]xi32>"
V4F = "vector<[4]xf32>"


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
    """The lines of a function body, constants hoisted to its entry."""

    def __init__(self):
        self.lines, self.const_lines, self.consts = [], [], {}
        self.n = 0
        self.depth = 1

    def emit(self, text):
        self.lines.append("  " * self.depth + text)

    def op(self, text):
        self.n += 1
        self.emit(f"%v{self.n} = {text}")
        return f"%v{self.n}"

    def const(self, value, ty):
        key = (repr(value), ty)
        if key not in self.consts:
            name = f"%c{len(self.consts)}"
            lit = (
                f"{float(value):.17e}"
                if ty.endswith(("f32", "f32>"))
                else value
            )
            text = f"dense<{lit}> : {ty}" if ty[0] == "v" else f"{lit} : {ty}"
            self.const_lines.append(f"  {name} = arith.constant {text}")
            self.consts[key] = name
        return self.consts[key]

    # index arithmetic
    def x(self, v):
        return self.const(v, "index") if isinstance(v, int) else v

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
        return self.op(f"arith.{name} {self.x(a)}, {self.x(b)} : index")

    def add(self, a, b):
        return self.bin("addi", a, b)

    def sub(self, a, b):
        return self.bin("subi", a, b)

    def mul(self, a, b):
        return self.bin("muli", a, b)

    def min(self, a, b):
        return self.bin("minsi", a, b)

    def cmp(self, pred, a, b):
        return self.op(f"arith.cmpi {pred}, {self.x(a)}, {self.x(b)} : index")

    # memory: pointers, offsets in 4-byte elements
    def ptr(self, base, off=0):
        if off == 0:
            return base
        i = self.op(f"arith.index_cast {self.x(off)} : index to i64")
        return self.op(
            f"llvm.getelementptr {base}[{i}] : ({PTR}, i64) -> {PTR}, f32"
        )

    def load(self, base, off, ty):
        return self.op(
            f"llvm.load {self.ptr(base, off)} <alignment = 4> : {PTR} -> {ty}"
        )

    def store(self, v, base, off, ty):
        p = self.ptr(base, off)
        self.emit(f"llvm.store {v}, {p} <alignment = 4> : {ty}, {PTR}")

    def fbin(self, name, a, b, ty):
        return self.op(f"arith.{name} {a}, {b} : {ty}")

    def fma(self, a, b, c, ty):
        return self.op(f"math.fma {a}, {b}, {c} : {ty}")

    def splat(self, s, ty):
        return self.op(f"vector.broadcast {s} : f32 to {ty}")

    def lanes(self, per_vscale):
        return self.mul(self.op("vector.vscale"), per_vscale)

    def address(self, mem, mtype):
        """The address of a memref's first element; the kernels take
        contiguous memrefs."""
        rank = mtype.split("xf32")[0].count("x") + 1
        base = self.op(
            f"memref.extract_aligned_pointer_as_index {mem} : {mtype} -> index"
        )
        self.n += 1
        t = f"%m{self.n}"
        self.emit(
            f"{t}b, {t}o, {t}s:{rank}, {t}t:{rank} = "
            f"memref.extract_strided_metadata {mem} : {mtype} -> memref<f32>, "
            + ", ".join(["index"] * (1 + 2 * rank))
        )
        a = self.add(base, self.mul(f"{t}o", 4))
        a = self.op(f"arith.index_cast {a} : index to i64")
        p = self.op(f"llvm.inttoptr {a} : i64 to {PTR}")
        return p

    def scratch(self, elements):
        """A heap buffer; free with self.free."""
        self.n += 1
        m, ty = f"%b{self.n}", f"memref<{elements}xf32>"
        self.emit(f"{m} = memref.alloc() alignment = 64 : {ty}")
        return (m, ty), self.address(m, ty)

    def free(self, buf):
        self.emit(f"memref.dealloc {buf[0]} : {buf[1]}")

    # structure
    def loop(self, lo, hi, step=1, inits=(), ty=None):
        """Opens an scf.for; returns (iv, iter args, results)."""
        self.n += 1
        iv, tag = f"%i{self.n}", f"%r{self.n}"
        lo, hi, step = self.x(lo), self.x(hi), self.x(step)
        head = f"scf.for {iv} = {lo} to {hi} step {step}"
        if not inits:
            self.emit(head + " {")
            args, res = [], []
        else:
            n = len(inits)
            args = [f"{tag}a{i}" for i in range(n)]
            pairs = ", ".join(f"{a} = {v}" for a, v in zip(args, inits))
            tys = ", ".join([ty] * n)
            self.emit(f"{tag}:{n} = {head} iter_args({pairs}) -> ({tys}) {{")
            res = [f"{tag}#{i}" for i in range(n)]
        self.depth += 1
        return iv, args, res

    def end(self, values=(), ty=None):
        if values:
            tys = ", ".join([ty] * len(values))
            self.emit(f"scf.yield {', '.join(values)} : {tys}")
        self.depth -= 1
        self.emit("}")

    def parallel(self, n):
        self.n += 1
        iv = f"%p{self.n}"
        self.emit(
            f"scf.parallel ({iv}) = ({self.x(0)}) to ({self.x(n)}) "
            f"step ({self.x(1)}) {{"
        )
        self.depth += 1
        return iv

    def end_parallel(self):
        self.emit("scf.reduce")
        self.end()

    def when(self, cond):
        self.emit(f"scf.if {cond} {{")
        self.depth += 1

    def otherwise(self):
        self.depth -= 1
        self.emit("} else {")
        self.depth += 1

    def text(self):
        return "\n".join(self.const_lines + self.lines)


def mem(shape):
    """A contiguous memref at any offset: all that the kernels take."""
    strides = [math.prod(shape[i + 1 :]) for i in range(len(shape))]
    dims = "x".join(map(str, shape))
    return f"memref<{dims}xf32, strided<{strides}, offset: ?>>"


def _kernel(name, in_shapes, out_shape, build) -> str:
    """A function of memrefs, the last one for the result: the buffer is the
    caller's, so that the compiler sees where it is allocated and frees it."""
    f = Body()
    tys = [mem(s) for s in (*in_shapes, out_shape)]
    build(f, *(f.address(f"%a{i}", t) for i, t in enumerate(tys)))
    f.emit("return")
    sig = ", ".join(f"%a{i}: {t}" for i, t in enumerate(tys))
    return (
        f"func.func @{name}({sig}) "
        f"attributes {{llvm.emit_c_interface}} {{\n{f.text()}\n}}\n"
    )


# ---------------------------------------------------------------------------
# Matrix product
# ---------------------------------------------------------------------------


def _tile(f, r, x, xs, w, b, out, os, k, first):
    """`r` rows of one strip of a panel over k (even, > 0) K steps."""
    accs = []
    for i in range(r):
        old = f.load(out, f.mul(os, i), V8F)
        bias = f.load(b, 0, V8F)
        accs.append(f.op(f"arith.select {first}, {bias}, {old} : {V8F}"))
    half = f.bin("divui", k, 2)
    kk, a, res = f.loop(0, half, 1, accs, V8F)
    v = f.load(w, f.mul(kk, PANEL), V8I)
    lo = f.op(f"arith.shli {v}, {f.const(16, V8I)} : {V8I}")
    hi = f.op(f"arith.andi {v}, {f.const(-65536, V8I)} : {V8I}")
    hi = f.op(f"arith.bitcast {hi} : {V8I} to {V8F}")
    lo = f.op(f"arith.bitcast {lo} : {V8I} to {V8F}")
    k2 = f.mul(kk, 2)
    for j, wv in enumerate((hi, lo)):
        a = [
            f.fma(
                f.splat(
                    f.load(x, f.add(f.add(f.mul(xs, i), k2), j), "f32"), V8F
                ),
                wv,
                a[i],
                V8F,
            )
            for i in range(r)
        ]
    f.end(a, V8F)
    for i in range(r):
        f.store(res[i], out, f.mul(os, i), V8F)


def gemm_block(name) -> str:
    """name(x, x row stride, w (one panel), b, out, out row stride, m, k):
    out[m, PANEL] = x[m, k] w + b. Strides in elements."""
    f = Body()
    lanes = f.lanes(8)
    k0, _, _ = f.loop(0, "%k", KC)
    kn = f.min(f.sub("%k", k0), KC)
    first = f.cmp("eq", k0, 0)
    s, _, _ = f.loop(0, PANEL, lanes)
    # word [k / 2][PANEL]: k * PANEL / 2
    w = f.ptr("%w", f.add(f.mul(k0, PANEL // 2), s))
    b = f.ptr("%b", s)
    full = f.mul(f.bin("divui", "%m", ROWS), ROWS)

    def rows(i, r):
        x = f.ptr("%x", f.add(f.mul(i, "%xs"), k0))
        out = f.ptr("%out", f.add(f.mul(i, "%os"), s))
        _tile(f, r, x, "%xs", w, b, out, "%os", kn, first)

    i, _, _ = f.loop(0, full, ROWS)
    rows(i, ROWS)
    f.end()
    rest = f.sub("%m", full)
    for r in range(1, ROWS):
        f.when(f.cmp("eq", rest, r))
        rows(full, r)
        f.end()
    f.end()
    f.end()
    f.emit("return")
    args = [("x", PTR), ("xs", "index"), ("w", PTR), ("b", PTR)]
    args += [("out", PTR), ("os", "index"), ("m", "index"), ("k", "index")]
    sig = ", ".join(f"%{a}: {t}" for a, t in args)
    return f"func.func private @{name}({sig}) {{\n{f.text()}\n}}\n"


def _call_gemm(f, gemm, x, xs, w, b, out, os, m, k):
    vals = ", ".join([x, f.x(xs), w, b, out, f.x(os), f.x(m), f.x(k)])
    f.emit(
        f"func.call @{gemm}({vals}) : ({PTR}, index, {PTR}, {PTR}, {PTR}, "
        "index, index, index) -> ()"
    )


def linear(name, gemm, m, k, n) -> str:
    if n % PANEL or k % 2:
        raise ValueError(f"linear {k} -> {n}")
    panels, blocks = n // PANEL, -(-m // MC)

    def build(f, x, w, b, out):
        u = f.parallel(panels * blocks)
        p, i = f.bin("divui", u, blocks), f.bin("remui", u, blocks)
        m0 = f.mul(i, MC)
        _call_gemm(
            f,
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
        f.store(f.load(src, i, V8F), dst, i, V8F)
        f.end()
    if whole < n:
        i, _, _ = f.loop(whole, n)
        f.store(f.load(src, i, "f32"), dst, i, "f32")
        f.end()


def _zero(f, dst, n):
    if n % PANEL:
        raise ValueError(n)
    i, _, _ = f.loop(0, n, f.lanes(8))
    f.store(f.const(0.0, V8F), dst, i, V8F)
    f.end()


def conv3d(name, gemm, fr, h, w, c, n) -> str:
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
                inside = f.op(
                    f"arith.andi {f.cmp('sge', yy, 0)}, "
                    f"{f.cmp('slt', yy, h)} : i1"
                )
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
        _call_gemm(
            f,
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


def _exp(f, x, ty=V8F):
    """exp(x), x clamped to [-87, 88]: 2^n p(r), p of degree 6 on
    |r| <= ln(2) / 2 (relative error about 1e-7)."""
    ity = ty.replace("f32", "i32")
    x = f.fbin("maxnumf", x, f.const(-87.0, ty), ty)
    x = f.fbin("minnumf", x, f.const(88.0, ty), ty)
    magic = f.const(12582912.0, ty)
    # round to nearest through the mantissa: no conversion with a set mode
    t = f.fma(x, f.const(1.4426950408889634, ty), magic, ty)
    n = f.fbin("subf", t, magic, ty)
    r = f.fma(n, f.const(-0.693145751953125, ty), x, ty)
    r = f.fma(n, f.const(-1.428606765330187e-06, ty), r, ty)
    coef = [1 / 720, 1 / 120, 1 / 24, 1 / 6, 0.5, 1.0, 1.0]
    p = f.const(coef[0], ty)
    for c in coef[1:]:
        p = f.fma(p, r, f.const(c, ty), ty)
    # the integer n is in the low bits of t
    e = f.op(f"arith.bitcast {t} : {ty} to {ity}")
    e = f.op(f"arith.shli {e}, {f.const(23, ity)} : {ity}")
    q = f.op(f"arith.bitcast {p} : {ty} to {ity}")
    q = f.op(f"arith.addi {q}, {e} : {ity}")
    return f.op(f"arith.bitcast {q} : {ity} to {ty}")


def attention(name, m, s, d, heads, bias) -> str:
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
        f.store(f.load(src, j, "f32"), dst, f.mul(j, sp), "f32")
        f.end()
        src = f.ptr(v, f.add(f.mul(i, d), h0))
        dst = f.ptr(vv, f.mul(i, hd))
        j, _, _ = f.loop(0, hd, f.lanes(4))
        f.store(f.load(src, j, V4F), dst, j, V4F)
        f.end()
        f.end()
        if sp != s:
            j, _, _ = f.loop(0, hd)
            i, _, _ = f.loop(s, sp)
            f.store(f.const(0.0, "f32"), kt, f.add(f.mul(j, sp), i), "f32")
            f.end()
            f.end()

        def rows(i0, n):
            bias_row = f.mul(f.add(f.mul(h, m), i0), s)
            qp = f.ptr(q, f.add(f.mul(i0, d), h0))
            op = f.ptr(out, f.add(f.mul(i0, d), h0))
            lanes = f.lanes(8)
            c, _, _ = f.loop(0, sp, lanes)
            zero = f.const(0.0, V8F)
            kk, a, res = f.loop(0, hd, 1, [zero] * n, V8F)
            kv = f.load(kt, f.add(f.mul(kk, sp), c), V8F)
            a = [
                f.fma(
                    f.splat(f.load(qp, f.add(kk, t * d), "f32"), V8F),
                    kv,
                    a[t],
                    V8F,
                )
                for t in range(n)
            ]
            f.end(a, V8F)
            scale = f.const(hd**-0.5, V8F)
            for t in range(n):
                val = f.fbin("mulf", res[t], scale, V8F)
                f.store(val, sc, f.add(c, t * sp), V8F)
            f.end()
            for t in range(n):
                row = f.ptr(sc, t * sp)
                if bias:
                    line = rest[0]
                    if bias == "pair":
                        line = f.ptr(line, f.add(bias_row, t * s))
                    i, _, _ = f.loop(0, s)
                    val = f.fbin(
                        "addf",
                        f.load(row, i, "f32"),
                        f.load(line, i, "f32"),
                        "f32",
                    )
                    f.store(val, row, i, "f32")
                    f.end()
                if sp != s:
                    i, _, _ = f.loop(s, sp)
                    f.store(f.const(-1.0e30, "f32"), row, i, "f32")
                    f.end()
                # softmax over [0, sp): the padding has weight 0
                low = f.const(-1.0e30, V8F)
                c, a, res = f.loop(0, sp, lanes, [low], V8F)
                mx = f.fbin("maxnumf", a[0], f.load(row, c, V8F), V8F)
                f.end([mx], V8F)
                top = f.op(
                    f"vector.reduction <maxnumf>, {res[0]} : {V8F} into f32"
                )
                topv = f.splat(top, V8F)
                c, a, res = f.loop(0, sp, lanes, [f.const(0.0, V8F)], V8F)
                e = f.fbin("subf", f.load(row, c, V8F), topv, V8F)
                far = f.op(
                    f"arith.cmpf olt, {e}, {f.const(-87.0, V8F)} : {V8F}"
                )
                e = _exp(f, e)
                e = f.op(
                    f"arith.select {far}, {f.const(0.0, V8F)}, {e} : "
                    f"vector<[8]xi1>, {V8F}"
                )
                f.store(e, row, c, V8F)
                f.end([f.fbin("addf", a[0], e, V8F)], V8F)
                tot = f.op(
                    f"vector.reduction <add>, {res[0]} "
                    f"fastmath<reassoc> : {V8F} into f32"
                )
                inv = f.splat(
                    f.fbin("divf", f.const(1.0, "f32"), tot, "f32"), V8F
                )
                c, _, _ = f.loop(0, sp, lanes)
                val = f.fbin("mulf", f.load(row, c, V8F), inv, V8F)
                f.store(val, row, c, V8F)
                f.end()
            c, _, _ = f.loop(0, hd, f.lanes(4))
            zero = f.const(0.0, V4F)
            i, a, res = f.loop(0, s, 1, [zero] * n, V4F)
            val = f.load(vv, f.add(f.mul(i, hd), c), V4F)
            a = [
                f.fma(
                    f.splat(f.load(sc, f.add(i, t * sp), "f32"), V4F),
                    val,
                    a[t],
                    V4F,
                )
                for t in range(n)
            ]
            f.end(a, V4F)
            for t in range(n):
                f.store(res[t], op, f.add(c, t * d), V4F)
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

    def _gemm(self):
        name = f"{self.prefix}_gemm_block"
        if name not in self.parts:
            self.parts[name] = gemm_block(name)
        return name

    def _helper(self, kind):
        import ltx_ime

        name = f"{self.prefix}_{kind}"
        if name not in self.parts:
            self.parts[name] = ltx_ime.HELPERS[kind](name)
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
                text = make(name, self._helper, *args, **options)
            elif kind == "linear":
                text = linear(name, self._gemm(), *args)
            elif kind == "conv3d":
                text = conv3d(name, self._gemm(), *args)
            elif kind in ATTENTION:
                text = attention(name, *args, bias=ATTENTION[kind])
            else:
                raise ValueError(kind)
            self.parts[name] = text
        return name

    def module(self) -> str:
        parts = list(self.parts.values())
        if self.ime:
            parts.insert(
                0,
                "func.func private @buddy_spacemit_tcm_here(i64, i64) -> i64 "
                "attributes {llvm.emit_c_interface}\n"
                "func.func private @buddy_spacemit_tcm_pair(i64, i64, i64) -> "
                "i64 attributes {llvm.emit_c_interface}\n",
            )
        return "module {\n" + "\n".join(parts) + "}\n"

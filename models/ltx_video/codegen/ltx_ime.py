# ===- ltx_ime.py - LTX-Video kernels for the SpacemiT K3 A100 cores ------===//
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
# The matrix products of ltx_kernels.py (linear, conv3d, attention) on the
# matrix engine of the A100 cores: smt.vfwmadot (ime.intr.vfmadot),
#
#   C[8, 8] += A[8, 8] B[8, 8]^T,  A and B fp16, C f32
#
# one register per operand, two for C. The interfaces, f32 row-major
# activations included, are those of ltx_kernels.py; only the packed weights
# differ. The code is for VLEN 1024 (vscale 16) only.
#
# Precision. fp16 operands alone are not enough for the transformer (the
# denoising amplifies the rounding: relative error 0.1 in the final latents).
# An f32 value x is split in two fp16 values, hi = fp16(x) and
# lo = fp16(x - hi), about 22 bits together. A linear layer computes
# hi W + lo W, a product of two activations hi hi + hi lo + lo hi. The bf16
# weights fit in one fp16, and one fp16 is enough for the activations of the
# convolutions of the VAE decoder.
#
# smt.vfwmadot takes fp16 subnormals (below 2^-14) for zero. Everything is
# scaled by powers of two first, away from them: the weights by W_SCALE, the
# split activations so that the largest value of a block is in [2^14, 2^15).
#
# A tile is 16 rows x 32 columns: 2 x 4 accumulators, 16 registers. K goes in
# steps of 8. Offsets are in 4-byte words: a block of 8 x 8 fp16 is 32 words,
# the 8 accumulators of a tile, [2][4][8 rows][8 columns] f32, 512 words.
#
# ===----------------------------------------------------------------------===//

import numpy
from buddy_mlir import ir
from buddy_mlir.dialects import arith, func, ime, llvm, math, vector
from ltx_kernels import (
    BIAS_SHAPES,
    F16,
    F32,
    I1,
    I32,
    I64,
    INDEX,
    LOC,
    PTR,
    V8F,
    _exp_or_zero,
    _kernel,
    _reduce,
    _zero,
    function,
    pad,
    vec,
)

ROWS, COLS = 16, 32  # a tile
BLOCK = 32  # words of an 8 x 8 fp16 block
ACC = 512  # words of the accumulators of a tile
KSTEPS = 64  # K steps per cache block of `linear`
GROUP = 8  # panels of 32 columns per cache block of `linear`
W_SCALE = 4096.0  # of the packed weights
P_SCALE = 32768.0  # of the softmax
CONV_VOXELS = 512  # voxels per parallel unit of `conv3d` without the TCM
THREADS = 8

# The TCM: 768 KiB per core pair (runtime/spacemit/BuddySpacemitTcm.c), half
# for each thread; the thread pool pins the threads in order. A core loads
# from it at the full rate whatever the others do, while four cores that load
# blocks like these from their 1 MiB L2 get a third of it. Without a TCM the
# kernels read the same operands from memory.
TCM_WORDS = 384 * 1024 // 4  # of a thread

VH, VF = vec(4, F16), vec(4, F32)  # one block: 64 lanes
VH2, VH4, VH8 = vec(8, F16), vec(16, F16), vec(32, F16)
V8 = ir.VectorType.get([8], F32, loc=LOC)


def pack_matrix(w: numpy.ndarray) -> numpy.ndarray:
    """w [K, N] -> fp16 [N / 32][K / 8][4][8 columns][8 rows], N padded, times
    W_SCALE, two fp16 per f32 element."""
    k, n = w.shape
    if k % 16:
        raise ValueError(f"K {k}")
    if abs(w).max() * W_SCALE > 65504:
        raise ValueError("a weight is out of range")
    full = numpy.zeros((k, pad(n, COLS)), numpy.float16)
    full[:, :n] = w * W_SCALE
    full = full.reshape(k // 8, 8, -1, 4, 8).transpose(2, 0, 3, 4, 1)
    full = numpy.ascontiguousarray(full)
    return full.view(numpy.float32).reshape(-1, k // 8, 128)


def pack_bias(b: numpy.ndarray) -> numpy.ndarray:
    out = numpy.zeros(pad(b.size, COLS), numpy.float32)
    out[: b.size] = b
    return out


def _parts(v, n, ty=VH):
    """The first n blocks of a group of registers."""
    return [vector.scalable_extract(ty, v, 4 * i) for i in range(n)]


def _madot(accs, a, b):
    """accs[m * 4 + n] += a[m] b[n]^T"""
    return [
        ime.intr_vfmadot(VF, vd=accs[m * 4 + n], vs1=a[m], vs2=b[n])
        for m in range(len(a))
        for n in range(4)
    ]


def _load_accs(f, p):
    return [f.load(p, i * 64, VF) for i in range(8)]


def _store_accs(f, accs, p):
    for i, v in enumerate(accs):
        f.store(v, p, i * 64)


def _finish(f, accs, p, last, scale, bias):
    """Stores the sums, after the last K step times scale plus the bias."""
    f.when(last)
    by = f.splat(scale, VF)
    out = [
        math.fma(v, by, f.load(bias, i % 4 * 64, VF))
        for i, v in enumerate(accs)
    ]
    _store_accs(f, out, p)
    f.otherwise()
    _store_accs(f, accs, p)
    f.end()


FINISH = [I1, F32, PTR]  # last, scale, bias of _finish


def _func(name, args, build, results=()) -> func.FuncOp:
    return function(name, args, build, results, visibility="private")


def _split(v, hty):
    """f32 -> (hi, lo) fp16"""
    hi = arith.truncf(hty, v)
    back = arith.extf(v.type, hi)
    rest = arith.subf(v, back)
    return hi, arith.truncf(hty, rest)


def _block_scale(f, x, xs, rows, k, lanes):
    """(scale, 1 / scale) of the block x [rows][k] f32: the power of two that
    takes its largest magnitude to [2^14, 2^15)."""
    ty = vec(lanes, F32)
    r, a, res = f.loop(0, rows, 1, [f.const(0.0, ty)])
    j, b, inner = f.loop(0, k, f.lanes(lanes), [a[0]])
    v = f.load(f.ptr(x, f.mul(r, xs)), j, ty)
    v = math.absf(v)
    f.end([arith.maxnumf(b[0], v)])
    f.end([inner[0]])
    top = _reduce("maxnumf", res[0])
    bits = arith.bitcast(I32, top)
    e = arith.shrui(bits, f.const(23, I32))
    e = arith.maxui(e, f.const(27, I32))  # 2^-100
    out = []
    for up in (True, False):
        # 2^(14 - (e - 127)) and its inverse
        a, b = (f.const(268, I32), e) if up else (e, f.const(14, I32))
        n = arith.subi(a, b)
        n = arith.shli(n, f.const(23, I32))
        out.append(arith.bitcast(F32, n))
    return out


# ---------------------------------------------------------------------------
# Helpers, one function each per module
# ---------------------------------------------------------------------------


def gemm_two(name) -> func.FuncOp:
    """One tile of x W, x split: out = init + sum over ks (even) K steps of
    x [ks][hi0, hi1, lo0, lo1], w [ks][4]. Software pipelined: the operands
    of a step are loaded during the previous one (the core is in order); the
    last two steps are after the loop, because nothing follows the last."""

    def build(f, x, w, init, out, ks, *finish):
        accs = _load_accs(f, init)
        inits = accs + [f.load(x, 0, VH4), f.load(w, 0, VH4)]

        def step(accs, a, b, at=None):
            """One K step; loads the operands of the next one from `at`."""
            na = None if at is None else f.load(x, at, VH4)
            aa = _parts(a, 4)
            bb = _parts(b, 4)
            accs = _madot(accs, aa[:2], bb)
            nb = None if at is None else f.load(w, at, VH4)
            return _madot(accs, aa[2:], bb), na, nb

        i, args, res = f.loop(0, f.sub(ks, 2), 2, inits)
        state = args[:8], args[8], args[9]
        base = f.mul(i, 128)
        for n in (1, 2):
            state = step(*state, f.add(base, n * 128))
        f.end(state[0] + [state[1], state[2]])
        state = step(res[:8], res[8], res[9], f.mul(f.sub(ks, 1), 128))
        _finish(f, step(*state)[0], out, *finish)

    return _func(name, [PTR] * 4 + [INDEX] + FINISH, build)


def gemm_pair(name) -> func.FuncOp:
    """One tile of a b^T, both split: out = sum over ks K steps of
    a [ks][hi0, hi1, lo0, lo1] and b [bs words per step][4 hi at 0, 4 lo at
    bl words], times `scale`."""

    def build(f, a, b, bs, bl, out, ks, scale):
        zero = f.const(0.0, VF)
        i, accs, res = f.loop(0, ks, 1, [zero] * 8)
        va = f.load(a, f.mul(i, 128), VH4)
        o = f.mul(i, bs)
        vh = f.load(b, o, VH4)
        vl = f.load(b, f.add(o, bl), VH4)
        aa = _parts(va, 4)
        hh = _parts(vh, 4)
        ll = _parts(vl, 4)
        accs = _madot(accs, aa[:2], hh)
        accs = _madot(accs, aa[2:], hh)
        accs = _madot(accs, aa[:2], ll)
        f.end(accs)
        by = f.splat(scale, VF)
        _store_accs(f, [arith.mulf(v, by) for v in res], out)

    args = [PTR, PTR, INDEX, INDEX, PTR, INDEX, F32]
    return _func(name, args, build)


def gemm_conv(name) -> func.FuncOp:
    """One tile of three neighbouring filter taps (kx = 0, 1, 2) over all
    input channels: x [c / 8][xs words of a row][8 channels] fp16, 16
    voxels from `x` on; w [3][c / 8][4]; cb = c / 8 is even. Software
    pipelined like gemm_two; the last step of a tap loads the first operands
    of the next one (of tap 0 again after the last, which are not used)."""

    def build(f, x, xs, w, init, out, cb, *finish):
        inits = _load_accs(f, init) + [f.load(x, 0, VH2), f.load(w, 0, VH4)]

        def step(state, xo, wo):
            """One K step; loads the operands of the next one."""
            accs, a, b = state[:8], state[8], state[9]
            aa = _parts(a, 2)
            bb = _parts(b, 4)
            na = f.load(x, xo, VH2)
            accs[:4] = _madot(accs[:4], aa[:1], bb)
            nb = f.load(w, wo, VH4)
            accs[4:] = _madot(accs[4:], aa[1:], bb)
            return accs + [na, nb]

        kx, state, res = f.loop(0, 3, 1, inits)
        xt, wt = f.mul(kx, 4), f.mul(f.mul(kx, cb), 128)
        c, inner, r2 = f.loop(0, f.sub(cb, 2), 2, state)
        state = list(inner)
        for n in (1, 2):
            i = f.add(c, n)
            at = f.add(xt, f.mul(i, xs))
            state = step(state, at, f.add(wt, f.mul(i, 128)))
        f.end(state)
        i = f.sub(cb, 1)
        at = f.add(xt, f.mul(i, xs))
        state = step(list(r2), at, f.add(wt, f.mul(i, 128)))
        nx = f.bin("remui", f.add(kx, 1), 3)
        state = step(state, f.mul(nx, 4), f.mul(f.mul(nx, cb), 128))
        f.end(state)
        _finish(f, res[:8], out, *finish)

    args = [PTR, INDEX, PTR, PTR, PTR, INDEX]
    return _func(name, args + FINISH, build)


def pack_two(name, blocks, lanes) -> func.FuncOp:
    """Splits 8 * blocks rows of ks * 8 f32 (row stride xs), those from
    `rows` on zero, times a power of two, whose inverse goes to `inv`, to out [ks][hi x blocks, lo x blocks][8 rows][8]. tmp:
    ks * 8 words. Vectors of [lanes] f32."""
    ty, hty = vec(lanes, F32), vec(lanes, F16)

    def build(f, x, xs, rows, ks, out, tmp, inv):
        k = f.mul(ks, 8)
        rows = f.min(rows, 8 * blocks)
        scale, back = _block_scale(f, x, xs, rows, k, lanes)
        f.store(back, inv, 0)
        by = f.splat(scale, ty)
        low = f.ptr(tmp, f.mul(ks, 4))
        r, _, _ = f.loop(0, 8 * blocks)
        valid = f.cmp("ult", r, rows)
        f.when(valid)
        src = f.ptr(x, f.mul(r, xs))
        j, _, _ = f.loop(0, k, f.lanes(lanes))
        val = arith.mulf(f.load(src, j, ty), by)
        hi, lo = _split(val, hty)
        half = f.bin("divui", j, 2)
        f.store(hi, tmp, half)
        f.store(lo, low, half)
        f.end()
        f.otherwise()
        j, _, _ = f.loop(0, k, f.lanes(lanes))
        f.store(f.const(0.0, ty), tmp, j)
        f.end()
        f.end()
        dst = f.ptr(out, f.mul(r, 4))
        i, _, _ = f.loop(0, ks)
        s, d = f.mul(i, 4), f.mul(i, 2 * blocks * BLOCK)
        for part, off in ((tmp, 0), (low, blocks * BLOCK)):
            vals = [f.load(part, f.add(s, 2 * j), I64) for j in (0, 1)]
            for j in (0, 1):
                f.store(vals[j], dst, f.add(d, off + 2 * j))
        f.end()
        f.end()

    args = [PTR, INDEX, INDEX, INDEX, PTR, PTR, PTR]
    return _func(name, args, build)


def store_tile(name) -> func.FuncOp:
    """The accumulators of a tile -> the f32 rows of out (row stride os):
    `rows` rows of cols (a multiple of 8) columns."""

    def build(f, acc, out, os, rows, cols):
        nb = f.bin("divui", cols, 8)
        m, _, _ = f.loop(0, f.min(rows, ROWS))
        # row m: block row m / 8, line m % 8
        src = f.ptr(
            acc,
            f.add(
                f.mul(f.bin("divui", m, 8), 256),
                f.mul(f.bin("remui", m, 8), 8),
            ),
        )
        dst = f.ptr(out, f.mul(m, os))
        n, _, _ = f.loop(0, nb)
        s, d = f.mul(n, 64), f.mul(n, 8)
        vals = [f.load(src, f.add(s, 2 * j), I64) for j in range(4)]
        for j in range(4):
            f.store(vals[j], dst, f.add(d, 2 * j))
        f.end()
        f.end()

    return _func(name, [PTR, PTR, INDEX, INDEX, INDEX], build)


HELPERS = {
    "gemm_two": gemm_two,
    "gemm_pair": gemm_pair,
    "gemm_conv": gemm_conv,
    "pack_rows": lambda name: pack_two(name, 2, 8),
    "pack_rows_head": lambda name: pack_two(name, 2, 4),
    "pack_cols_head": lambda name: pack_two(name, 4, 4),
    "store_tile": store_tile,
}


def _bias_tile(f, b, dst):
    """The 32 biases at b -> [4][8 rows][8], the same in every row."""
    n, _, _ = f.loop(0, 4)
    v = f.load(b, f.mul(n, 8), V8)
    r, _, _ = f.loop(0, 8)
    o = f.add(f.mul(n, 64), f.mul(r, 8))
    f.store(v, dst, o)
    f.end()
    f.end()


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


TCM_HERE, TCM_PAIR = "buddy_spacemit_tcm_here", "buddy_spacemit_tcm_pair"


def runtime_functions():
    """Declarations of what runtime/spacemit/BuddySpacemitTcm.c provides."""
    fns = []
    for name, n in ((TCM_HERE, 2), (TCM_PAIR, 3)):
        ty = ir.FunctionType.get([I64] * n, [I64])
        fn = func.FuncOp(name, ty, visibility="private", ip=False)
        fn.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
        fns.append(fn)
    return fns


def tcm_of(name) -> func.FuncOp:
    """name(u): the TCM of core pair u / 2 for thread u of THREADS, null when
    there is none or the thread does not run on that pair (fewer threads or
    other cores): two threads never get the same half."""

    def build(f, u):
        pair = arith.index_cast(I64, f.bin("divui", u, 2))
        n, size = f.const(THREADS // 2, I64), f.const(8 * TCM_WORDS, I64)
        here = f.call(TCM_HERE, n, size, results=[I64])[0]
        want = f.call(TCM_PAIR, pair, n, size, results=[I64])[0]
        same = arith.cmpi(arith.CmpIPredicate.eq, here, want)
        return llvm.inttoptr(PTR, arith.select(same, here, f.const(0, I64)))

    return _func(name, [INDEX], build, [PTR])


HELPERS["tcm_of"] = tcm_of


class _Near:
    """Buffers in `words` of TCM at offset `start` of `base` (may be null)."""

    def __init__(self, f, base, start, words):
        self.f, self.base, self.at, self.end = f, base, start, words
        null = llvm.mlir_zero(PTR)
        self.some = llvm.icmp(llvm.ICmpPredicate.ne, base, null)
        self.used = 0

    def buffer(self, words, other):
        """A buffer of `words` in the TCM; `other` without a TCM or when it
        is full."""
        if self.used + words > self.end:
            return other
        at = self.f.ptr(self.base, self.f.add(self.at, self.used))
        self.used += words
        return arith.select(self.some, at, other)

    def copy(self, src, dst, words):
        """`words`, rounded up to a multiple of 256, from src to a buffer whose
        `other` is src: nothing without a TCM."""
        f = self.f
        f.when(self.some)
        i, _, _ = f.loop(0, words, 256)
        f.store(f.load(src, i, VH8), dst, i)
        f.end()
        f.end()


def _tcm_base(f, helper, u):
    return f.call(helper("tcm_of"), u, results=[PTR])[0]


def linear(name, helper, m, k, n) -> func.FuncOp:
    if n % COLS or k % 128:
        raise ValueError(f"linear {k} -> {n}")
    pack, gemm, store = (
        helper(h) for h in ("pack_rows", "gemm_two", "store_tile")
    )
    tiles, panels, ks = -(-m // ROWS), n // COLS, k // 8
    # Every thread takes a range of panels, or of rows if these are few.
    by_panel = panels >= THREADS

    def build(f, x, w, b, out):
        xb, xp = f.scratch(tiles * ks * 128)
        ib, inv = f.scratch(tiles)
        t = f.parallel(tiles)
        tb, tmp = f.scratch(k)
        row = f.mul(t, ROWS)
        f.call(
            pack,
            f.ptr(x, f.mul(row, k)),
            k,
            f.sub(m, row),
            ks,
            f.ptr(xp, f.mul(t, ks * 128)),
            tmp,
            f.ptr(inv, t),
        )
        f.free(tb)
        f.end_parallel()

        def share(u, total):
            return f.bin("divui", f.mul(u, total), THREADS)

        u = f.parallel(THREADS)
        p0, p1, t0, t1 = 0, panels, 0, tiles
        if by_panel:
            p0, p1 = share(u, panels), share(f.add(u, 1), panels)
        else:
            t0, t1 = share(u, tiles), share(f.add(u, 1), tiles)
        most = tiles if by_panel else -(-tiles // THREADS)
        ab, acc = f.scratch(GROUP * most * ACC)
        bb, bias = f.scratch(GROUP * 256)
        zb, zero = f.scratch(ACC)
        _zero(f, zero, ACC)
        g, _, _ = f.loop(p0, p1, GROUP)
        width = f.min(f.sub(p1, g), GROUP)
        j, _, _ = f.loop(0, width)
        _bias_tile(
            f,
            f.ptr(b, f.mul(f.add(g, j), COLS)),
            f.ptr(bias, f.mul(j, 256)),
        )
        f.end()
        near = _Near(
            f,
            _tcm_base(f, helper, u),
            f.mul(f.bin("remui", u, 2), TCM_WORDS),
            TCM_WORDS,
        )
        k0, _, _ = f.loop(0, ks, KSTEPS)
        kn = f.min(f.sub(ks, k0), KSTEPS)
        # the weights of this block, contiguous per panel in the TCM
        near.used = 0
        wm = f.ptr(w, f.mul(f.add(f.mul(g, ks), k0), 128))
        wk = near.buffer(GROUP * KSTEPS * 128, wm)
        ws = f.select(near.some, KSTEPS, ks)
        j, _, _ = f.loop(0, width)
        near.copy(
            f.ptr(wm, f.mul(f.mul(j, ks), 128)),
            f.ptr(wk, f.mul(f.mul(j, ws), 128)),
            f.mul(kn, 128),
        )
        f.end()
        first = f.cmp("eq", k0, 0)
        last = f.cmp("eq", f.add(k0, kn), ks)
        t, _, _ = f.loop(t0, t1)
        near.used = GROUP * KSTEPS * 128
        xm = f.ptr(xp, f.mul(f.add(f.mul(t, ks), k0), 128))
        xk = near.buffer(KSTEPS * 128, xm)
        near.copy(xm, xk, f.mul(kn, 128))
        scale = f.load(inv, t, F32)
        scale = arith.mulf(scale, f.const(1 / W_SCALE, F32))
        j, _, _ = f.loop(0, width)
        slot = f.add(f.mul(f.sub(t, t0), GROUP), j)
        a = f.ptr(acc, f.mul(slot, ACC))
        init = arith.select(first, zero, a)
        p = f.add(g, j)
        f.call(
            gemm,
            xk,
            f.ptr(wk, f.mul(f.mul(j, ws), 128)),
            init,
            a,
            kn,
            last,
            scale,
            f.ptr(bias, f.mul(j, 256)),
        )
        f.when(last)
        row = f.mul(t, ROWS)
        f.call(
            store,
            a,
            f.ptr(out, f.add(f.mul(row, n), f.mul(p, COLS))),
            n,
            f.sub(m, row),
            COLS,
        )
        f.end()
        f.end()
        f.end()
        f.end()
        f.end()
        f.free(ab)
        f.free(bb)
        f.free(zb)
        f.end_parallel()
        f.free(xb)
        f.free(ib)

    shapes = [[m, k], [panels, ks, 128], [n]]
    return _kernel(name, shapes, [m, n], build)


def _conv_block(rows, tiles, cb, panels, line, tcm):
    """Panels and rows of a parallel unit of conv3d: the weights of 3 taps for
    these panels, a row of the input and the accumulators fill the `tcm` words
    of a thread. None if one panel and one row do not fit.

    More rows use a copy of the weights more often, more panels one of the
    input. Per K step, the copies take about 160 ns for the 512 bytes of
    weights (from DRAM, 8 threads) and 10 ns for the 256 of the input (L2)."""
    best = None
    group = 1
    while group <= panels:
        left = tcm - group * 3 * cb * 128 - pad(line, 256)
        count = min(left // (group * tiles * ACC), rows)
        if count > 0:
            cost = 160 / (count * tiles) + 10 / group
            best = min(best or (cost, group, count), (cost, group, count))
        group *= 2
    return best and best[1:]


def conv3d(name, helper, fr, h, w, c, n, tcm=TCM_WORDS) -> func.FuncOp:
    """3 x 3 x 3, stride 1; zeros around each frame, the first and the last
    frame repeated in time. The input is packed to fp16
    [fr][h + 2][c / 8][w + 2, padded][8] with zeros around each frame: 16
    voxels of a row are contiguous at every filter tap. A thread uses `tcm`
    words of its TCM, or none if the smallest block does not fit."""
    if c % 128:
        raise ValueError(f"conv3d of {c} channels")
    gemm, store = helper("gemm_conv"), helper("store_tile")
    cb, panels = c // 8, pad(n, COLS) // COLS
    tiles = -(-w // ROWS)
    xs = (tiles * ROWS + 2) * 4  # words of a row of one channel block
    line = cb * xs  # words of a row
    rows = fr * h
    block = _conv_block(rows, tiles, cb, panels, line, tcm)
    group, chunk = block or (1, max(1, CONV_VOXELS // (tiles * ROWS)))
    chunks, groups = -(-rows // chunk), -(-panels // group)
    units = chunks * groups
    taps = 3 * cb * 128  # words of the weights of a panel for kx = 0, 1, 2

    def build(f, x, wt, b, out):
        # copies of a row read up to 256 words at its end
        xb, xp = f.scratch(fr * (h + 2) * line + 256)
        u = f.parallel(fr * (h + 2))
        t, y = f.bin("divui", u, h + 2), f.bin("remui", u, h + 2)
        dst = f.ptr(xp, f.mul(u, line))
        i, _, _ = f.loop(0, line // 128 * 128, f.lanes(8))
        f.store(f.const(0.0, V8F), dst, i)
        f.end()
        i, _, _ = f.loop(line // 128 * 128, line)
        f.store(f.const(0.0, F32), dst, i)
        f.end()
        inside = arith.andi(f.cmp("sge", y, 1), f.cmp("sle", y, h))
        f.when(inside)
        tb, tmp = f.scratch(c // 2)
        src = f.ptr(x, f.mul(f.add(f.mul(t, h), f.sub(y, 1)), w * c))
        xi, _, _ = f.loop(0, w)
        voxel = f.ptr(src, f.mul(xi, c))
        i, _, _ = f.loop(0, c, f.lanes(8))
        v = f.load(voxel, i, V8F)
        v = arith.truncf(VH2, v)
        f.store(v, tmp, f.bin("divui", i, 2))
        f.end()
        col = f.ptr(dst, f.mul(f.add(xi, 1), 4))
        i, _, _ = f.loop(0, cb)
        s, d = f.mul(i, 4), f.mul(i, xs)
        vals = [f.load(tmp, f.add(s, 2 * j), I64) for j in (0, 1)]
        for j in (0, 1):
            f.store(vals[j], col, f.add(d, 2 * j))
        f.end()
        f.end()
        f.free(tb)
        f.end()
        f.end_parallel()

        # A unit: `group` panels of output channels for `chunk` rows of
        # voxels. Every thread takes every THREADS-th one: those that run at
        # the same time read the same rows of the input.
        u = f.parallel(THREADS)
        ab, acc = f.scratch(group * chunk * tiles * ACC)
        bb, bias = f.scratch(group * 256)
        zb, zero = f.scratch(ACC)
        _zero(f, zero, ACC)
        base = _tcm_base(f, helper, u) if block else llvm.mlir_zero(PTR)
        near = _Near(f, base, f.mul(f.bin("remui", u, 2), TCM_WORDS), tcm)
        unit, _, _ = f.loop(u, units, THREADS)
        q, g = f.bin("divui", unit, groups), f.bin("remui", unit, groups)
        r0, p0 = f.mul(q, chunk), f.mul(g, group)
        count = f.min(f.sub(rows, r0), chunk)
        width = f.min(f.sub(panels, p0), group)
        j, _, _ = f.loop(0, width)
        _bias_tile(
            f,
            f.ptr(b, f.mul(f.add(p0, j), COLS)),
            f.ptr(bias, f.mul(j, 256)),
        )
        f.end()
        tap, _, _ = f.loop(0, 9)
        kt, ky = f.bin("divui", tap, 3), f.bin("remui", tap, 3)
        first, last = f.cmp("eq", tap, 0), f.cmp("eq", tap, 8)
        near.used = 0
        wm = f.ptr(wt, f.mul(f.add(f.mul(p0, 9), tap), taps))
        wk = near.buffer(group * taps, wm)
        ws = f.select(near.some, taps, 9 * taps)
        j, _, _ = f.loop(0, width)
        near.copy(
            f.ptr(wm, f.mul(j, 9 * taps)), f.ptr(wk, f.mul(j, taps)), taps
        )
        f.end()
        ak = near.buffer(group * chunk * tiles * ACC, acc)
        r, _, _ = f.loop(0, count)
        row = f.add(r0, r)
        t, y = f.bin("divui", row, h), f.bin("remui", row, h)
        tt = f.sub(f.add(t, kt), 1)
        tt = f.bin("maxsi", f.bin("minsi", tt, fr - 1), 0)
        xm = f.ptr(xp, f.mul(f.add(f.mul(tt, h + 2), f.add(y, ky)), line))
        near.used = group * (taps + chunk * tiles * ACC)
        xk = near.buffer(pad(line, 256), xm)
        near.copy(xm, xk, line)
        j, _, _ = f.loop(0, width)
        i, _, _ = f.loop(0, tiles)
        at = f.add(f.mul(f.add(f.mul(r, group), j), tiles), i)
        a = f.ptr(ak, f.mul(at, ACC))
        init = arith.select(first, zero, a)
        f.call(
            gemm,
            f.ptr(xk, f.mul(i, ROWS * 4)),
            xs,
            f.ptr(wk, f.mul(j, ws)),
            init,
            a,
            cb,
            last,
            1 / W_SCALE,
            f.ptr(bias, f.mul(j, 256)),
        )
        f.when(last)
        x0, n0 = f.mul(i, ROWS), f.mul(f.add(p0, j), COLS)
        o = f.add(f.mul(f.add(f.mul(row, w), x0), n), n0)
        f.call(
            store, a, f.ptr(out, o), n, f.sub(w, x0), f.min(f.sub(n, n0), COLS)
        )
        f.end()
        f.end()
        f.end()
        f.end()
        f.end()
        f.end()
        f.free(ab)
        f.free(bb)
        f.free(zb)
        f.end_parallel()
        f.free(xb)

    if n % 8:
        raise ValueError(f"conv3d to {n} channels")
    shapes = [[fr, h, w, c], [panels, 27 * cb, 128], [panels * COLS]]
    return _kernel(name, shapes, [fr, h, w, n], build)


def _reduce_rows(f, v, tmp, kind):
    """v: two blocks (V8F). Per line of 8 the `kind` of its elements in both
    blocks, as f32 values."""
    lo, hi = _parts(v, 2, VF)
    op = {"maxnumf": arith.maxnumf, "add": arith.addf}[kind]
    f.store(op(lo, hi), tmp, 0)
    fast = kind == "add"
    return [_reduce(kind, f.load(tmp, r * 8, V8), fast) for r in range(8)]


def _spread_rows(f, vals, tmp):
    """vals[r] in line r of two blocks."""
    for r, v in enumerate(vals):
        line = f.splat(v, V8)
        f.store(line, tmp, r * 8)
        f.store(line, tmp, 64 + r * 8)
    return f.load(tmp, 0, V8F)


def attn(name, helper, m, s, d, heads, bias_kind) -> func.FuncOp:
    """softmax(q k^T / sqrt(hd) + bias) v per head, bias_kind as in
    ltx_kernels.attention. The scores stay in the blocks of the matrix
    engine: 8 rows are [s / 8][8 rows][8 columns] f32, which split to fp16
    are the operand of the product with v.

    The two threads of a core pair work on one head: each packs a half of k
    and v to the TCM they share, then computes a half of the rows."""
    hd, pairs = 64, THREADS // 2
    if bias_kind == "pair" and m % ROWS:
        raise ValueError(f"a bias per pair for {m} rows")
    if d != heads * hd or s % 16 or heads % pairs:
        raise ValueError(f"attention over {s}, {heads} heads of {d}")
    pack_q, pack_k = helper("pack_rows_head"), helper("pack_cols_head")
    gemm, store = helper("gemm_pair"), helper("store_tile")
    tiles, panels, ks = -(-m // ROWS), pad(s, COLS) // COLS, s // 8
    line = panels * 4 * 64  # words of the scores of 8 rows
    kw, vw = panels * 8 * 256, ks * 512  # words of the packed k and v
    pw, sw = ks * 128, 2 * line  # of a tile of rows: probabilities, scores

    def build(f, q, k, v, *rest):
        out = rest[-1]
        kb, km = f.scratch(pairs * kw)
        vb, vm = f.scratch(pairs * vw)
        ib, inv = f.scratch(pairs * (panels + 2))
        mb, bias = f.scratch(line)
        fb, bases = f.scratch(2 * THREADS)
        if bias_kind == "column":
            i, _, _ = f.loop(0, ks)
            b8 = f.load(rest[0], f.mul(i, 8), V8)
            r, _, _ = f.loop(0, 8)
            f.store(b8, bias, f.add(f.mul(i, 64), f.mul(r, 8)))
            f.end()
            f.end()
        # The TCM that every thread has now. The regions below use these
        # addresses and do not ask again: if a thread moved to another core in
        # between, they could disagree on where k and v are.
        u = f.parallel(THREADS)
        base = llvm.ptrtoint(I64, _tcm_base(f, helper, u))
        f.store(base, bases, f.mul(u, 2))
        f.end_parallel()

        def half(u, total):
            """The range of thread u in the `total` parts of its pair."""
            odd = f.bin("remui", u, 2)
            lo = f.mul(odd, (total + 1) // 2)
            hi = f.select(f.cmp("eq", odd, 0), (total + 1) // 2, total)
            return lo, hi

        def shared(u, group):
            """Head offset, near buffers and scales of the pair of u."""
            pair = f.bin("divui", u, 2)
            two = f.mul(pair, 4)
            a, b = (f.load(bases, f.add(two, 2 * j), I64) for j in (0, 1))
            # Both have the address of the TCM of the pair or null; sharing
            # needs both threads on it.
            both = arith.andi(a, b)
            base = llvm.inttoptr(PTR, both)
            near = _Near(f, base, 0, 2 * TCM_WORDS)
            kp = near.buffer(kw, f.ptr(km, f.mul(pair, kw)))
            vp = near.buffer(vw, f.ptr(vm, f.mul(pair, vw)))
            h0 = f.mul(f.add(f.mul(group, pairs), pair), hd)
            return h0, near, kp, vp, f.ptr(inv, f.mul(pair, panels + 2))

        group, _, _ = f.loop(0, heads // pairs)

        u = f.parallel(THREADS)
        h0, _, kp, vp, iv = shared(u, group)
        tb, tmp = f.scratch(128)
        lo, hi = half(u, panels)
        p, _, _ = f.loop(lo, hi)
        row = f.mul(p, COLS)
        f.call(
            pack_k,
            f.ptr(k, f.add(f.mul(row, d), h0)),
            d,
            f.sub(s, row),
            8,
            f.ptr(kp, f.mul(p, 8 * 256)),
            tmp,
            f.ptr(iv, p),
        )
        f.end()
        # v^T: per step of 8 rows of v, [hi, lo][64 columns][8]
        lo, hi = half(u, ks)
        vh = f.ptr(v, h0)
        scale, back = _block_scale(f, vh, d, s, hd, 4)
        f.store(back, f.ptr(iv, panels), f.bin("remui", u, 2))
        by = f.splat(scale, VF)
        i, _, _ = f.loop(lo, hi)
        parts = []
        for r in range(8):
            val = f.load(vh, f.mul(f.add(f.mul(i, 8), r), d), VF)
            parts.append(_split(arith.mulf(val, by), VH))
        for j in (0, 1):
            vals = [x[j] for x in parts]
            interleave = "llvm.vector.interleave8"
            t = llvm.call_intrinsic(VH8, interleave, vals, [], [])
            f.store(t, vp, f.add(f.mul(i, 512), j * 256))
        f.end()
        f.free(tb)
        f.end_parallel()

        u = f.parallel(THREADS)
        h0, near, kp, vp, iv = shared(u, group)
        qb, qp = f.scratch(8 * 128)
        sb, sc = f.scratch(sw)
        pb, pp = f.scratch(pw)
        ab, acc = f.scratch(ACC)
        tb, tmp = f.scratch(128)
        # what is left of the TCM, a half per thread
        left = (near.end - near.used) // 2
        own = _Near(
            f,
            near.base,
            f.add(f.mul(f.bin("remui", u, 2), left), near.used),
            left,
        )
        sc, pp = own.buffer(sw, sc), own.buffer(pw, pp)
        v_back = arith.mulf(f.load(iv, panels, F32), f.const(1 / P_SCALE, F32))
        lo, hi = half(u, tiles)
        t, _, _ = f.loop(lo, hi)
        row = f.mul(t, ROWS)
        f.call(
            pack_q,
            f.ptr(q, f.add(f.mul(row, d), h0)),
            d,
            f.sub(m, row),
            8,
            qp,
            tmp,
            f.ptr(tmp, 64),
        )
        q_back = arith.mulf(f.load(tmp, 64, F32), f.const(hd**-0.5, F32))
        p, _, _ = f.loop(0, panels)
        scale = arith.mulf(q_back, f.load(iv, p, F32))
        f.call(gemm, qp, f.ptr(kp, f.mul(p, 8 * 256)), 256, 128, acc, 8, scale)
        # accumulators (g, n) -> line g, block p * 4 + n
        for g in range(2):
            dst = f.ptr(sc, f.add(f.mul(p, 256), g * line))
            for n in (0, 2):
                val = f.load(acc, g * 256 + n * 64, V8F)
                f.store(val, dst, n * 64)
        f.end()
        for g in range(2):
            sg = f.ptr(sc, g * line)
            size = ks * 64
            if bias_kind == "pair":
                first = f.add(f.mul(f.bin("divui", h0, hd), m), row)
                own_bias = f.ptr(rest[0], f.mul(f.add(first, g * 8), s))
                i, _, _ = f.loop(0, ks)
                block = f.ptr(sg, f.mul(i, 64))
                for r in range(8):
                    b8 = f.load(own_bias, f.add(f.mul(i, 8), r * s), V8)
                    b8 = arith.addf(f.load(block, r * 8, V8), b8)
                    f.store(b8, block, r * 8)
                f.end()
            c, a, res = f.loop(0, size, 128, [f.const(-1e30, V8F)])
            val = f.load(sg, c, V8F)
            if bias_kind == "column":
                val = arith.addf(val, f.load(bias, c, V8F))
                f.store(val, sg, c)
            f.end([arith.maxnumf(a[0], val)])
            top = _spread_rows(f, _reduce_rows(f, res[0], tmp, "maxnumf"), tmp)
            c, a, res = f.loop(0, size, 128, [f.const(0.0, V8F)])
            e = arith.subf(f.load(sg, c, V8F), top)
            e = _exp_or_zero(f, e)
            f.store(e, sg, c)
            f.end([arith.addf(a[0], e)])
            one = f.const(P_SCALE, F32)
            sums = [
                arith.divf(one, x) for x in _reduce_rows(f, res[0], tmp, "add")
            ]
            by = _parts(_spread_rows(f, sums, tmp), 1, VF)[0]
            i, _, _ = f.loop(0, ks)
            val = arith.mulf(f.load(sg, f.mul(i, 64), VF), by)
            hi, lo = _split(val, VH)
            o = f.add(f.mul(i, 128), g * BLOCK)
            f.store(hi, pp, o)
            f.store(lo, pp, f.add(o, 2 * BLOCK))
            f.end()
        for p in range(2):
            f.call(gemm, pp, f.ptr(vp, p * 128), 512, 256, acc, ks, v_back)
            dst = f.add(f.add(f.mul(row, d), h0), p * COLS)
            f.call(store, acc, f.ptr(out, dst), d, f.sub(m, row), COLS)
        f.end()
        for buf in (qb, sb, pb, ab, tb):
            f.free(buf)
        f.end_parallel()

        f.end()
        for buf in (kb, vb, ib, mb, fb):
            f.free(buf)

    shapes = [[m, d], [s, d], [s, d]] + BIAS_SHAPES[bias_kind](heads, m, s)
    return _kernel(name, shapes, [m, d], build)

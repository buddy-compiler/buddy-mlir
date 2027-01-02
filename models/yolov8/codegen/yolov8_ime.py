# ===- yolov8_ime.py - YOLOv8 on the SpacemiT K3 matrix engine -------------===//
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
# The convolutions of YOLOv8 on the IME of the SpacemiT K3 A100 cores
# (smt.vfwmadot: 8 x 8 fp16 blocks multiplied into f32, ime.intr.vfmadot).
#
# The graph rewrite (rewrite_graph) replaces every convolution of the
# backbone, the neck and the head branches (with its SiLU, and the residual
# add of a bottleneck) by a call of a kernel generated here (gen_kernels);
# the SPPF max pools, the nearest upsamplings, the channel concatenations
# and the head decode become kernels too. Between the kernels an activation
# of C channels and H x W pixels is fp16 in a channel-blocked, zero-padded
# layout:
#
#   [ceil(C / 8)][H + 2 + slack][W + 2][8]
#
# a block of 8 channels, a halo of one zero pixel on every side (the padding
# of the 3 x 3 convolutions) and `slack` zero rows at the end, which the
# tiles of the last row may read past their row (slack_rows). 8 pixels of a
# row times the 8 channels of a block are 128 contiguous bytes, one A
# operand of smt.vfwmadot. Channel splits are views of whole blocks.
#
# The input of a stride-2 convolution is first split by column parity
# (split2_kernel: [blocks][rows][2][(W + 3) / 2][8], the even then the odd
# padded columns of each row), so that the 8 pixels of every filter tap are
# contiguous too: on the A100 an indexed or strided vector load costs 10 to
# 40 times a contiguous one. The first convolution (3 input channels)
# reads the space-to-depth of the image (s2d_kernel, 12 of 16 channels) as
# a 2 x 2 convolution of stride 1. The last convolution of each head branch computes
# transposed tiles (row = channel), so that its NCHW f32 stores write 8
# contiguous pixels per channel.
#
# A kernel tile is Mb blocks of 8 pixels of an output row times Nb blocks of
# 8 output channels (Mb * Nb <= 8, 2 * Mb * Nb accumulator registers). Per K
# step (8 input channels at one filter tap) it loads the A operands of its
# Mb pixel blocks (one load: they are contiguous) and the B operands of its
# Nb channel blocks (one load: the weights are packed in the order the tile
# reads them), and runs Mb * Nb smt.vfwmadot. The epilogue adds the bias,
# applies SiLU and the residual in f32 and stores fp16, or for the last
# convolution of a head branch f32 in the NCHW layout the decode reads.
#
# The weights are packed to fp16 here (pack_conv) and stored in the f32
# parameter pack, two fp16 per f32 element; the kernels read their bytes.
#
# The kernels are written for the A100 VLEN of 1024 (vscale 16):
# vector<[4]xf16> is one register of 64 fp16 (an 8 x 8 operand) and
# vector<[4]xf32> a register pair of 64 f32 (an 8 x 8 accumulator).
#
# ===----------------------------------------------------------------------===//

import numpy
import torch
from buddy.compiler.graph import TensorDType
from buddy.compiler.graph.operation import (
    AddOp,
    CallExternalOp,
    CatOp,
    Conv2dOp,
    GetItemOp,
    LowMemoryMaxPoolWithOffsetsOp,
    MulOp,
    OutputOp,
    PlaceholderOp,
    SigmoidOp,
    SplitOp,
    UnsafeIndexOp,
)
from buddy_mlir import ir
from buddy_mlir.dialects import (
    arith,
    func,
    ime,
    llvm,
    math,
    memref,
    scf,
    vector,
)

# Pixels a tile may read past the end of its row: up to 8 pixel blocks plus
# the filter width (stride 2: in a column-parity half of twice the row).
SLACK_PX = 2 * 8 * 4 + 2

REG_MAX = 16  # the DFL bins of a box side

# The weights of the convolutions that re-read them most (their pixel
# tiles) are copied into the TCM of every core pair of the K3 A100 cores
# (768 KiB each, runtime/spacemit/BuddySpacemitTcm.c) at the first call: a
# core loads 1 KiB from its pair's TCM in ~9 ns whatever the others do,
# from the cache in ~40 ns when 3 or 4 cores of its cluster load.
TCM_BYTES = 704 * 1024
TCM_REGIONS = 4
TCM_PAIR, TCM_HERE = "buddy_spacemit_tcm_pair", "buddy_spacemit_tcm_here"


def slack_rows(w: int) -> int:
    """Zero rows after the bottom halo of an activation of width w."""
    return -(-SLACK_PX // (w + 2))


def act_shape(c: int, h: int, w: int) -> list:
    """The blocked fp16 layout of an activation of c channels, h x w."""
    return [-(-c // 8), h + 2 + slack_rows(w), w + 2, 8]


def phase_shape(c: int, h: int, w: int) -> list:
    """act_shape with each padded row split into its even and odd columns."""
    cb, rows, _, _ = act_shape(c, h, w)
    return [cb, rows, 2, (w + 3) // 2, 8]


def _pow2_at_most(n: int) -> int:
    p = 1
    while p * 2 <= n:
        p *= 2
    return p


class Conv:
    """One convolution kernel: shapes, tile and epilogue."""

    def __init__(
        self, name, ic, oc, k, s, hin, win, silu, residual=False, nchw=False
    ):
        assert k in (1, 2, 3) and s in (1, 2) and ic % 8 == 0, (name, ic, k, s)
        assert s == 1 or k == 3, (name, k, s)
        self.name, self.ic, self.oc, self.k, self.s = name, ic, oc, k, s
        self.hin, self.win = hin, win
        # k == 2: the first convolution on the space-to-depth image, taps at
        # the padded pixels (y + ky, x + kx), i.e. input pixels y - 1 and y.
        pad = k // 2
        self.hout = (hin + 2 * pad - k) // s + 1 - (k == 2)
        self.wout = (win + 2 * pad - k) // s + 1 - (k == 2)
        self.silu, self.residual, self.nchw = silu, residual, nchw
        # Offset of the weights in the TCM (set by the rewrite), or None.
        self.tcm_off = None
        self.icb, self.ocb = ic // 8, -(-oc // 8)
        # The tile: Mb pixel blocks x Nb channel blocks, Mb * Nb = 8 where the
        # image is wide enough. Per K step it loads (Mb + Nb) * 128 bytes
        # for Mb * Nb smt.vfwmadot: 2 x 4 loads 768 bytes, 1 x 8 1152. With
        # the operands of the next K step loaded ahead (2 * (Mb + Nb)
        # registers) and 2 * Mb * Nb accumulators, 2 x 4 takes 28 of the 32
        # vector registers.
        mb_max = min(4, _pow2_at_most(-(-self.wout // 8)))
        self._tile(mb_max)
        # Flat tiles: on narrow images (10, 20 pixels: tiles of rows waste
        # 38% of their pixels), the stride-1 convolutions with blocked
        # outputs tile the padded image as one sequence of pixels across its
        # rows (the outputs on the halo columns stored as zeros). From 40
        # pixels on, the masks of the halo columns cost more than the waste
        # (measured).
        self.flat = s == 1 and not nchw and self.wout <= 20
        if self.flat:
            self._tile(4)
        # Offset of the filter window in the padded input.
        self.off = 1 - pad

    def _tile(self, mb_max):
        if self.ocb >= 4 and mb_max >= 2:
            self.nb, self.mb = 4, 2
        elif self.ocb >= 8:
            self.nb, self.mb = 8, 1
        else:
            self.nb = _pow2_at_most(self.ocb)
            self.mb = min(mb_max, 8 // self.nb)
        self.nbl = self.nb
        # The last tile may be partial (51 channels: 7 blocks): its weights
        # and bias are zero past ocb, its stores of those blocks skipped.
        self.nt = -(-self.ocb // self.nb)
        self.xt = -(-self.wout // (8 * self.mb))
        # Flat tiles over the h x (w + 2) output positions.
        self.qt = -(-self.hout * (self.wout + 2) // (8 * self.mb))

    @property
    def in_shape(self):
        if self.s == 2:
            return phase_shape(self.ic, self.hin, self.win)
        return act_shape(self.ic, self.hin, self.win)

    @property
    def out_shape(self):
        if self.nchw:
            return [1, self.oc, self.hout, self.wout]
        return act_shape(self.oc, self.hout, self.wout)

    @property
    def ksteps(self):
        return self.icb * self.k * self.k

    def w_elems(self):
        """f32 elements of the packed weights (two fp16 each)."""
        return self.nt * self.ksteps * self.nbl * 64 // 2

    def b_elems(self):
        return self.nt * self.nb * 64


def pack_conv(conv: Conv, w: numpy.ndarray, b: numpy.ndarray):
    """The packed fp16 weights (as f32 elements) and the expanded f32 bias.

    Weights: [nt][cb][ky][kx][nbl][c][k] for output channel
    (nt * Nb + nb) * 8 + c and input channel cb * 8 + k (the blocks past Nb
    zero): the B operands of one K step of a tile are contiguous, and a tile
    streams its K steps. Bias: [output block][r][c] = b[block * 8 + c], the
    layout of an accumulator (row r = pixel, column c = channel); for the
    NCHW outputs, whose tiles are transposed, b[block * 8 + r]."""
    oc, ic, kh, kw = w.shape
    assert kh == kw == conv.k and oc == conv.oc and ic <= conv.ic, w.shape
    wp = numpy.zeros((conv.nt, conv.nbl * 8, conv.ic, kh, kw), numpy.float32)
    wf = numpy.zeros((conv.nt * conv.nb * 8, conv.ic, kh, kw), numpy.float32)
    wf[:oc, :ic] = w
    wp[:, : conv.nb * 8] = wf.reshape(conv.nt, conv.nb * 8, conv.ic, kh, kw)
    # [nt, nbl, c, cb, k, ky, kx] -> [nt, cb, ky, kx, nbl, c, k]
    wp = wp.reshape(conv.nt, conv.nbl, 8, conv.icb, 8, kh, kw)
    wp = wp.transpose(0, 3, 5, 6, 1, 2, 4)
    packed = numpy.ascontiguousarray(wp).astype(numpy.float16)
    assert packed.size == 2 * conv.w_elems()
    nblk = conv.nt * conv.nb
    bp = numpy.zeros((nblk * 8,), numpy.float32)
    bp[:oc] = b
    bp = bp.reshape(nblk, 1, 8)
    if conv.nchw:
        bp = bp.transpose(0, 2, 1)  # transposed tiles: row r = channel
    bp = numpy.broadcast_to(bp, (nblk, 8, 8)).reshape(-1)
    return packed.view(numpy.float32).copy(), numpy.ascontiguousarray(bp)


# ---------------------------------------------------------------------------
# MLIR of the kernels
# ---------------------------------------------------------------------------

# The types are built once, in the context of all the kernels.
LOC = ir.Location.unknown(ir.Context())
with LOC:
    PTR, INDEX = llvm.PointerType.get(), ir.IndexType.get()
    I1, I32, I64 = (ir.IntegerType.get_signless(n) for n in (1, 32, 64))
    F16, F32 = ir.F16Type.get(), ir.F32Type.get()


def _vec(n, elt, scalable=True):
    """vector<[n] x elt>, or vector<n x elt>"""
    return ir.VectorType.get([n], elt, scalable=[scalable], loc=LOC)


VH = _vec(4, F16)  # one register: an 8 x 8 fp16 operand
VF = _vec(4, F32)  # a register pair: an 8 x 8 f32 accumulator
VN = _vec(4, I32)  # the integers of a VF
VI = _vec(4, I64)  # 64 byte offsets
VM = _vec(4, I1)
VH8, VM8 = _vec(32, F16), _vec(32, I1)  # 8 registers: 512 fp16
PIXEL = _vec(8, F16, scalable=False)  # the 8 channels of a block


def _memref(shape, elt, dynamic_layout=True):
    if not dynamic_layout:
        return ir.MemRefType.get(shape, elt)
    dynamic = ir.ShapedType.get_dynamic_stride_or_offset()
    layout = ir.StridedLayoutAttr.get(dynamic, [dynamic] * len(shape))
    return ir.MemRefType.get(shape, elt, layout)


def _attr(value, ty):
    if isinstance(ty, (ir.F16Type, ir.F32Type)):
        return ir.FloatAttr.get(ty, float(value))
    return ir.IntegerAttr.get(ty, int(value))


class _Body:
    """Builds one function of `module` with the MLIR Python bindings. Ops go
    to the innermost open region, constants to the entry of the function. A
    context manager: it closes the regions that are open at its end."""

    def __init__(self, module):
        self.module = module
        self.open = []  # the insertion point of each open region
        self.entry, self.consts, self.last_const = None, {}, None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        while self.open:
            self._leave()

    def _enter(self, block):
        self.open.append(ir.InsertionPoint(block))
        self.open[-1].__enter__()

    def _leave(self):
        self.open.pop().__exit__(None, None, None)

    def func(self, name, inputs, result):
        """Starts the function; returns its arguments."""
        ty = ir.FunctionType.get(inputs, [result])
        ip = ir.InsertionPoint(self.module.body)
        fn = func.FuncOp(name, ty, ip=ip)
        fn.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
        self.entry = fn.add_entry_block()
        self._enter(self.entry)
        return list(self.entry.arguments)

    def ret(self, value):
        func.ReturnOp([value])
        self._leave()

    def _at_entry(self, key, make):
        """The op make(ip) at the entry, once per key."""
        if key not in self.consts:
            if self.last_const is None:
                ip = ir.InsertionPoint.at_block_begin(self.entry)
            else:
                ip = ir.InsertionPoint.after(self.last_const)
            self.last_const = make(ip)
            self.consts[key] = self.last_const.result
        return self.consts[key]

    def const(self, value, ty):
        """A constant: a scalar, a splat vector, or (a list) a dense one."""
        if not isinstance(ty, ir.VectorType):
            attr = _attr(value, ty)
        elif isinstance(value, list):
            values = [_attr(v, ty.element_type) for v in value]
            attr = ir.DenseElementsAttr.get(values, ty)
        else:
            splat = _attr(value, ty.element_type)
            attr = ir.DenseElementsAttr.get_splat(ty, splat)
        return self._at_entry(
            (repr(value), ty), lambda ip: arith.ConstantOp(ty, attr, ip=ip)
        )

    def const_poison(self, ty):
        return self._at_entry(
            ("poison", ty), lambda ip: llvm.PoisonOp(ty, ip=ip)
        )

    # i64 / index arithmetic -------------------------------------------------
    def i(self, v):
        return self.const(v, I64) if isinstance(v, int) else v

    def x(self, v):
        return self.const(v, INDEX) if isinstance(v, int) else v

    def add(self, a, b):
        if isinstance(b, int) and b == 0:
            return self.i(a)
        return arith.addi(self.i(a), self.i(b))

    def sub(self, a, b):
        return arith.subi(self.i(a), self.i(b))

    def mul(self, a, b):
        if isinstance(b, int) and b == 1:
            return self.i(a)
        return arith.muli(self.i(a), self.i(b))

    def cmp(self, pred, a, b):
        pred = getattr(arith.CmpIPredicate, pred)
        return arith.cmpi(pred, self.i(a), self.i(b))

    def to_i64(self, v):
        return arith.index_cast(I64, v)

    def to_index(self, v):
        return arith.index_cast(INDEX, v)

    def gep(self, p, off):
        if isinstance(off, int) and off == 0:
            return p
        dynamic = [-(2**31)]  # one index, a value
        i8 = ir.IntegerType.get_signless(8)
        return llvm.getelementptr(PTR, p, [self.i(off)], dynamic, i8, 0)

    def load(self, p, ty, align=2):
        return llvm.load(ty, p, alignment=align)

    def store(self, v, p, align=2):
        llvm.store(v, p, alignment=align)

    def masked_load(self, p, mask, ty, align=2):
        return llvm.intr_masked_load(ty, p, mask, alignment=align)

    def masked_store(self, v, p, mask, align=2):
        llvm.intr_masked_store(v, p, mask, alignment=align)

    def intrinsic(self, name, args, result=None):
        return llvm.call_intrinsic(result, name, args, [], [])

    def scatter(self, v, p, offs, mask):
        """Unordered indexed store (vsuxei) of the lanes of v at p + offs[i]
        (bytes) where mask; llvm.masked.scatter would be ordered (vsoxei),
        several times slower on the A100."""
        args = [v, p, offs, mask, self.i(-1)]
        self.intrinsic("llvm.riscv.vsuxei.mask", args)

    def call(self, name, *args):
        """Calls an i64 function of i64 arguments."""
        return func.CallOp([I64], name, [self.i(a) for a in args]).result

    def prefix_mask(self, n):
        """The mask of the first n (i64) lanes."""
        return vector.create_mask(VM, [self.to_index(n)])

    def alloc(self, ty):
        return memref.alloc(ty, [], [], alignment=128)

    def ptr_of(self, mem, elt_bytes):
        """The address of element 0 of a memref (aligned pointer + offset)."""
        base = memref.extract_aligned_pointer_as_index(mem)
        offset = memref.ExtractStridedMetadataOp(mem).offset
        off = arith.muli(offset, self.x(elt_bytes))
        return llvm.inttoptr(PTR, self.to_i64(arith.addi(base, off)))

    # structure ------------------------------------------------------------
    def open_if(self, cond):
        self._enter(scf.IfOp(cond).then_block)

    def open_loop(self, n, inits=()):
        """An scf.for over [0, n) with iteration arguments, which
        close(values) yields; returns (i64 iv, arguments, results)."""
        op = scf.ForOp(self.x(0), self.x(n), self.x(1), list(inits))
        self._enter(op.body)
        iv = self.to_i64(op.induction_variable)
        return iv, list(op.inner_iter_args), list(op.results)

    def open_for(self, n):
        """An scf.for over [0, n); returns the i64 induction variable."""
        return self.open_loop(n)[0]

    def open_parallel(self, n):
        """An scf.parallel over [0, n) (the threads); returns the i64 iv."""
        lo, hi, step = self.x(0), self.x(n), self.x(1)
        op = scf.ParallelOp([], [lo], [hi], [step], [])
        block = op.regions[0].blocks.append(INDEX, arg_locs=[LOC])
        self._enter(block)
        return self.to_i64(block.arguments[0])

    def close(self, values=(), parallel=False):
        if parallel:
            scf.ReduceOp([], 0)
        else:
            scf.YieldOp(list(values))
        self._leave()

    def divmod(self, v, d):
        return arith.divui(v, self.i(d)), arith.remui(v, self.i(d))


def _exp(f: _Body, z):
    """exp(z) on f32 vectors (z clamped to [-87, 87]): 2^n * p(r), p a
    degree 5 Taylor polynomial on |r| <= ln(2) / 2 (relative error 3e-6,
    the results go to fp16 or into normalized sums)."""
    z = arith.maxnumf(z, f.const(-87.0, VF))
    z = arith.minnumf(z, f.const(87.0, VF))
    t = arith.mulf(z, f.const(1.4426950408889634, VF))
    # Round to nearest even through the f32 mantissa (|t| < 2^22).
    magic = f.const(12582912.0, VF)
    nf = arith.addf(t, magic)
    nf = arith.subf(nf, magic)
    r = math.fma(nf, f.const(-0.6931471805599453, VF), z)
    coeffs = [1.0 / 120, 1.0 / 24, 1.0 / 6, 0.5, 1.0, 1.0]
    p = f.const(coeffs[0], VF)
    for c in coeffs[1:]:
        p = math.fma(p, r, f.const(c, VF))
    n = arith.fptosi(VN, nf)
    n = arith.addi(n, f.const(127, VN))
    n = arith.shli(n, f.const(23, VN))
    sc = arith.bitcast(VF, n)
    return arith.mulf(p, sc)


def _recip(f: _Body, d):
    """1 / d (d >= 1 here): vfrec7 (7 bits) and two Newton steps (vfdiv
    costs 27 ns at LMUL 2 on the A100, 10 multiplies)."""
    args = [f.const_poison(VF), d, f.i(7), f.i(-1)]
    r = f.intrinsic("llvm.riscv.vfrec7", args, VF)
    two = f.const(2.0, VF)
    for _ in range(2):
        e = math.fma(d, arith.negf(r), two)
        r = arith.mulf(r, e)
    return r


def _sigmoid(f: _Body, v):
    e = _exp(f, arith.negf(v))
    return _recip(f, arith.addf(e, f.const(1.0, VF)))


def _silu(f: _Body, v):
    """v * sigmoid(v)."""
    return arith.mulf(v, _sigmoid(f, v))


def _interleaved(gens):
    """Emit the independent instruction sequences of the callables gens one
    instruction of each in turn; returns their results."""
    block = ir.InsertionPoint.current.block
    start = len(list(block.operations))
    parts, results = [], []
    for gen in gens:
        results.append(gen())
        ops = list(block.operations)[start:]
        parts.append(ops)
        start += len(ops)
    for i in range(max(len(p) for p in parts)):
        for p in parts:
            if i < len(p):
                block.append(p[i])  # moves it to the end
    return results


def _zero_rows(f: _Body, p, first_px, last_px):
    """Zero the pixels [first_px, last_px) at p (16 bytes each), 64 at a
    time."""
    zero = f.const(0.0, VH8)
    n = last_px - first_px
    for off in range(0, n * 16, 1024):
        q = f.gep(p, first_px * 16 + off)
        if n * 16 - off >= 1024:
            f.store(zero, q)
        else:
            mask = vector.create_mask(VM8, [f.x((n * 16 - off) // 2)])
            f.masked_store(zero, q, mask)


def _border(f: _Body, out_p, blk, y, h, w, rows):
    """Zero the halo of output row y of block blk (blocked layout): its two
    halo pixels; with row 0 the top halo row, with row h - 1 the bottom halo
    and slack rows."""
    wp = w + 2
    bp = f.gep(out_p, f.mul(blk, rows * wp * 16))
    rowp = f.gep(bp, f.mul(f.add(y, 1), wp * 16))
    z8 = f.const(0.0, PIXEL)
    f.store(z8, rowp)
    f.store(z8, f.gep(rowp, (w + 1) * 16))
    f.open_if(f.cmp("eq", y, 0))
    _zero_rows(f, bp, 0, wp)
    f.close()
    f.open_if(f.cmp("eq", y, h - 1))
    _zero_rows(f, bp, (h + 1) * wp, rows * wp)
    f.close()


def _flat_epilogue(f: _Body, c: Conv, loop_res, nt, qt, q0, op, rp):
    """The epilogue of a flat tile (Conv.flat): the activation chains of two
    accumulators interleaved; the lanes of the pixels on the halo columns or
    past the last row stored as zeros (the halos of the layout); the first
    and the last tile zero the rest of the border."""
    mb, nb = c.mb, c.nb
    rows, wp = c.out_shape[1], c.out_shape[2]
    w, h = c.wout, c.hout
    zero = f.const(0.0, VF)
    jv = llvm.intr_stepvector(VN)
    jv = arith.shrui(jv, f.const(3, VN))
    valid = []
    for m in range(mb):
        # Pixels q .. q + 7 of the tile: row y0 from column x0, at most one
        # row boundary (w + 2 > 8).
        q = f.add(q0, 8 * m)
        y0, x0 = f.divmod(q, wp)
        x0v = vector.broadcast(VN, arith.trunci(I32, x0))
        xv = arith.addi(jv, x0v)
        in1 = arith.cmpi(arith.CmpIPredicate.ult, xv, f.const(w, VN))
        wr1 = arith.cmpi(arith.CmpIPredicate.uge, xv, f.const(wp, VN))
        wr2 = arith.cmpi(arith.CmpIPredicate.ult, xv, f.const(wp + w, VN))
        in2 = arith.andi(wr1, wr2)
        row1 = vector.broadcast(VM, f.cmp("ult", y0, h))
        row2 = vector.broadcast(VM, f.cmp("ult", y0, h - 1))
        in1 = arith.andi(in1, row1)
        in2 = arith.andi(in2, row2)
        valid.append(arith.ori(in1, in2))
    flat = [(m, n) for m in range(mb) for n in range(nb)]
    for i in range(0, len(flat), 2):
        dsts = []
        for m, n in flat[i : i + 2]:
            blk = f.add(f.mul(nt, nb), n)
            pos = f.add(f.mul(blk, rows * wp), f.add(q0, 8 * m + wp + 1))
            dsts.append((m, n, blk, f.mul(pos, 16)))

        def chain(m, n, off):
            v = loop_res[m * nb + n]
            if c.silu:
                v = _silu(f, v)
            if c.residual:
                rv = f.load(f.gep(rp, off), VH)
                rv = arith.extf(VF, rv)
                v = arith.addf(v, rv)
            v = arith.select(valid[m], v, zero)
            return arith.truncf(VH, v)

        hs = _interleaved([lambda d=d: chain(d[0], d[1], d[3]) for d in dsts])
        for hv, (m, n, blk, off) in zip(hs, dsts):
            partial = c.ocb % nb and n >= c.ocb % nb
            if partial:
                # A block past ocb of the last tile: no output block.
                f.open_if(f.cmp("ult", blk, c.ocb))
            f.store(hv, f.gep(op, off))
            if partial:
                f.close()
    # The top halo row and the first left halo; after the last tile, the
    # rest of the bottom halo and slack rows.
    end = c.qt * 8 * mb + wp + 1
    for first, lo, hi in ((True, 0, wp + 1), (False, end, rows * wp)):
        f.open_if(f.cmp("eq", qt, 0 if first else c.qt - 1))
        for n in range(nb):
            blk = f.add(f.mul(nt, nb), n)
            partial = c.ocb % nb and n >= c.ocb % nb
            if partial:
                f.open_if(f.cmp("ult", blk, c.ocb))
            _zero_rows(f, f.gep(op, f.mul(blk, rows * wp * 16)), lo, hi)
            if partial:
                f.close()
        f.close()


def _tcm_copy(f: _Body, c: Conv, wp):
    """Copy the weights of c into the TCM of every core pair, once per
    weight address (the global of the kernel keeps the last one, and
    buddy_yolov8_tcm_invalidate clears it when weights are loaded)."""
    g = llvm.mlir_addressof(PTR, f"{c.name}_tcm")
    prev = f.load(g, I64, 8)
    src = llvm.ptrtoint(I64, wp)
    f.open_if(f.cmp("ne", prev, src))
    for r in range(TCM_REGIONS):
        d = f.call(TCM_PAIR, r, TCM_REGIONS, TCM_BYTES)
        f.open_if(f.cmp("ne", d, 0))
        dst = llvm.inttoptr(PTR, f.add(d, c.tcm_off))
        llvm.intr_memcpy(dst, wp, f.i(c.w_elems() * 4), False)
        f.close()
    f.store(src, g, 8)
    f.close()


def conv_kernel(f: _Body, c: Conv) -> None:
    xt_in = _memref(c.in_shape, F16)
    wt = _memref([c.w_elems()], F32)
    bt = _memref([c.b_elems()], F32)
    ot = _memref(c.out_shape, F32 if c.nchw else F16, dynamic_layout=False)
    args = [xt_in, wt, bt]
    if c.residual:
        args.append(_memref(c.out_shape, F16))
    mems = f.func(c.name, args, ot)
    out = f.alloc(ot)
    xp = f.ptr_of(mems[0], 2)
    wp = f.ptr_of(mems[1], 4)
    bp = f.ptr_of(mems[2], 4)
    op = f.ptr_of(out, 4 if c.nchw else 2)
    rp = f.ptr_of(mems[3], 2) if c.residual else None

    mb, nb, nbl, kk = c.mb, c.nb, c.nbl, c.k * c.k
    va = _vec(4 * mb, F16)
    vb = _vec(4 * nbl, F16)
    if c.s == 1:
        rows_in, row_bytes = c.in_shape[1], c.in_shape[2] * 16
    else:
        rows_in, row_bytes = c.in_shape[1], 2 * c.in_shape[3] * 16
    blk_in = rows_in * row_bytes  # bytes per input channel block

    if c.nchw:
        # The tiles of the NCHW outputs are transposed (the weights as A,
        # the pixels as B): row r of an accumulator is a channel, its 8
        # pixels contiguous in the output. Byte offsets of the 64 lanes,
        # and their r and c. (Scattering the lanes of an untransposed tile,
        # every one into another channel plane, took 7.5 times as long.)
        step = llvm.intr_stepvector(VI)
        rr = arith.shrui(step, f.const(3, VI))
        cc = arith.andi(step, f.const(7, VI))
        hw = c.hout * c.wout
        so = arith.muli(rr, f.const(hw, VI))
        so = arith.addi(so, cc)
        soff = arith.muli(so, f.const(4, VI))

    if c.tcm_off is not None:
        _tcm_copy(f, c, wp)
    if c.flat:
        # Output position q = y * (w + 2) + x (x past w: the halo columns)
        # reads the padded input at q + (ky + off) * (w + 2) + kx + off.
        it = f.open_parallel(c.nt * c.qt)
        nt, qt = f.divmod(it, c.qt)
        q0 = f.mul(qt, 8 * mb)
        abase = f.gep(xp, f.mul(f.add(q0, c.off * (c.win + 3)), 16))
    else:
        it = f.open_parallel(c.nt * c.hout * c.xt)
        t, xt = f.divmod(it, c.xt)
        nt, y = f.divmod(t, c.hout)
        x0 = f.mul(xt, 8 * mb)
        # Input row and column of the tile's first output pixel at tap
        # (0, 0).
        arow = f.add(f.mul(y, c.s), c.off)
        if c.s == 1:
            abase = f.gep(
                xp,
                f.add(f.mul(arow, row_bytes), f.mul(f.add(x0, c.off), 16)),
            )
        else:
            abase = f.gep(xp, f.add(f.mul(arow, row_bytes), f.mul(x0, 16)))
    wstep = nbl * 128  # bytes of the B operands of one K step
    wsrc = wp
    if c.tcm_off is not None:
        # The copy of the weights in the TCM of this core's pair, if any.
        t = f.call(TCM_HERE, TCM_REGIONS, TCM_BYTES)
        use = f.cmp("ne", t, 0)
        wpi = llvm.ptrtoint(I64, wp)
        wt_ = arith.select(use, f.add(t, c.tcm_off), wpi)
        wsrc = llvm.inttoptr(PTR, wt_)
    bbase = f.gep(wsrc, f.mul(nt, c.icb * kk * wstep))

    def tap_off(kp):
        ky, kx = divmod(kp, c.k)
        if c.s == 1:
            return ky * row_bytes + kx * 16
        # Tap kx of output x is padded column 2x + kx: parity kx & 1, entry
        # x + kx // 2 of that half of the row.
        return ky * row_bytes + (kx & 1) * (row_bytes // 2) + (kx >> 1) * 16

    def load_step(cbi, kp):
        """The A and B operands of K step (cbi, kp)."""
        ab = f.gep(abase, f.add(f.mul(cbi, blk_in), tap_off(kp)))
        bb = f.gep(bbase, f.add(f.mul(cbi, kk * wstep), kp * wstep))
        return f.load(ab, va), f.load(bb, vb)

    # Software pipelined: the operands of the next K step are loaded before
    # the smt.vfwmadot of the current one (the in-order A100 would wait for
    # each load), carried across iterations; the last step loads a valid
    # but unused one.
    # The accumulators start from the bias (the loads of the epilogue would
    # stall the in-order core).
    biases = [
        f.load(f.gep(bp, f.mul(f.add(f.mul(nt, nb), n), 256)), VF, 4)
        for n in range(nb)
    ]
    a0, b0 = load_step(f.i(0), 0)
    inits = [biases[n] for m in range(mb) for n in range(nb)] + [a0, b0]
    cbi, cur, loop_res = f.open_loop(c.icb, inits)
    bv, av = cur.pop(), cur.pop()
    for kp in range(kk):
        if kp + 1 < kk:
            nxt = load_step(cbi, kp + 1)
        else:
            cbn = arith.addi(cbi, f.i(1))
            cbn = arith.minui(cbn, f.i(c.icb - 1))
            nxt = load_step(cbn, 0)
        a_ops = [
            av if mb == 1 else vector.scalable_extract(VH, av, 4 * m)
            for m in range(mb)
        ]
        b_ops = [
            bv if nbl == 1 else vector.scalable_extract(VH, bv, 4 * n)
            for n in range(nb)
        ]
        # The operands of a transposed tile are swapped.
        cur = [
            ime.intr_vfmadot(
                VF,
                vd=cur[m * nb + n],
                vs1=b_ops[n] if c.nchw else a_ops[m],
                vs2=a_ops[m] if c.nchw else b_ops[n],
            )
            for m in range(mb)
            for n in range(nb)
        ]
        av, bv = nxt
    f.close(cur + [av, bv])

    if c.flat:
        _flat_epilogue(f, c, loop_res, nt, qt, q0, op, rp)
        f.close(parallel=True)
        f.ret(out)
        return
    full = c.wout % (8 * mb) == 0
    lefts = []
    for m in range(mb):
        px0 = f.add(x0, 8 * m)
        left = None
        if not full or c.nchw:
            left = arith.subi(f.i(c.wout), px0)
            left = arith.maxsi(left, f.i(0))
            left = arith.minsi(left, f.i(8))
        lefts.append((px0, left))
    if c.nchw:
        # No activation: scatter each accumulator.
        for m in range(mb):
            px0, left = lefts[m]
            for n in range(nb):
                blk = f.add(f.mul(nt, nb), n)
                ocl = arith.subi(f.i(c.oc), f.mul(blk, 8))
                lv = vector.broadcast(VI, left)
                ov = vector.broadcast(VI, ocl)
                m1 = arith.cmpi(arith.CmpIPredicate.slt, cc, lv)
                m2 = arith.cmpi(arith.CmpIPredicate.slt, rr, ov)
                mask = arith.andi(m1, m2)
                base = f.add(f.mul(blk, 8 * hw), f.add(f.mul(y, c.wout), px0))
                f.scatter(
                    loop_res[m * nb + n], f.gep(op, f.mul(base, 4)), soff, mask
                )
    else:
        rout, wpout = c.out_shape[1], c.out_shape[2]
        # The activation chains of two accumulators interleaved, one
        # instruction of each in turn: the in-order core issues one while the
        # other waits for a result (at LMUL 4 as one chain, the pairs spilled
        # the other accumulators).
        flat = [(m, n) for m in range(mb) for n in range(nb)]
        for i in range(0, len(flat), 2):
            grp = flat[i : i + 2]
            dsts = []
            for m, n in grp:
                blk = f.add(f.mul(nt, nb), n)
                pix = f.add(
                    f.mul(f.add(f.mul(blk, rout), f.add(y, 1)), wpout),
                    f.add(lefts[m][0], 1),
                )
                dsts.append((m, n, blk, f.mul(pix, 16)))

            def chain(m, n, off):
                v = loop_res[m * nb + n]
                if c.silu:
                    v = _silu(f, v)
                if c.residual:
                    rv = f.load(f.gep(rp, off), VH)
                    rv = arith.extf(VF, rv)
                    v = arith.addf(v, rv)
                return arith.truncf(VH, v)

            hs = _interleaved(
                [lambda d=d: chain(d[0], d[1], d[3]) for d in dsts]
            )
            for h, (m, n, blk, off) in zip(hs, dsts):
                partial = c.ocb % nb and n >= c.ocb % nb
                if partial:
                    # A block past ocb of the last tile: no output block.
                    f.open_if(f.cmp("ult", blk, c.ocb))
                dst = f.gep(op, off)
                if full:
                    f.store(h, dst)
                else:
                    mask = f.prefix_mask(f.mul(lefts[m][1], 8))
                    f.masked_store(h, dst, mask)
                if partial:
                    f.close()
    if not c.nchw:
        rout = c.out_shape[1]
        f.open_if(f.cmp("eq", xt, 0))
        for n in range(nb):
            blk = f.add(f.mul(nt, nb), n)
            partial = c.ocb % nb and n >= c.ocb % nb
            if partial:
                f.open_if(f.cmp("ult", blk, c.ocb))
            _border(f, op, blk, y, c.hout, c.wout, rout)
            if partial:
                f.close()
        f.close()
    f.close(parallel=True)
    f.ret(out)


def s2d_kernel(f: _Body, name, c, h, w) -> None:
    """The f32 NCHW image [1, c, h, w] to its space-to-depth by 2 in the
    blocked layout: pixel (y, x) of h / 2 x w / 2, channel ch * 4 + dy * 2 +
    dx = image[ch][2y + dy][2x + dx]. Per row, channel and image row of 64
    floats: one load, its even and odd lanes (dx); per block of 8 channels
    one segment store (vsseg8e16) interleaves them into the layout."""
    assert 4 * c <= 16 and h % 2 == 0 and w % 64 == 0, (c, h, w)
    oh, ow = h // 2, w // 2
    it_t = _memref([1, c, h, w], F32)
    shape = act_shape(4 * c, oh, ow)
    ot = _memref(shape, F16, dynamic_layout=False)
    nblk, rows, wp = shape[0], shape[1], shape[2]
    (mem,) = f.func(name, [it_t], ot)
    out = f.alloc(ot)
    ip = f.ptr_of(mem, 4)
    op = f.ptr_of(out, 2)
    v32h, v32i, v32f, i64v = (_vec(2, t) for t in (F16, I32, F32, I64))
    zero32 = f.const(0.0, v32h)
    y = f.open_parallel(oh)
    for b in range(nblk):
        _border(f, op, f.i(b), y, oh, ow, rows)
    for x0 in range(0, ow, 32):
        chans = {}
        for ch in range(c):
            for dy in range(2):
                src = f.gep(
                    ip,
                    f.mul(
                        f.add(
                            f.mul(f.add(f.mul(y, 2), dy), w),
                            ch * h * w + 2 * x0,
                        ),
                        4,
                    ),
                )
                pairs = f.load(src, i64v, 4)
                for dx in range(2):
                    q = pairs
                    if dx:
                        q = arith.shrui(q, f.const(32, i64v))
                    q = arith.trunci(v32i, q)
                    q = arith.bitcast(v32f, q)
                    chans[ch * 4 + dy * 2 + dx] = arith.truncf(v32h, q)
        for b in range(nblk):
            fields = [chans.get(8 * b + k, zero32) for k in range(8)]
            v = f.intrinsic("llvm.vector.interleave8", fields, _vec(16, F16))
            dst = f.gep(
                op,
                f.add(f.mul(f.add(y, b * rows + 1), wp * 16), (x0 + 1) * 16),
            )
            f.store(v, dst)
    f.close(parallel=True)
    f.ret(out)


def split2_kernel(f: _Body, name, c, h, w) -> None:
    """The blocked layout to its column-parity split (phase_shape), the
    input of a stride-2 convolution; 16-byte pixels moved as two i64 (a
    vector load costs ~10 ns on the A100, a gather ~10 ns per element)."""
    assert w % 2 == 0, w  # (w + 2) / 2 entries in each half of a row
    si, so = act_shape(c, h, w), phase_shape(c, h, w)
    it_t = _memref(si, F16)
    ot = _memref(so, F16, dynamic_layout=False)
    wp, half = si[2], so[3]
    (mem,) = f.func(name, [it_t], ot)
    out = f.alloc(ot)
    ip = f.ptr_of(mem, 2)
    op = f.ptr_of(out, 2)
    row = f.open_parallel(si[0] * si[1])
    src = f.gep(ip, f.mul(row, wp * 16))
    dst = f.gep(op, f.mul(row, 2 * half * 16))
    j = f.open_for(half)
    for parity in (0, 1):
        s_ = f.gep(src, f.mul(f.add(f.mul(j, 2), parity), 16))
        d_ = f.gep(dst, f.mul(f.add(j, parity * half), 16))
        for word in (0, 8):
            v = f.load(f.gep(s_, word), I64, 8)
            f.store(v, f.gep(d_, word), 8)
    f.close()
    f.close(parallel=True)
    f.ret(out)


def upsample_kernel(f: _Body, name, c, h, w) -> None:
    """Nearest-neighbour upsampling by 2, blocked layout in and out."""
    si, so = act_shape(c, h, w), act_shape(c, 2 * h, 2 * w)
    it_t = _memref(si, F16)
    ot = _memref(so, F16, dynamic_layout=False)
    (mem,) = f.func(name, [it_t], ot)
    out = f.alloc(ot)
    ip = f.ptr_of(mem, 2)
    op = f.ptr_of(out, 2)
    it = f.open_parallel(so[0] * 2 * h)
    blk, y = f.divmod(it, 2 * h)
    iy = arith.shrui(y, f.i(1))
    x = f.open_for(2 * w)
    ix = arith.shrui(x, f.i(1))
    src = f.add(
        f.mul(f.add(f.mul(blk, si[1]), f.add(iy, 1)), si[2]), f.add(ix, 1)
    )
    v = f.load(f.gep(ip, f.mul(src, 16)), PIXEL)
    dst = f.add(
        f.mul(f.add(f.mul(blk, so[1]), f.add(y, 1)), so[2]), f.add(x, 1)
    )
    f.store(v, f.gep(op, f.mul(dst, 16)))
    f.close()
    _border(f, op, blk, y, 2 * h, 2 * w, so[1])
    f.close(parallel=True)
    f.ret(out)


def cat_kernel(f: _Body, name, cs, h, w) -> None:
    """Concatenation along channels (whole blocks) in the blocked layout:
    in parallel over the padded rows of the output blocks."""
    shapes = [act_shape(c, h, w) for c in cs]
    in_ts = [_memref(sh, F16) for sh in shapes]
    nblk = sum(sh[0] for sh in shapes)
    rows, wp = shapes[0][1], shapes[0][2]
    ot = _memref([nblk, rows, wp, 8], F16, dynamic_layout=False)
    mems = f.func(name, in_ts, ot)
    out = f.alloc(ot)
    ips = [f.ptr_of(m, 2) for m in mems]
    op = f.ptr_of(out, 2)
    row = wp * 16  # bytes of a padded row
    it = f.open_parallel(nblk * rows)
    blk, r = f.divmod(it, rows)
    dst = f.gep(op, f.mul(it, row))
    first = 0
    for i, sh in enumerate(shapes):
        lo, hi = f.cmp("uge", blk, first), f.cmp("ult", blk, first + sh[0])
        f.open_if(arith.andi(lo, hi))
        src_row = f.add(f.mul(f.sub(blk, first), rows), r)
        src = f.gep(ips[i], f.mul(src_row, row))
        for off in range(0, row, 1024):
            n = min(1024, row - off) // 2
            if n == 512:
                f.store(f.load(f.gep(src, off), VH8), f.gep(dst, off))
            else:
                mask = vector.create_mask(VM8, [f.x(n)])
                v = f.masked_load(f.gep(src, off), mask, VH8)
                f.masked_store(v, f.gep(dst, off), mask)
        f.close()
        first += sh[0]
    f.close(parallel=True)
    f.ret(out)


def sppf_kernel(f: _Body, name, c, h, w) -> None:
    """The SPPF block of YOLOv8 without its convolutions: [x, p(x), p(p(x)),
    p(p(p(x)))] concatenated, p the 5 x 5 max pool of stride 1 and padding
    2 (-inf), i.e. the max over the windows of 5, 9 and 13 pixels clipped to
    the image. A padded row is one vector; its windows are maxima of shifted
    copies (whole pixels), then of rows."""
    si, so = act_shape(c, h, w), act_shape(4 * c, h, w)
    cb, rows, wp = si[0], si[1], si[2]
    it_t = _memref(si, F16)
    ot = _memref(so, F16, dynamic_layout=False)
    n = wp * 8
    vr, mr = (_vec(n, t, scalable=False) for t in (F16, I1))
    (mem,) = f.func(name, [it_t], ot)
    out = f.alloc(ot)
    ip = f.ptr_of(mem, 2)
    op = f.ptr_of(out, 2)
    halo = [i < 8 or i >= 8 * (w + 1) for i in range(n)]
    hmask = f.const(halo, mr)
    ninf = f.const(float("-inf"), vr)
    zero = f.const(0.0, vr)

    def shifted(v, d):
        """v shifted by d pixels (lane i gets lane i + 8d), -inf past it."""
        idx = [i + 8 * d if 0 <= i + 8 * d < n else n for i in range(n)]
        return vector.shuffle(v, ninf, idx)

    def hmax(v, r, step):
        out = v
        for d in range(step, r + 1, step):
            for s in (d, -d):
                out = arith.maxnumf(out, shifted(v, s))
        return out

    it = f.open_parallel(cb * h)
    blk, y = f.divmod(it, h)
    pools = [None, None, None]
    for d in range(-6, 7):
        yy = f.add(y, d)
        ok = arith.andi(f.cmp("sge", yy, 0), f.cmp("slt", yy, h))
        yc = arith.select(ok, yy, y)
        row = f.load(
            f.gep(ip, f.mul(f.add(f.mul(blk, rows), f.add(yc, 1)), wp * 16)),
            vr,
        )
        if d == 0:
            x_row = row
        row = arith.select(hmask, ninf, row)
        h2 = hmax(row, 2, 1)
        h4 = hmax(h2, 2, 2)
        h6 = hmax(h4, 2, 2)
        for i, (hr, r) in enumerate(((h2, 2), (h4, 4), (h6, 6))):
            if abs(d) > r:
                continue
            if pools[i] is None:
                pools[i] = arith.select(ok, hr, ninf)
            else:
                mx = arith.maxnumf(pools[i], hr)
                pools[i] = arith.select(ok, mx, pools[i])
    for i, v in enumerate([x_row] + pools):
        v = arith.select(hmask, zero, v)
        ob = f.add(blk, i * cb)
        dst = f.gep(op, f.mul(f.add(f.mul(ob, rows), f.add(y, 1)), wp * 16))
        f.store(v, dst)
        _border(f, op, ob, y, h, w, rows)
    f.close(parallel=True)
    f.ret(out)


def decode_kernel(f: _Body, name, levels, nc, nk) -> None:
    """The Detect / Pose head decode of Ultralytics (export mode) from the
    f32 [1, C, h, w] outputs of the head convolutions, per level (h, w,
    stride): the boxes of the 4 x 16 DFL bins (softmax, expectation,
    dist2bbox to xywh, times the stride), the class scores (sigmoid) and the
    keypoints ((k * 2 + anchor - 0.5) * stride, the visibility a sigmoid),
    into the [1, 4 + nc + 3 * nk, anchors] head output. The anchors are the
    pixel centres (x + 0.5, y + 0.5) of each level. In parallel over chunks
    of 64 anchors of a level times 4 parts (x and width, y and height, the
    classes, the keypoints); the bins, classes and keypoints are loops, so
    that the loads of all of them are not scheduled at once (spilled)."""
    na = sum(h * w for h, w, _ in levels)
    nch = 4 + nc + 3 * nk
    names, types = [], []
    for kind, c in (("box", 4 * REG_MAX), ("cls", nc), ("kpt", 3 * nk)):
        if c == 0:
            continue
        for i, (h, w, _) in enumerate(levels):
            names.append((kind, i))
            types.append(_memref([1, c, h, w], F32))
    ot = _memref([1, nch, na], F32, dynamic_layout=False)
    mems = f.func(name, types, ot)
    out = f.alloc(ot)
    ptr = {n: f.ptr_of(m, 4) for n, m in zip(names, mems)}
    op = f.ptr_of(out, 4)
    lane = llvm.intr_stepvector(VN)
    chunks = [-(-h * w // 64) for h, w, _ in levels]
    it = f.open_parallel(sum(chunks) * 4)
    chunk, part = f.divmod(it, 4)
    first, base = 0, 0
    for li, (h, w, stride) in enumerate(levels):
        n = h * w
        lo = f.cmp("uge", chunk, first)
        hi = f.cmp("ult", chunk, first + chunks[li])
        f.open_if(arith.andi(lo, hi))
        p0 = f.mul(f.sub(chunk, first), 64)
        left = arith.subi(f.i(n), p0)
        mask = f.prefix_mask(arith.minsi(left, f.i(64)))
        # Pixel coordinates of the lanes: the anchors minus 0.5.
        p0i = arith.trunci(I32, p0)
        pv = vector.broadcast(VN, p0i)
        pv = arith.addi(pv, lane)
        gy = arith.divui(pv, f.const(w, VN))
        gx = arith.remui(pv, f.const(w, VN))
        gx = arith.uitofp(VF, gx)
        gy = arith.uitofp(VF, gy)
        half = f.const(0.5, VF)
        sv = f.const(float(stride), VF)

        def load(kind, ch, li=li, p0=p0, n=n, mask=mask):
            src = f.gep(ptr[kind, li], f.mul(f.add(p0, f.mul(ch, n)), 4))
            return f.masked_load(src, mask, VF, 4)

        def store(ch, v, p0=p0, base=base, mask=mask):
            dst = f.gep(op, f.mul(f.add(p0, f.add(f.mul(ch, na), base)), 4))
            f.masked_store(v, dst, mask, 4)

        def dfl(side):
            """The expected distance of one box side (softmax of its bins)."""
            b, (m,), (top,) = f.open_loop(REG_MAX, [f.const(float("-inf"), VF)])
            x = load("box", f.add(b, side * REG_MAX))
            f.close([arith.maxnumf(m, x)])
            b, (s, t), (total, mean) = f.open_loop(
                REG_MAX, [f.const(0.0, VF)] * 2
            )
            x = load("box", f.add(b, side * REG_MAX))
            e = _exp(f, arith.subf(x, top))
            bf = vector.broadcast(VF, arith.uitofp(F32, b))
            ws = math.fma(e, bf, t)
            f.close([arith.addf(s, e), ws])
            return arith.divf(mean, total)

        # dist2bbox (xywh): (x1 + x2) / 2 and x2 - x1, as Ultralytics.
        for pi, (g, lo_side, hi_side) in enumerate(((gx, 0, 2), (gy, 1, 3))):
            f.open_if(f.cmp("eq", part, pi))
            a = arith.addf(g, half)
            v1 = arith.subf(a, dfl(lo_side))
            v2 = arith.addf(a, dfl(hi_side))
            ctr = arith.addf(v1, v2)
            ctr = arith.mulf(ctr, half)
            size = arith.subf(v2, v1)
            store(f.i(pi), arith.mulf(ctr, sv))
            store(f.i(pi + 2), arith.mulf(size, sv))
            f.close()
        f.open_if(f.cmp("eq", part, 2))
        k = f.open_for(nc)
        store(f.add(k, 4), _sigmoid(f, load("cls", k)))
        f.close()
        f.close()
        if nk:
            f.open_if(f.cmp("eq", part, 3))
            k = f.open_for(nk)
            two = f.const(2.0, VF)
            k3 = f.mul(k, 3)
            for j, g in ((0, gx), (1, gy)):
                v = math.fma(load("kpt", f.add(k3, j)), two, g)
                store(f.add(k3, 4 + nc + j), arith.mulf(v, sv))
            store(f.add(k3, 4 + nc + 2), _sigmoid(f, load("kpt", f.add(k3, 2))))
            f.close()
            f.close()
        f.close()
        first += chunks[li]
        base += n
    f.close(parallel=True)
    f.ret(out)


_KERNELS = {
    "s2d": s2d_kernel,
    "split2": split2_kernel,
    "upsample": upsample_kernel,
    "cat": cat_kernel,
    "sppf": sppf_kernel,
    "decode": decode_kernel,
}


def gen_kernels(kernels) -> str:
    """The MLIR module of the kernels rewrite_graph returned."""
    tcm = [s for k, s in kernels if k == "conv" and s.tcm_off is not None]
    module = ir.Module.create(LOC)
    with LOC:
        with ir.InsertionPoint(module.body):
            if tcm:
                _tcm_declarations(tcm)
        for kind, spec in kernels:
            with _Body(module) as f:
                if kind == "conv":
                    conv_kernel(f, spec)
                else:
                    _KERNELS[kind](f, *spec)
        if tcm:
            # last: the kernels keep their addresses (and alignment)
            with ir.InsertionPoint(module.body):
                _tcm_invalidate(tcm)
    module.operation.verify()
    return str(module)


def _tcm_declarations(tcm):
    """The functions of runtime/spacemit/BuddySpacemitTcm.c, and for every
    convolution the weight address of its TCM copy (_tcm_copy)."""
    for name, n in ((TCM_PAIR, 3), (TCM_HERE, 2)):
        ty = ir.FunctionType.get([I64] * n, [I64])
        fn = func.FuncOp(name, ty, visibility="private")
        fn.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
    internal = ir.Attribute.parse("#llvm.linkage<internal>")
    for c in tcm:
        zero = ir.IntegerAttr.get(I64, 0)
        llvm.mlir_global(I64, f"{c.name}_tcm", internal, value=zero)


def _tcm_invalidate(tcm):
    """buddy_yolov8_tcm_invalidate(): forget the weight addresses of the
    TCM copies (_tcm_copy), so that the next call copies the weights again.
    The runner calls it after it loads weights: new weights may be at the
    address of freed ones."""
    ty = ir.TypeAttr.get(ir.Type.parse("!llvm.func<void ()>"))
    fn = llvm.func("buddy_yolov8_tcm_invalidate", ty)
    with ir.InsertionPoint(fn.regions[0].blocks.append()):
        zero = llvm.mlir_constant(ir.IntegerAttr.get(I64, 0))
        for c in tcm:
            llvm.store(zero, llvm.mlir_addressof(PTR, f"{c.name}_tcm"))
        llvm.return_()


# ---------------------------------------------------------------------------
# Graph rewrite
# ---------------------------------------------------------------------------


class _Rewriter:
    def __init__(self, graph, params):
        self.g = graph
        self.params = params  # torch tensors, in graph.params order
        self.kernels = []
        self.names = set()
        # name -> (channels, h, w) of the values in the blocked layout
        self.blocked = {}
        # name of a blocked value -> its column-parity split (split2)
        self.phase = {}
        # (Conv, call name) of the convolutions with f32 NCHW outputs: the
        # last of each head branch
        self.head = []
        self.image_size = None

    def node(self, name):
        return self.g.node_table[name]

    def param(self, name):
        for i, p in enumerate(self.g.params):
            if p.name == name:
                return i
        raise KeyError(name)

    def set_param(self, name, array):
        i = self.param(name)
        node = self.node(name)
        node.tensor_meta["shape"] = torch.Size(list(array.shape))
        node.tensor_meta["dtype"] = TensorDType.Float32
        self.params[i] = torch.from_numpy(numpy.ascontiguousarray(array))

    def unlink(self, node):
        for p in node._parents:
            pn = self.g.node_table.get(p)
            if pn is not None:
                while node.name in pn._children:
                    pn._children.remove(node.name)
        node._parents = []

    def drop(self, node):
        """Remove a node whose uses are all rewritten."""
        self.unlink(node)
        node._children = []
        self.g.delete_node(node, [])

    def new_call(self, name, fn, args, shape, dtype):
        call = CallExternalOp(
            call_func_name=fn,
            args=list(args),
            args_index=[0] * len(args),
            tensor_meta={"shape": list(shape), "dtype": dtype},
            name=name,
            written_args=[],  # the kernels only read their arguments
        )
        call._parents = list(dict.fromkeys(args))
        for a in call._parents:
            self.node(a)._children.append(call.name)
        return call

    def put_call(self, target, fn, args, shape, dtype):
        """A call of fn in place of `target` (same name, same uses)."""
        self.unlink(target)
        call = self.new_call(target.name, fn, args, shape, dtype)
        idx = self.g.body.index(target)
        self.g.body[idx] = call
        self.g.node_table[call.name] = call
        call._children = target._children
        return call

    def insert_call(self, before, name, fn, args, shape, dtype):
        """A new call named `name` right before node `before`."""
        call = self.new_call(name, fn, args, shape, dtype)
        idx = self.g.body.index(before)
        self.g.body.insert(idx, call)
        self.g.node_table[name] = call
        self.g._inputs = [i + 1 if i >= idx else i for i in self.g._inputs]
        self.g._fake_params = [
            i + 1 if i >= idx else i for i in self.g._fake_params
        ]
        return call

    def fn_name(self, base):
        name, i = base, 1
        while name in self.names:
            i += 1
            name = f"{base}_{i}"
        self.names.add(name)
        return name

    # -----------------------------------------------------------------------

    def silu_of(self, conv):
        """(sigmoid, mul) of conv * sigmoid(conv), or None."""
        kids = [self.node(k) for k in conv._children]
        sig = [k for k in kids if isinstance(k, SigmoidOp)]
        if len(kids) != 2 or len(sig) != 1:
            return None
        mul = [k for k in kids if isinstance(k, MulOp)]
        if (
            len(mul) == 1
            and sorted(mul[0].args) == sorted([conv.name, sig[0].name])
            and sig[0]._children == [mul[0].name]
        ):
            return sig[0], mul[0]
        return None

    def first_conv_input(self, conv, x, wt):
        """The space-to-depth of the image for the first convolution (3 x 3,
        stride 2): returns its name and the weights of the equivalent
        2 x 2, stride 1 convolution on it."""
        _, c, h, w = self.node(x).tensor_meta["shape"]
        oc = wt.shape[0]
        assert wt.shape[1:] == (c, 3, 3) and list(conv.args[3]) == [2, 2]
        self.image_size = h
        name = self.fn_name("yolo_s2d")
        self.kernels.append(("s2d", (name, c, h, w)))
        node = self.insert_call(
            conv,
            f"{x}_s2d",
            name,
            [x],
            act_shape(4 * c, h // 2, w // 2),
            TensorDType.Float16,
        )
        self.blocked[node.name] = (-(-4 * c // 8) * 8, h // 2, w // 2)
        # Tap ky of the 3 x 3 kernel reads image row 2y + ky - 1: row
        # y + ky2 - 1 of the space-to-depth image, dy = ky + 1 - 2 * ky2.
        w2 = numpy.zeros((oc, -(-4 * c // 8) * 8, 2, 2), numpy.float32)
        for ky in range(3):
            ky2, dy = divmod(ky + 1, 2)
            for kx in range(3):
                kx2, dx = divmod(kx + 1, 2)
                for ch in range(c):
                    w2[:, ch * 4 + dy * 2 + dx, ky2, kx2] = wt[:, ch, ky, kx]
        return node.name, w2

    def phase_of(self, x, before):
        """The column-parity split of blocked value x (split2)."""
        if x not in self.phase:
            c, h, w = self.blocked[x]
            name = self.fn_name(f"yolo_split2_{c}_{h}x{w}")
            self.kernels.append(("split2", (name, c, h, w)))
            node = self.insert_call(
                before,
                f"{x}_phase",
                name,
                [x],
                phase_shape(c, h, w),
                TensorDType.Float16,
            )
            self.phase[x] = node.name
        return self.phase[x]

    def rewrite_conv(self, conv):
        x, wname, bname = conv.args[0], conv.args[1], conv.args[2]
        stride, padding, dilation = conv.args[3], conv.args[4], conv.args[5]
        transposed, groups = conv.args[6], conv.args[8]
        image = x in [n.name for n in self.g.inputs]
        if not image and x not in self.blocked:
            return
        wt = self.params[self.param(wname)].detach().numpy()
        bt = self.params[self.param(bname)].detach().numpy()
        oc, ic, kh, kw = wt.shape
        assert kh == kw and groups == 1 and not transposed
        assert list(stride) in ([1, 1], [2, 2]) and list(dilation) == [1, 1]
        assert list(padding) == [kh // 2] * 2, (conv.name, padding)
        s = stride[0]
        if image:
            x, wt = self.first_conv_input(conv, x, wt)
            ic, kh, s = wt.shape[1], 2, 1
        c, h, w = self.blocked[x]
        assert ic == c, (conv.name, ic, c)
        silu = self.silu_of(conv)
        target, residual = conv, None
        if silu is not None:
            target = silu[1]
            if len(target._children) == 1:
                add = self.node(target._children[0])
                if isinstance(add, AddOp):
                    other = [a for a in add.args if a != target.name]
                    if len(other) == 1 and other[0] in self.blocked:
                        residual = other[0]
                        target = add
        spec = Conv(
            self.fn_name(f"yolo_{conv.name}"),
            -(-c // 8) * 8,
            oc,
            kh,
            s,
            h,
            w,
            silu=silu is not None,
            residual=residual is not None,
            nchw=silu is None,
        )
        wp, bp = pack_conv(spec, wt, bt)
        self.set_param(wname, wp)
        self.set_param(bname, bp)
        self.kernels.append(("conv", spec))
        xin = self.phase_of(x, conv) if s == 2 else x
        args = [xin, wname, bname] + ([residual] if residual else [])
        dtype = TensorDType.Float32 if spec.nchw else TensorDType.Float16
        rest = [conv] + (list(silu) if silu else [])
        call = self.put_call(target, spec.name, args, spec.out_shape, dtype)
        for n in rest:
            if self.g.node_table.get(n.name) is n:
                self.drop(n)
        if spec.nchw:
            self.head.append((spec, call.name))
        else:
            self.blocked[call.name] = (oc, spec.hout, spec.wout)

    def rewrite_split(self, node):
        x, size, dim = node.args
        if x not in self.blocked:
            return
        c, h, w = self.blocked[x]
        assert dim == 1 and size % 8 == 0 and c % size == 0
        node._arguments = [x, size // 8, 0]
        n = c // size
        node.tensor_meta["shape"] = tuple(
            torch.Size(act_shape(size, h, w)) for _ in range(n)
        )
        node.tensor_meta["dtype"] = tuple(TensorDType.Float16 for _ in range(n))
        for k in node._children:
            gi = self.node(k)
            assert isinstance(gi, GetItemOp)
            gi.tensor_meta["shape"] = torch.Size(act_shape(size, h, w))
            gi.tensor_meta["dtype"] = TensorDType.Float16
            self.blocked[gi.name] = (size, h, w)

    def pool_of(self, name):
        """(input, kernel size) of max_pool(input)[0] named name, or None."""
        gi = self.g.node_table.get(name)
        if not isinstance(gi, GetItemOp) or gi.args[1] != 0:
            return None
        mp = self.node(gi.args[0])
        if not isinstance(mp, LowMemoryMaxPoolWithOffsetsOp):
            return None
        x, ks, st, pad, dil, ceil = mp.args
        k = ks[0]
        if (
            list(ks) != [k, k]
            or list(st) != [1, 1]
            or list(pad) != [k // 2] * 2
            or list(dil) != [1, 1]
            or ceil
        ):
            return None
        return x, k

    def rewrite_cat(self, node):
        xs, dim = node.args[0], node.args[1]
        if dim != 1 or not xs or xs[0] not in self.blocked:
            return
        # SPPF: [x, p(x), p(p(x)), p(p(p(x)))], p the 5 x 5 max pool.
        if len(xs) == 4 and all(
            self.pool_of(xs[i]) == (xs[i - 1], 5) for i in (1, 2, 3)
        ):
            c, h, w = self.blocked[xs[0]]
            name = self.fn_name(f"yolo_sppf_{c}_{h}x{w}")
            self.kernels.append(("sppf", (name, c, h, w)))
            call = self.put_call(
                node, name, [xs[0]], act_shape(4 * c, h, w), TensorDType.Float16
            )
            self.blocked[call.name] = (4 * c, h, w)
            return
        assert all(x in self.blocked for x in xs), node.name
        shapes = [self.blocked[x] for x in xs]
        assert all(c % 8 == 0 and (h, w) == shapes[0][1:] for c, h, w in shapes)
        cs = [s[0] for s in shapes]
        h, w = shapes[0][1:]
        name = self.fn_name(f"yolo_cat{len(cs)}_{sum(cs)}_{h}x{w}")
        self.kernels.append(("cat", (name, cs, h, w)))
        call = self.put_call(
            node, name, xs, act_shape(sum(cs), h, w), TensorDType.Float16
        )
        self.blocked[call.name] = (sum(cs), h, w)

    def rewrite_upsample(self, node):
        x, idx = node.args
        if x not in self.blocked:
            return
        c, h, w = self.blocked[x]
        oshape = list(node.tensor_meta["shape"])
        assert oshape == [1, c, 2 * h, 2 * w], (node.name, oshape)
        assert idx[0] is None and idx[1] is None
        name = self.fn_name(f"yolo_upsample2_{c}_{h}x{w}")
        self.kernels.append(("upsample", (name, c, h, w)))
        call = self.put_call(
            node, name, [x], act_shape(c, 2 * h, 2 * w), TensorDType.Float16
        )
        self.blocked[call.name] = (c, 2 * h, 2 * w)

    def rewrite_head(self, nc, nk):
        """The head decode (everything after the head convolutions) to one
        kernel, in place of the graph output."""
        out = [n for n in self.g.body if isinstance(n, OutputOp)]
        assert len(out) == 1 and len(out[0].args) == 1
        target = self.node(out[0].args[0])
        groups = {}
        for kind, c in (("box", 4 * REG_MAX), ("cls", nc), ("kpt", 3 * nk)):
            if c:
                groups[kind] = sorted(
                    [(sp, n) for sp, n in self.head if sp.oc == c],
                    key=lambda t: -t[0].hout,
                )
        sizes = [(sp.hout, sp.wout) for sp, _ in groups["box"]]
        assert len(self.head) == sum(len(g) for g in groups.values())
        assert all(
            [(sp.hout, sp.wout) for sp, _ in g] == sizes
            for g in groups.values()
        ), "the head convolutions do not form levels"
        levels = [(h, w, self.image_size // h) for h, w in sizes]
        na = sum(h * w for h, w, _ in levels)
        assert list(target.tensor_meta["shape"]) == [1, 4 + nc + 3 * nk, na]
        self.check_head_params(levels)
        name = self.fn_name("yolo_head_decode")
        self.kernels.append(("decode", (name, levels, nc, nk)))
        args = [
            n
            for kind in ("box", "cls", "kpt")
            if kind in groups
            for _, n in groups[kind]
        ]
        self.put_call(
            target, name, args, [1, 4 + nc + 3 * nk, na], TensorDType.Float32
        )

    def check_head_params(self, levels):
        """The anchors, strides and DFL weights of the graph are those the
        decode kernel computes."""
        ax, ay, st = [], [], []
        for h, w, stride in levels:
            gy, gx = numpy.meshgrid(
                numpy.arange(h), numpy.arange(w), indexing="ij"
            )
            ax.append(gx.reshape(-1) + 0.5)
            ay.append(gy.reshape(-1) + 0.5)
            st.append(numpy.full(h * w, stride))
        anchors = numpy.stack([numpy.concatenate(ax), numpy.concatenate(ay)])
        strides = numpy.concatenate(st)[None]
        found = set()
        for i, p in enumerate(self.g.params):
            t = self.params[i].detach().numpy()
            if t.shape == anchors.shape:
                assert numpy.array_equal(t, anchors), "unexpected anchors"
                found.add("anchors")
            elif t.shape == strides.shape:
                assert numpy.array_equal(t, strides), "unexpected strides"
                found.add("strides")
            elif t.shape == (1, REG_MAX, 1, 1):
                assert numpy.array_equal(
                    t.reshape(-1), numpy.arange(REG_MAX)
                ), "unexpected DFL weights"
                found.add("dfl")
        assert found == {"anchors", "strides", "dfl"}, found

    def place_tcm(self):
        """Weights into the TCM: those of the convolutions with the most
        pixel tiles (each tile reads its weights once) first, while they
        fit."""
        convs = [s for k, s in self.kernels if k == "conv"]
        used = 0
        for c in sorted(
            convs,
            key=lambda c: -(c.hout * (c.xt if not c.flat else c.qt / c.hout)),
        ):
            size = -(-c.w_elems() * 4 // 128) * 128
            if used + size <= TCM_BYTES:
                c.tcm_off = used
                used += size

    def remove_dead(self):
        changed = True
        while changed:
            changed = False
            for node in list(self.g.body):
                if isinstance(node, (PlaceholderOp, OutputOp)):
                    continue
                if not node._children:
                    self.drop(node)
                    changed = True

    def run(self, nc, nk):
        for node in list(self.g.body):
            if self.g.node_table.get(node.name) is not node:
                continue
            if isinstance(node, Conv2dOp):
                self.rewrite_conv(node)
            elif isinstance(node, SplitOp):
                self.rewrite_split(node)
            elif isinstance(node, CatOp):
                self.rewrite_cat(node)
            elif isinstance(node, UnsafeIndexOp):
                self.rewrite_upsample(node)
            elif isinstance(node, AddOp):
                assert not any(a in self.blocked for a in node.args), (
                    f"unfused add of blocked values: {node.name}"
                )
        self.rewrite_head(nc, nk)
        self.remove_dead()
        self.place_tcm()
        # The kernels still called (the max pools of the SPPF are not).
        called = {
            n.call_func_name
            for n in self.g.body
            if isinstance(n, CallExternalOp)
        }
        self.kernels = [
            (kind, spec)
            for kind, spec in self.kernels
            if (spec.name if kind == "conv" else spec[0]) in called
        ]
        self.g._enable_external_calls = True


def rewrite_graph(graph, params, nc, nk) -> list:
    """Rewrite the YOLOv8 graph (nc classes, nk keypoints) to the IME
    kernels (see the header); params (the torch tensors of graph.params, in
    order) get the packed weights. Returns the kernels to generate
    (gen_kernels)."""
    rw = _Rewriter(graph, params)
    rw.run(nc, nk)
    return rw.kernels

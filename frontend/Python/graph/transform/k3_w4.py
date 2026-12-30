# ===- k3_w4.py ----------------------------------------------------------------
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
# ===---------------------------------------------------------------------------
#
# Int4 group-quantized LLM layers for RVV with VLEN 1024 (the A100 cores of
# the SpacemiT K3), variant "w4g32" (docs/K3DeepSeekR1.md).
#
# 1. k3_w4_rewrite(graph, m, pos_input, threads) replaces every Linear
#    (MatmulOp / AddMMOp with a parameter weight) by a CallExternalOp to a
#    kernel and repacks the weight parameter in place:
#    - q / k / v projections that share an input become one 3-output kernel;
#    - gate / up projections followed by silu(gate) * up become one kernel
#      that returns the product;
#    - an RMSNorm feeding a kernel is computed by that kernel;
#    - RoPE, the KV cache update and attention over the cache become one
#      kernel that only visits the positions up to the current one; it reads
#      q / k / v and writes its output as the [rows, heads * dim] matrices of
#      the projections, so the head views in between disappear.
# 2. build_kernels(specs) builds those kernels with the MLIR Python bindings,
#    one func.func per shape in one module (scf / vector / memref,
#    scf.parallel for the threads); LLVM lowers the inner loop to vle8 / vsll /
#    vsra / vwmacc.vx.
#    Verification uses few-row kernels and _keep variants that omit unused
#    state writes. Commit kernels apply the accepted rows to recurrent state.
#
# Weight layout. W[K, N] is int4 with one f16 scale per (32-row group,
# column), rounded like llama.cpp Q4_0 (d = signed max / -8, q in [-8, 7]).
# Columns are split into tiles of NB = 128 (one e8 register at VLEN 1024);
# every tile is one contiguous block, group by group:
#
#   16 rows of 128 bytes   byte j of row p: low nibble  W[g*32 + 2p,   n0 + j]
#                                           high nibble W[g*32 + 2p+1, n0 + j]
#   128 f16 scales
#
# A thread streams its tiles linearly. x is quantized on the fly to int8 per
# 32-element group (absmax / 127); the products of a group accumulate exactly
# in int16 (32 * 127 * 8 < 2^15) and are scaled into f32 once per group.
#
# ===---------------------------------------------------------------------------

import numpy
import torch
from buddy_mlir import ir
from buddy_mlir.dialects import (
    arith,
    func,
    llvm,
    math,
    memref,
    scf,
    vector,
    vir,
)

from .. import Graph
from ..operation import (
    AddMMOp,
    AmaxOp,
    CacheAttentionOp,
    CacheUpdateOp,
    CallExternalOp,
    CausalConv1dOp,
    DivOp,
    ExpOp,
    GatedDeltaRuleOp,
    GetItemOp,
    GroupRMSNormOp,
    HCMixInjectOp,
    HCMixOp,
    HCPostOp,
    IndexPutOp,
    MatmulOp,
    MeanOp,
    MoEExpertsOp,
    MulOp,
    NegOp,
    OutputOp,
    PermuteOp,
    PlaceholderOp,
    PowOp,
    QKNormRopeOp,
    ReshapeOp,
    RsqrtOp,
    ScaledDotProductFlashAttentionForCpuOp,
    SigmoidOp,
    SubOp,
    SumDimOp,
    TopkOp,
    ViewOp,
)
from ..operation import AddOp as _AddOp
from ..type import TensorDType

# The version of the packed weight layout below (pack_tiles, pack_ime). Bump
# it whenever the bytes of the packed weights change: import_model.py records
# it in the weights manifest, so that a build does not reuse weights packed
# for another layout (the file sizes do not change). a210_w4.py includes it
# in its own version, as it packs the values of quantize_q4: bump it also
# when quantize_q4 changes.
W4G32_LAYOUT_VERSION = 1
G = 32  # rows per quantization group
NB = 128  # columns per weight tile
# Rows of a prefill chunk that share each unpacked weight vector.
PREFILL_MB = 4
# Prefill attention: query rows per work item, and head dimensions per pass.
# gen_config.py (w4g32_param_counts) requires prefill_chunk % ATTN_ROWS == 0
# (which also makes it a multiple of PREFILL_MB) and head_dim % ATTN_DIMS == 0.
ATTN_ROWS = 32
ATTN_DIMS = 16
# "prefill_ime": the matrix-engine tiles cover this many rows (two halves of
# 32, 4 row blocks of 8 each); a prefill chunk is a multiple of it
# (gen_config.py), run in blocks of this many rows.
IME_ROWS = 64
# Threads of the one-row matmuls of 16 tiles and more, which stream their
# weights: on the K3, 8 cores streaming read less in all than 5 or 6
# (27.5 GB/s on 8 threads, 31 GB/s on 4; a MoE step: 22.7 GB/s on 8, 25.3
# on 5 and 6).
DECODE_BW_THREADS = 6


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------


def tile_bytes(k: int) -> int:
    """Bytes of one tile of a [k, *] weight."""
    return (k // G) * (G // 2 * NB + NB * 2)


def packed_bytes(k: int, n: int) -> int:
    """Bytes of a packed [k, n] weight."""
    return tile_bytes(k) * (n // NB)


def quantize_q4(w: numpy.ndarray):
    """[K, N] floats -> int4 values q [K/G, G, N] and f16 scales [K/G, N],
    rounded like llama.cpp Q4_0 (scale = signed max / -8, q in [-8, 7])."""
    k, n = w.shape
    assert k % G == 0 and n % NB == 0, (k, n)
    w = w.astype(numpy.float32).reshape(k // G, G, n)
    idx = numpy.abs(w).argmax(axis=1)[:, None, :]
    signed_max = numpy.take_along_axis(w, idx, axis=1)[:, 0, :]
    scale = numpy.ascontiguousarray((signed_max / -8.0).astype(numpy.float16))
    s32 = scale.astype(numpy.float32)
    inv = numpy.where(s32 != 0, 1.0 / numpy.where(s32 != 0, s32, 1), 0)
    q = numpy.clip(numpy.rint(w * inv[:, None, :]), -8, 7).astype(numpy.int8)
    return q, scale


def dequantize_q4(q, scale) -> numpy.ndarray:
    """The [K, N] float matrix a (q, scale) pair stands for."""
    groups, _, n = q.shape
    w = q.astype(numpy.float32) * scale.astype(numpy.float32)[:, None, :]
    return w.reshape(groups * G, n)


def pack_tiles(q, scale) -> numpy.ndarray:
    """The tile layout of the module comment, as int8."""
    groups, _, n = q.shape
    rows = ((q[:, 0::2, :] & 0x0F) | ((q[:, 1::2, :] & 0x0F) << 4)).astype(
        numpy.uint8
    )
    rows = rows.reshape(groups, G // 2, n // NB, NB).transpose(2, 0, 1, 3)
    sc = (
        scale.view(numpy.uint8)
        .reshape(groups, n // NB, NB * 2)
        .transpose(1, 0, 2)
    )
    out = numpy.concatenate(
        [rows.reshape(n // NB, groups, G // 2 * NB), sc], axis=2
    )
    return out.reshape(-1).view(numpy.int8)


def pack_q4(w: numpy.ndarray) -> numpy.ndarray:
    """Quantize a [K, N] float matrix into the tile layout."""
    return pack_tiles(*quantize_q4(w))


# The IME layout of the prefill tiles ("prefill_ime"): per block of 8
# columns, per group: 128 bytes, byte c * 16 + j holding W[32g + j][8b + c]
# (low nibble) and W[32g + 16 + j][8b + c] (high nibble), i.e. the two 8 x 16
# int8 B operands of smt.vmadot, then the 8 f16 scales of the block.
IME_BLOCK = 128 + 16


def pack_ime(q, scale) -> numpy.ndarray:
    """The IME layout of an int4 matrix (quantize_q4)."""
    groups, _, n = q.shape
    b = ((q[:, :16, :] & 0x0F) | ((q[:, 16:, :] & 0x0F) << 4)).astype(
        numpy.uint8
    )
    b = b.reshape(groups, 16, n // 8, 8).transpose(2, 0, 3, 1)  # nb, g, c, j
    sc = scale.reshape(groups, n // 8, 8).transpose(1, 0, 2)  # nb, g, c
    sc = numpy.ascontiguousarray(sc).view(numpy.uint8)  # nb, g, 16
    out = numpy.concatenate([b.reshape(n // 8, groups, 128), sc], axis=2)
    return out.reshape(-1).view(numpy.int8)


def pack_q4_both(w: numpy.ndarray):
    """(tile layout, IME layout) of one quantization of w."""
    q, scale = quantize_q4(w)
    return pack_tiles(q, scale), pack_ime(q, scale)


def pack_glu_both(wg: numpy.ndarray, wu: numpy.ndarray):
    """(tile layout, IME layout) of gate and up: the tiles interleaved (g0,
    u0, g1, u1, ...); the IME blocks of gate, then those of up."""
    k, n = wg.shape
    tb = tile_bytes(k)
    g, gi = pack_q4_both(wg)
    u, ui = pack_q4_both(wu)
    tiles = numpy.stack(
        [g.reshape(n // NB, tb), u.reshape(n // NB, tb)], axis=1
    )
    return tiles.reshape(-1), numpy.concatenate([gi, ui])


def pack_glu(wg: numpy.ndarray, wu: numpy.ndarray) -> numpy.ndarray:
    """Gate and up tiles interleaved: g0, u0, g1, u1, ..."""
    return pack_glu_both(wg, wu)[0]


# ---------------------------------------------------------------------------
# Kernel specs
# ---------------------------------------------------------------------------


def kernel_spec(
    kind: str,
    m: int,
    k: int,
    ns: list,
    bias: bool,
    threads: int,
    ime=False,
    few=False,
) -> dict:
    """A matmul kernel: kind "plain" (x W), "multi" (x [W0 | W1 | ...] with
    one result per part, q / k / v) or "glu" (silu(x Wg) * (x Wu)); with
    `ime`, its tiles run on the matrix engine (IME layout, IME_ROWS rows
    per call: m a multiple of IME_ROWS, in blocks of IME_ROWS rows).
    `few` opts into RVV decode tiling with a K split for small
    plain matmuls."""
    if few and ime:
        raise ValueError("few-row dense kernels require RVV")
    name = f"k3_q4_{kind}_m{m}_k{k}_n{'_'.join(map(str, ns))}"
    if bias:
        name += "_b"
    direct = False
    if ime:
        name += "_ime"
        assert m % IME_ROWS == 0, m
        # "ime_direct": a chunk of several IME calls of a small K (<= 512:
        # little work per tile): all its rows quantized at once and its
        # (row block, tile) items in one parallel loop, the activations read
        # where they are (a few KiB per row block), not copied into the TCM
        # per row block
        direct = m > IME_ROWS and k // G <= 16
        if direct:
            name += "_d"
    spec = {
        "ime": ime,
        "ime_direct": direct,
        "name": name,
        "kind": kind,
        "m": m,
        "k": k,
        "ns": list(ns),
        "bias": bias,
        "threads": threads,
    }
    if few:
        assert kind in ("plain", "multi") and 2 <= m <= 4, spec
        spec["few"] = True
        spec["name"] += "_few"
    return spec


# ---------------------------------------------------------------------------
# Graph rewrite
# ---------------------------------------------------------------------------


class _Rewriter:
    """The graph rewrite. The weight packing and the kernel names are those
    of the K3 kernels; another kernel collection (graph/transform/a210_w4.py)
    subclasses it with its own (PREFIX, pack_q4, pack_glu, kernel_spec)."""

    PREFIX = "k3"

    def __init__(
        self,
        graph,
        m,
        threads,
        use_ime=False,
        ime_weights=None,
        cache=None,
        merge_pairs=False,
        router_bf16=False,
        moe_ime=False,
        few=False,
        mtp=False,
    ):
        self.g = graph
        self.merge_pairs = merge_pairs
        self.router_bf16 = router_bf16
        self.moe_ime = moe_ime
        self.few = few
        self.mtp = mtp
        self.f32_routers = []  # replaced by bf16 copies (rewrite_moe)
        self.m = m
        self.threads = threads
        self.refs = graph._params_ref
        self.kernels = {}
        self.uid = 0
        # The kernels of m rows run on the matrix engine and record their
        # weights in ime_weights; or (the other graph) the weights in
        # ime_weights get the same second, IME-layout copy, unused.
        self.use_ime = use_ime
        self.ime_weights = set() if ime_weights is None else ime_weights
        # Linears that stay f32 MatmulOps: the routers of MoE blocks
        self.keep_f32 = set()
        # packed MoE weights by the storage of their parameters, shared by
        # the rewrites of graphs traced from one model
        self.cache = {} if cache is None else cache

    def pack_q4(self, w):
        """(tile layout, IME layout) of a [K, N] weight."""
        return pack_q4_both(w)

    def pack_glu(self, wg, wu):
        """(tile layout, IME layout) of the gate and up weights."""
        return pack_glu_both(wg, wu)

    def kernel_spec(self, kind, m, k, ns, bias, ime=False):
        if self.few and kind not in ("plain", "multi"):
            raise RuntimeError(f"k3_w4: {kind} has no few-row kernel")
        few = self.few and (not self.mtp or m == self.m)
        return kernel_spec(kind, m, k, ns, bias, self.threads, ime, few)

    def add_param(self, name, array: numpy.ndarray, dtype: TensorDType):
        """A new parameter, after the existing ones (the importer binds
        placeholders to arguments in body order)."""
        node = PlaceholderOp()
        node._name = name
        node._tensor_meta = {
            "shape": torch.Size(list(array.shape)),
            "dtype": dtype,
        }
        idx = max(self.g._fake_params, default=-1) + 1
        self.g.body.insert(idx, node)
        self.g.node_table[name] = node
        self.g._inputs = [i + 1 if i >= idx else i for i in self.g._inputs]
        self.g._fake_params = [
            i + 1 if i >= idx else i for i in self.g._fake_params
        ]
        self.g._fake_params.append(idx)
        self.refs.append(torch.from_numpy(numpy.ascontiguousarray(array)))
        return name

    def set_weights(self, name, packed, rows):
        """Store the packed weight `name` (tile layout, IME layout); return
        the parameter a kernel of `rows` rows reads and whether it runs on
        the matrix engine."""
        tiles, ime = packed
        self.set_param(name, tiles, TensorDType.Int8)
        on_ime = (
            self.use_ime
            and (rows == self.m or (self.mtp and rows % self.m == 0))
            and rows % IME_ROWS == 0
        )
        if on_ime:
            self.ime_weights.add(name)
        if name in self.ime_weights:
            self.add_param(name + "_ime", ime, TensorDType.Int8)
        return (name + "_ime" if on_ime else name), on_ime

    # -- bookkeeping helpers ------------------------------------------------

    def param_index(self, name):
        for i, p in enumerate(self.g.params):
            if p.name == name:
                return i
        return None

    def weight(self, name) -> numpy.ndarray:
        return self.refs[self.param_index(name)].detach().float().numpy()

    def set_param(self, name, array: numpy.ndarray, dtype: TensorDType):
        i = self.param_index(name)
        node = self.g.node_table[name]
        node.tensor_meta["shape"] = torch.Size(list(array.shape))
        node.tensor_meta["dtype"] = dtype
        self.refs[i] = torch.from_numpy(numpy.ascontiguousarray(array))

    def drop_param(self, name):
        i = self.param_index(name)
        node = self.g.node_table[name]
        assert not node._children, (name, node._children)
        self.g.delete_node(node, [])
        del self.refs[i]

    def unlink(self, node):
        for p in node._parents:
            pn = self.g.node_table.get(p)
            if pn is not None and node.name in pn._children:
                pn._children.remove(node.name)

    def delete(self, node):
        """Delete a node whose children are all gone."""
        assert not node._children, (node.name, node._children)
        self.unlink(node)
        self.g.delete_node(node, [])

    def link(self, node, parents):
        node._parents = list(parents)
        for p in parents:
            self.g.node_table[p]._children.append(node.name)

    def insert_before(self, anchor, node):
        idx = self.g.body.index(anchor)
        self.g.body.insert(idx, node)
        self.g.node_table[node.name] = node
        # body indices of inputs / params after idx shift by one
        self.g._inputs = [i + 1 if i >= idx else i for i in self.g._inputs]
        self.g._fake_params = [
            i + 1 if i >= idx else i for i in self.g._fake_params
        ]

    def replace(self, old, new):
        """Put `new` in place of `old` (same name): keeps old's children."""
        assert new.name == old.name
        self.unlink(old)
        idx = self.g.body.index(old)
        self.g.body[idx] = new
        self.g.node_table[new.name] = new
        new._children = old._children

    def call(self, spec, args, out_shapes, anchor):
        self.kernels[spec["name"]] = spec
        self.uid += 1
        multi = len(out_shapes) > 1
        node = CallExternalOp(
            call_func_name=spec["name"],
            args=args,
            args_index=[0] * len(args),
            tensor_meta={
                "shape": (
                    [list(s) for s in out_shapes]
                    if multi
                    else list(out_shapes[0])
                ),
                "dtype": (
                    [TensorDType.Float32] * len(out_shapes)
                    if multi
                    else TensorDType.Float32
                ),
            },
            name=f"k3call_{self.uid}",
            written_args=[],  # the kernels only read their arguments
        )
        self.insert_before(anchor, node)
        self.link(node, args)
        return node

    def getitem(self, old, call, index, shape):
        """Put call[index] in place of `old`."""
        self.unlink(old)
        old._parents = []
        gi = GetItemOp()
        gi._name = old.name
        gi._arguments = [call.name, index]
        gi._tensor_meta = {
            "shape": torch.Size(shape),
            "dtype": TensorDType.Float32,
        }
        self.replace(old, gi)
        gi._parents = [call.name]
        call._children.append(gi.name)

    @staticmethod
    def _weight_arg(node):
        if isinstance(node, MatmulOp):
            return 0, 1, None
        if isinstance(node, AddMMOp):
            return 1, 2, 0
        return None

    def is_linear(self, node, tiled=True):
        """x W with a parameter W. With `tiled`, only a Linear the int4
        kernels compute: W [K, N] with K a multiple of G and N of NB (the
        tiles); the others (a few columns: a gate, the decay of a
        linear-attention layer) stay f32 MatmulOps."""
        pos = self._weight_arg(node)
        if pos is None:
            return False
        w = str(node.args[pos[1]])
        if not (
            isinstance(self.g.node_table.get(w), PlaceholderOp)
            and self.param_index(w) is not None
        ):
            return False
        if not tiled:
            return True
        shape = self._shape(w)
        return len(shape) == 2 and shape[0] % G == 0 and shape[1] % NB == 0

    # -- rewrites -----------------------------------------------------------

    def rewrite_qkv(self):
        """Three projections of one input, all biased (Qwen2) or all
        without bias (Qwen3) -> one "multi" kernel. With merge_pairs, also
        two (Qwen4's linear-attention qkv and z: one kernel, one read of the
        input; not for a model whose gate and up are two Linears of one
        input, which rewrite_glu fuses)."""
        groups = {}
        for node in list(self.g.body):
            if node.name in self.keep_f32:
                continue
            if isinstance(node, (AddMMOp, MatmulOp)) and self.is_linear(node):
                lhs_pos = self._weight_arg(node)[0]
                lhs = self.g.node_table[str(node.args[lhs_pos])]
                src = str(lhs.args[0]) if isinstance(lhs, ViewOp) else lhs.name
                groups.setdefault((src, type(node)), []).append(node)
        for nodes in groups.values():
            if len(nodes) != 3 and not (self.merge_pairs and len(nodes) == 2):
                continue
            lhs_pos, w_pos, b_pos = self._weight_arg(nodes[0])
            ws = [str(n.args[w_pos]) for n in nodes]
            bs = (
                [str(n.args[b_pos]) for n in nodes] if b_pos is not None else []
            )
            mats = [self.weight(w) for w in ws]
            kdim = mats[0].shape[0]
            ns = [mm.shape[1] for mm in mats]
            # one quantization of [Wq | Wk | Wv]; tiles never straddle two
            # parts, as each N is a multiple of NB
            packed = self.pack_q4(numpy.concatenate(mats, axis=1))
            lhs = str(nodes[0].args[lhs_pos])
            for n in nodes:
                self.unlink(n)
                n._parents = []
            w, ime = self.set_weights(ws[0], packed, self.m)
            spec = self.kernel_spec("multi", self.m, kdim, ns, bool(bs), ime)
            call = self.call(
                spec, [lhs, w] + bs[:1], [(self.m, n) for n in ns], nodes[0]
            )
            for i, n in enumerate(nodes):
                self.getitem(n, call, i, [self.m, ns[i]])
            if bs:
                bias = numpy.concatenate([self.weight(b) for b in bs])
                self.set_param(
                    bs[0], bias.astype(numpy.float32), TensorDType.Float32
                )
            for w in ws[1:] + bs[1:]:
                self.drop_param(w)

    def silu_input(self, node):
        """(x, the nodes that compute silu(x)) when `node` is silu(x) as
        torch decomposes it, else None: mul(x, sigmoid(x)) in either order
        (torch 2.10), or div(x, add(exp(neg(x)), 1)) (torch 2.14)."""

        def get(arg):
            return self.g.node_table.get(str(arg))

        def is_one(arg):
            if get(arg) is not None:
                return False
            try:
                return float(str(arg)) == 1.0
            except ValueError:
                return False

        if isinstance(node, MulOp):
            for x, s in (node.args[:2], node.args[1::-1]):
                sg = get(s)
                if isinstance(sg, SigmoidOp) and str(sg.args[0]) == str(x):
                    return get(x), [node, sg]
        if isinstance(node, DivOp):
            x, den = node.args[:2]
            ad = get(den)
            if isinstance(ad, _AddOp):
                for e, one in (ad.args[:2], ad.args[1::-1]):
                    ex = get(e)
                    if not (isinstance(ex, ExpOp) and is_one(one)):
                        continue
                    ng = get(ex.args[0])
                    if isinstance(ng, NegOp) and str(ng.args[0]) == str(x):
                        return get(x), [node, ad, ex, ng]
        return None

    def rewrite_glu(self):
        """mul(silu(vg), vu) (either order) with vg = view(mm(x, Wg)),
        vu = view(mm(x', Wu)) -> one "glu" kernel. silu: see silu_input."""
        for node in list(self.g.body):
            if (
                not isinstance(node, MulOp)
                or node.name not in self.g.node_table
            ):
                continue
            for act, up in (node.args[:2], node.args[1::-1]):
                vu = self.g.node_table.get(str(up))
                a = self.g.node_table.get(str(act))
                silu = self.silu_input(a) if a is not None else None
                if isinstance(vu, ViewOp) and silu is not None:
                    break
            else:
                continue
            vg, silu_nodes = silu
            if not isinstance(vg, ViewOp):
                continue
            mg = self.g.node_table.get(str(vg.args[0]))
            mu = self.g.node_table.get(str(vu.args[0]))
            if not (
                isinstance(mg, MatmulOp)
                and isinstance(mu, MatmulOp)
                and self.is_linear(mg)
                and self.is_linear(mu)
            ):
                continue
            wg, wu = str(mg.args[1]), str(mu.args[1])
            Wg, Wu = self.weight(wg), self.weight(wu)
            kdim, n = Wg.shape
            dead = silu_nodes + [vg, mg, vu, mu]
            lhs_u = self.g.node_table[str(mu.args[0])]
            self.unlink(node)
            node._parents = []
            for d in (mg, mu):
                self.unlink(d)
                d._parents = []
            w, ime = self.set_weights(wg, self.pack_glu(Wg, Wu), self.m)
            spec = self.kernel_spec("glu", self.m, kdim, [n], False, ime)
            call = self.call(spec, [str(mg.args[0]), w], [(self.m, n)], node)
            view = ViewOp()
            view._name = node.name
            shape = list(node.tensor_meta["shape"])
            view._arguments = [call.name, shape]
            view._tensor_meta = {
                "shape": torch.Size(shape),
                "dtype": TensorDType.Float32,
            }
            self.replace(node, view)
            view._parents = [call.name]
            call._children.append(view.name)
            for d in dead:
                d._children = []
                self.delete(d)
            if not lhs_u._children:
                self.delete(lhs_u)
            self.drop_param(wu)

    def _unview(self, name):
        """The node that `name` is a view / reshape of (itself if none)."""
        node = self.g.node_table[name]
        while isinstance(node, (ViewOp, ReshapeOp)):
            node = self.g.node_table[str(node.args[0])]
        return node.name

    def _router_of(self, x, idx, wts, experts):
        """The router (the Linear x Wr, Wr [hidden, experts]) of the MoE
        block whose experts get x and the routing idx, wts, if those are
        the routing the "moe" kernel computes (HF Qwen3-MoE's): the top-k of
        the softmax of x Wr, its values normalized to sum 1
        (norm_topk_prob). None otherwise."""
        nt = self.g.node_table
        gi, norm = nt[idx], nt[wts]
        if not (isinstance(gi, GetItemOp) and gi.args[1] == 1):
            return None
        topk = nt[str(gi.args[0])]
        if not isinstance(topk, TopkOp) or not isinstance(norm, DivOp):
            return None
        # the largest, over the experts
        targs = list(topk.args) + [-1, True][len(topk.args) - 2 :]
        if targs[2] not in (-1, 1) or not targs[3]:
            return None
        vals, total = (nt.get(str(a)) for a in norm.args)
        if not (
            isinstance(vals, GetItemOp)
            and str(vals.args[0]) == topk.name
            and vals.args[1] == 0
            and isinstance(total, SumDimOp)
            and str(total.args[0]) == vals.name
        ):
            return None
        # the softmax: exp(l - amax(l)) / sum
        sm = nt.get(str(topk.args[0]))
        if not isinstance(sm, DivOp):
            return None
        e, total = (nt.get(str(a)) for a in sm.args)
        if not (
            isinstance(e, ExpOp)
            and isinstance(total, SumDimOp)
            and str(total.args[0]) == e.name
        ):
            return None
        sub = nt.get(str(e.args[0]))
        if not isinstance(sub, SubOp):
            return None
        router, mx = (nt.get(str(a)) for a in sub.args)
        if not (isinstance(mx, AmaxOp) and str(mx.args[0]) == str(sub.args[0])):
            return None
        if (
            not isinstance(router, MatmulOp)
            or not self.is_linear(router, tiled=False)
            or self._unview(str(router.args[0])) != self._unview(x)
            or self._shape(str(router.args[1])) != [self._shape(x)[-1], experts]
        ):
            return None
        return router

    def mark_moe_routers(self):
        """Keep the routers of the MoE blocks f32 (rewrite_moe), before the
        other rewrites: a router with N % NB == 0 that shares its input with
        two other Linears (Qwen4's shared expert) is not a q / k / v group."""
        for node in self.g.body:
            if not isinstance(node, MoEExpertsOp):
                continue
            x, idx, wts = (str(a) for a in node.args[:3])
            experts = self._shape(str(node.args[4]))[0]
            router = self._router_of(x, idx, wts, experts)
            if router is not None:
                self.keep_f32.add(router.name)

    def rewrite_moe(self):
        """Each MoE block -> one "moe" kernel that also routes: from the
        experts' input x and the f32 router weight, it computes the logits,
        their softmax, the top-k experts and their weights (normalized to
        sum 1, Qwen3-MoE's norm_topk_prob), then the experts on all the
        experts' int4 tiles (pack_moe). The router stays f32: an int4 router
        can select other experts (llama.cpp does not quantize it either).
        The routing nodes (matmul, softmax, top-k) become dead.

        buddy::moe_experts_shared: the shared expert is packed as one more
        expert (its intermediate size must be the experts'), its f32 gate
        weight becomes an argument [k] of the kernel."""
        for node in list(self.g.body):
            if not isinstance(node, MoEExpertsOp):
                continue
            if self.PREFIX != "k3":
                raise RuntimeError(f"{self.PREFIX}_w4: no MoE kernels")
            x, idx, wts, gu, dn = (str(a) for a in node.args[:5])
            shared = [str(a) for a in node.args[5:8]]
            experts, hidden, inter = self._shape(dn)
            rows, topk = self._shape(idx)
            router = self._router_of(x, idx, wts, experts)
            if router is None:
                raise RuntimeError(
                    f"k3_w4: {node.name}: not the routing of the moe kernel "
                    "(softmax, top-k, the top-k weights normalized)"
                )
            self.keep_f32.add(router.name)
            rw = str(router.args[1])
            # the layout of the experts, the same for both graphs: the first
            # (prefill, with use_ime) decides
            ime = self.cache.setdefault(
                "moe_ime", self.use_ime and self.moe_ime
            )
            if ime and (inter % 64 or hidden % (8 * MOE_TILE_BLOCKS)):
                raise RuntimeError(
                    f"k3_w4: {node.name}: the MoE kernel on the matrix engine "
                    f"needs an intermediate size that is a multiple of 64 and "
                    f"a hidden size that is a multiple of "
                    f"{8 * MOE_TILE_BLOCKS}; got {inter} and {hidden}"
                )
            key = (ime,) + tuple(
                self.refs[self.param_index(p)].data_ptr()
                for p in [gu, dn] + shared[:2]
            )
            if shared:
                got = [self._shape(p) for p in shared]
                if got != [[2 * inter, hidden], [hidden, inter], [1, hidden]]:
                    raise RuntimeError(
                        f"k3_w4: {node.name}: the shared expert needs "
                        f"gate_up [{2 * inter}, {hidden}], down [{hidden}, "
                        f"{inter}] and gate [1, {hidden}] (the experts' "
                        f"intermediate size); got {got[0]}, {got[1]}, "
                        f"{got[2]}"
                    )
            if key not in self.cache:
                wgu, wdn = self.weight(gu), self.weight(dn)
                if shared:
                    sgu, sdn = self.weight(shared[0]), self.weight(shared[1])
                    wgu = numpy.concatenate((wgu, sgu[None]))
                    wdn = numpy.concatenate((wdn, sdn[None]))
                pack = pack_moe_ime if ime else pack_moe
                self.cache[key] = pack(wgu, wdn)
            gu_tiles, dn_tiles = self.cache[key]
            self.set_param(gu, gu_tiles, TensorDType.Int8)
            self.set_param(dn, dn_tiles, TensorDType.Int8)
            spec = moe_spec(
                rows,
                hidden,
                inter,
                experts,
                topk,
                min(self.threads, DECODE_BW_THREADS)
                if self.few
                else self.threads,
                bool(shared),
                ime,
                few=self.few,
            )
            if self.few:
                spec["router_threads"] = self.threads
            # router_bf16: the router as bf16 (bf16_bytes; exact for a bf16
            # checkpoint), half the bytes each row reads, in a parameter of
            # its own: the f32 one may have other users (router logits as
            # an output); remove_f32_routers drops it if not
            router_arg = rw
            if self.router_bf16:
                router_arg = self.add_param(
                    f"{rw}_bf16", bf16_bytes(self.weight(rw)), TensorDType.Int8
                )
                self.f32_routers.append(rw)
                spec = dict(spec, name=spec["name"] + "_rb", router_bf16=True)
            self.kernels[spec["name"]] = spec
            args = [x, router_arg, gu, dn]
            if shared:
                sg = shared[2]
                self.set_param(
                    sg,
                    self.weight(sg).reshape(-1).astype(numpy.float32),
                    TensorDType.Float32,
                )
                args.append(sg)
            call = CallExternalOp(
                call_func_name=spec["name"],
                args=args,
                args_index=[0] * len(args),
                tensor_meta={
                    "shape": [rows, hidden],
                    "dtype": TensorDType.Float32,
                },
                name=node.name,
                written_args=[],
            )
            self.replace(node, call)
            self.link(call, args)
            for p in shared[:2]:
                if not self.g.node_table[p]._children:
                    self.drop_param(p)

    def rewrite_plain(self):
        """Every other Linear -> one "plain" kernel, with the rows of its
        input (the lm_head of a prefill chunk sees its last row only)."""
        shared = {}
        for node in list(self.g.body):
            if not isinstance(node, MatmulOp):
                continue
            w = str(node.args[1])
            packed = shared.get(w)
            if packed is None and not self.is_linear(node):
                continue
            if node.name in self.keep_f32:
                continue
            rows = list(node.tensor_meta["shape"])[0]
            lhs = str(node.args[0])
            self.unlink(node)
            node._parents = []
            if packed is None:
                W = self.weight(w)
                kdim, n = W.shape
                packed_w, ime = self.set_weights(w, self.pack_q4(W), rows)
                if self.mtp:
                    shared[w] = (rows, kdim, n, packed_w, ime)
            else:
                packed_rows, kdim, n, packed_w, ime = packed
                if rows != packed_rows:
                    raise RuntimeError(
                        "k3_w4: shared MTP projection has different row counts"
                    )
            spec = self.kernel_spec("plain", rows, kdim, [n], False, ime)
            if rows == 1 and self.m > 1:
                # the lm_head of a prefill chunk: computed only when the
                # session needs the logits (buddy_set_prefill_logits)
                spec["name"] += "_prefill_logits"
                spec["prefill_logits"] = True
            call = CallExternalOp(
                call_func_name=spec["name"],
                args=[lhs, packed_w],
                args_index=[0, 0],
                tensor_meta={
                    "shape": [rows, n],
                    "dtype": TensorDType.Float32,
                },
                name=node.name,
                written_args=[],
            )
            self.kernels[spec["name"]] = spec
            self.replace(node, call)
            self.link(call, [lhs, packed_w])

    def _rope_input(self, name):
        """x of rope(x) = x * cos + rotate_half(x) * sin (HF Qwen2)."""
        add = self.g.node_table[name]
        if not isinstance(add, _AddOp):
            return None
        mul = self.g.node_table[str(add.args[0])]
        if not isinstance(mul, MulOp):
            return None
        return str(mul.args[0])

    def _inv_freq(self, dim):
        for p in self.g.params:
            if tuple(p.tensor_meta["shape"]) == (dim // 2,) and p._children:
                return p.name
        return None

    _HEAD_VIEWS = (ViewOp, ReshapeOp, PermuteOp)

    def _shape(self, name):
        return list(self.g.node_table[name].tensor_meta["shape"])

    def _matrix_above(self, name, cols):
        """The [m, cols] matrix that the head view `name` ([1, heads, m, d])
        is a view of: up through view / reshape / permute nodes and at most
        one RMSNorm over each head (Qwen3's q_norm / k_norm). Returns (the
        matrix, (norm weight, eps) or None)."""
        node = self.g.node_table[name]
        norm = None
        while True:
            if not isinstance(node, self._HEAD_VIEWS):
                found = None if norm else self._rmsnorm_of(node.name)
                if found is None:
                    break
                x, w, eps = found
                norm = (w, eps)
                node = self.g.node_table[x]
                continue
            node = self.g.node_table[str(node.args[0])]
            if self._shape(node.name) == [self.m, cols]:
                return node.name, norm
        raise RuntimeError(f"k3_w4: no [{self.m}, {cols}] matrix above {name}")

    def _matrix_below(self, node, cols):
        """The [m, cols] view of attention output `node` ([1, heads, m, d])
        that the o projection reads: down through getitem / view / reshape /
        permute nodes, each with a single user."""
        while self._shape(node.name) != [self.m, cols]:
            users = [self.g.node_table[c] for c in node._children]
            if len(users) != 1 or not isinstance(
                users[0], (GetItemOp,) + self._HEAD_VIEWS
            ):
                raise RuntimeError(
                    f"k3_w4: no [{self.m}, {cols}] view below {node.name}"
                )
            node = users[0]
        return node

    def rewrite_attention(self, pos_input: str):
        """RoPE + KV cache update + SDPA -> one attention kernel.

        The kernel gets the un-rotated q / k / v as the [m, heads * dim]
        outputs of their projections, the incoming KV caches, the start
        position and inv_freq; it rotates q and k, writes k and v into the
        caches in place, attends over the positions up to the current one
        only, and returns (out [m, heads * dim], lse, k_cache, v_cache). The
        view the o projection reads and the index_put nodes become getitems
        of the call; RoPE, cos / sin and the head views become dead."""
        for node in list(self.g.body):
            if not isinstance(node, ScaledDotProductFlashAttentionForCpuOp):
                continue
            puts = []
            for view in node.args[1:3]:
                n = self.g.node_table[str(view)]
                while not isinstance(n, IndexPutOp):
                    n = self.g.node_table[n._parents[0]]
                puts.append(n)
            kput, vput = puts
            q_pre = self._rope_input(str(node.args[0]))
            k_pre = self._rope_input(str(kput.args[2]))
            if q_pre is None or k_pre is None:
                raise RuntimeError("k3_w4: unexpected RoPE / attention pattern")
            _, heads, m, dim = self._shape(q_pre)
            cshape = self._shape(kput.name)
            kv_heads, ctx = cshape[1], cshape[2]
            inv_freq = self._inv_freq(dim)
            if inv_freq is None:
                raise RuntimeError("k3_w4: RoPE inv_freq parameter not found")
            q2, q_norm = self._matrix_above(q_pre, heads * dim)
            k2, k_norm = self._matrix_above(k_pre, kv_heads * dim)
            v2, v_norm = self._matrix_above(str(vput.args[2]), kv_heads * dim)
            if v_norm is not None or (q_norm is None) != (k_norm is None):
                raise RuntimeError("k3_w4: unexpected q / k / v norms")
            out = self._matrix_below(node, heads * dim)
            scale = float(node.kwargs.get("scale", dim**-0.5))
            spec = {
                "name": f"{self.PREFIX}_attn_m{m}_h{heads}_kv{kv_heads}"
                f"_d{dim}_c{ctx}",
                "kind": "attn",
                "m": m,
                "heads": heads,
                "kv_heads": kv_heads,
                "dim": dim,
                "scale": scale,
                "ctx": ctx,
                "threads": self.threads,
            }
            if q_norm is not None:
                # Qwen3: RMSNorm over each head of q and k before RoPE
                spec["name"] += "_qkn"
                spec["qk_norm_eps"] = q_norm[1]
            if (
                self.use_ime
                and m == IME_ROWS
                and dim % ATTN_IME_DIMS == 0
                and ctx % ATTN_IME_KEYS == 0
            ):
                spec["name"] += "_ime"
                spec["ime"] = True
            self.kernels[spec["name"]] = spec
            args = [
                q2,
                k2,
                v2,
                str(kput.args[0]),
                str(vput.args[0]),
                pos_input,
                inv_freq,
            ]
            if q_norm is not None:
                args += [q_norm[0], k_norm[0]]
            self.uid += 1
            call = CallExternalOp(
                call_func_name=spec["name"],
                args=args,
                args_index=[0] * len(args),
                tensor_meta={
                    "shape": [[m, heads * dim], [1, heads, m], cshape, cshape],
                    "dtype": [TensorDType.Float32] * 4,
                },
                name=f"k3attn_{self.uid}",
                # the KV caches, updated in place
                written_args=[3, 4],
            )
            first = min(self.g.body.index(kput), self.g.body.index(vput))
            self.insert_before(self.g.body[first], call)
            self.link(call, args)
            self.getitem(kput, call, 2, cshape)
            self.getitem(vput, call, 3, cshape)
            self.getitem(out, call, 0, [m, heads * dim])

    def rewrite_cache_attention(self):
        """buddy::cache_attention (frontend cache_attention.py) -> the
        attention kernel. The model normalizes and rotates q / k itself, so
        the kernel rotates by angle 0 (inv_freq zeros, a new parameter:
        cos 1, sin 0, which leaves q / k unchanged) and has no q / k norms.
        The op's results (o, k_cache, v_cache) are the kernel's 0, 2, 3."""
        for node in list(self.g.body):
            if not isinstance(node, CacheAttentionOp):
                continue
            if self.PREFIX != "k3":
                raise RuntimeError(f"{self.PREFIX}_w4: no cache_attention")
            q, k, v, kc, vc, pos = (str(a) for a in node.args[:6])
            scale = float(node.args[6])
            m, hd_all = self._shape(q)
            cshape = self._shape(kc)
            if len(cshape) != 4 or cshape[0] != 1:
                raise RuntimeError(
                    "k3_w4: cache_attention: the caches must be [1, Hkv, L, "
                    f"D], got {cshape}"
                )
            kv_heads, ctx, dim = cshape[1], cshape[2], cshape[3]
            heads = hd_all // dim
            if (
                dim <= 0
                or kv_heads <= 0
                or dim % ATTN_DIMS
                or (not 1 <= m <= 4 and (m < 1 or m % ATTN_ROWS))
                or hd_all % dim
                or heads % kv_heads
                or self._shape(vc) != cshape
                or self._shape(k) != [m, kv_heads * dim]
                or self._shape(v) != [m, kv_heads * dim]
                or self._shape(pos) != [m]
            ):
                raise RuntimeError(
                    "k3_w4: cache_attention: needs q [T, Hq * D], k / v "
                    "[T, Hkv * D], caches [1, Hkv, L, D], pos [T], Hq a "
                    f"multiple of Hkv, D a multiple of {ATTN_DIMS}, "
                    "T 1 to 4 or "
                    f"a multiple of {ATTN_ROWS}; got q {[m, hd_all]}, k "
                    f"{self._shape(k)}, v {self._shape(v)}, caches {cshape} "
                    f"/ {self._shape(vc)}, pos {self._shape(pos)}"
                )
            spec = {
                # the scale is a constant of the kernel: in its name, so that
                # attentions of one shape and another scale get their own
                "name": f"{self.PREFIX}_attn_m{m}_h{heads}_kv{kv_heads}"
                f"_d{dim}_c{ctx}_s{_eps_name(scale)}",
                "kind": "attn",
                "m": m,
                "heads": heads,
                "kv_heads": kv_heads,
                "dim": dim,
                "scale": scale,
                "ctx": ctx,
                "threads": self.threads,
            }
            if (
                self.use_ime
                and m == IME_ROWS
                and dim % ATTN_IME_DIMS == 0
                and ctx % ATTN_IME_KEYS == 0
            ):
                spec["name"] += "_ime"
                spec["ime"] = True
            self.kernels[spec["name"]] = spec
            inv = f"{self.PREFIX}_rope_off_d{dim}"
            if inv not in self.g.node_table:
                self.add_param(
                    inv,
                    numpy.zeros(dim // 2, numpy.float32),
                    TensorDType.Float32,
                )
            args = [q, k, v, kc, vc, pos, inv]
            call = CallExternalOp(
                call_func_name=spec["name"],
                args=args,
                args_index=[0] * len(args),
                tensor_meta={
                    "shape": [[m, heads * dim], [1, heads, m], cshape, cshape],
                    "dtype": [TensorDType.Float32] * 4,
                },
                name=node.name,
                written_args=[3, 4],
            )
            self.replace(node, call)
            self.link(call, args)
            for c in call._children:
                gi = self.g.node_table[c]
                if isinstance(gi, GetItemOp) and gi.args[1] in (1, 2):
                    gi._arguments = [gi.args[0], gi.args[1] + 1]

    def rewrite_cache_update(self):
        """Write MTP keys and values to the cache at the supplied positions."""
        for node in list(self.g.body):
            if not isinstance(node, CacheUpdateOp):
                continue
            args = [str(arg) for arg in node.args]
            key, value, kc, vc, pos = map(self._shape, args)
            if len(kc) != 4 or kc[0] != 1 or kc != vc:
                raise RuntimeError(
                    "k3_w4: cache_update needs matching [1, Hkv, L, D] caches"
                )
            _, heads, context, dim = kc
            rows = pos[0]
            if pos != [rows] or key != [rows, heads * dim] or value != key:
                raise RuntimeError(
                    "k3_w4: cache_update has incompatible "
                    "row and position shapes"
                )
            spec = {
                "name": f"k3_kv_update_m{rows}_h{heads}_c{context}_d{dim}",
                "kind": "kv_update",
                "m": rows,
                "heads": heads,
                "ctx": context,
                "dim": dim,
            }
            self._call_for(node, spec, args, written=(2, 3))

    def rewrite_qk_norm_rope(self):
        """buddy::qk_norm_rope (frontend cache_attention.py: the per-head
        RMSNorm and partial RoPE of q / k of a gated attention, and the
        sigmoid of its gate) -> one kernel (_qknr_fn), after checking the
        shapes it takes."""
        for node in list(self.g.body):
            if not isinstance(node, QKNormRopeOp):
                continue
            if self.PREFIX != "k3":
                raise RuntimeError(f"{self.PREFIX}_w4: no qk_norm_rope")
            args = [str(a) for a in node.args[:6]]
            m, width = self._shape(args[0])
            d = self._shape(args[2])[0]
            rot = self._shape(args[4])[-1]
            hq = width // (2 * d) if d else 0
            kw = self._shape(args[1])[-1]
            vr = min(HC_VW, rot // 2) if rot >= 2 else 0
            if (
                d % HC_VW
                or width % (2 * d)
                or kw % d
                or rot % 2
                or not vr
                or (rot // 2) % vr
                or rot > d
                or self._shape(args[1]) != [m, kw]
                or self._shape(args[3]) != [d]
                or self._shape(args[4]) != [m, rot]
                or self._shape(args[5]) != [m, rot]
            ):
                raise RuntimeError(
                    "k3_w4: qk_norm_rope: needs D a multiple of "
                    f"{HC_VW}, qg [T, Hq * 2D], k [T, Hkv * D], qn_w / kn_w "
                    "[D], cos / sin [T, R] with R even, R <= D and R / 2 at "
                    f"most {HC_VW} or a multiple of {HC_VW}; got qg "
                    f"{[m, width]}, k {self._shape(args[1])}, qn_w / kn_w "
                    f"{self._shape(args[2])} / {self._shape(args[3])}, cos / "
                    f"sin {self._shape(args[4])} / {self._shape(args[5])}"
                )
            spec = qknr_spec(
                m, hq, kw // d, d, rot, float(node.args[6]), self.threads
            )
            self._call_for(node, spec, args)

    def rewrite_gated_delta_rule(self):
        """buddy::gated_delta_rule (frontend linear_attention.py) -> the
        "gdr" kernel, which updates the state in place."""
        for node in list(self.g.body):
            if not isinstance(node, GatedDeltaRuleOp):
                continue
            if self.PREFIX != "k3":
                raise RuntimeError(f"{self.PREFIX}_w4: no gated delta rule")
            # q, k, v, g, beta, state, z, norm weight; eps
            args = [str(a) for a in node.args[:8]]
            m, qk = self._shape(args[0])
            sshape = self._shape(args[5])
            if len(sshape) != 4 or sshape[0] != 1:
                raise RuntimeError(
                    "k3_w4: gated_delta_rule: the state must be [1, Hv, Dk, "
                    f"Dv], got {sshape}"
                )
            _, hv, dk, dv = sshape
            hk = qk // dk
            if (
                dk % G
                or dv % G
                or qk % dk
                or hv % hk
                or self._shape(args[1]) != [m, qk]
                or self._shape(args[2]) != [m, hv * dv]
                or self._shape(args[3]) != [m, hv]
                or self._shape(args[4]) != [m, hv]
                or self._shape(args[6]) != [m, hv * dv]
                or self._shape(args[7]) != [dv]
            ):
                raise RuntimeError(
                    "k3_w4: gated_delta_rule: needs Dk and Dv multiples of "
                    f"{G}, q / k [T, Hk * Dk], v / z [T, Hv * Dv], g / beta "
                    f"[T, Hv], norm_w [Dv], Hv a multiple of Hk; got q "
                    f"{[m, qk]}, k {self._shape(args[1])}, v "
                    f"{self._shape(args[2])}, g {self._shape(args[3])}, beta "
                    f"{self._shape(args[4])}, z {self._shape(args[6])}, "
                    f"norm_w {self._shape(args[7])}, state {sshape}"
                )
            keep = self._keep_state(node)
            spec = gdr_spec(
                m,
                hk,
                hv,
                dk,
                dv,
                self.threads,
                float(node.args[8]),
                keep_state=keep,
            )
            if keep:
                self._call_for(node, spec, args, first_only=True)
                continue
            self.kernels[spec["name"]] = spec
            call = CallExternalOp(
                call_func_name=spec["name"],
                args=args,
                args_index=[0] * len(args),
                tensor_meta={
                    "shape": [[m, hv * dv], sshape],
                    "dtype": [TensorDType.Float32] * 2,
                },
                name=node.name,
                written_args=[5],
            )
            self.replace(node, call)
            self.link(call, args)

    def rewrite_causal_conv1d(self):
        """buddy::causal_conv1d (frontend linear_attention.py) -> the "conv"
        kernel (_conv_fn), which updates the state in place."""
        for node in list(self.g.body):
            if not isinstance(node, CausalConv1dOp):
                continue
            if self.PREFIX != "k3":
                raise RuntimeError(f"{self.PREFIX}_w4: no causal convolution")
            args = [str(a) for a in node.args[:4]]
            m, c = self._shape(args[0])
            taps = self._shape(args[2])[0]
            dilation = int(node.args[4])
            span = (taps - 1) * dilation
            if (
                c % HC_VW
                or self._shape(args[1]) != [1, 1, span, c]
                or self._shape(args[2]) != [taps, c]
            ):
                raise RuntimeError(
                    "k3_w4: causal_conv1d: needs channels a multiple of "
                    f"{HC_VW} and a state [1, 1, (K - 1) * dilation, C]; got "
                    f"x {[m, c]}, state {self._shape(args[1])}, w "
                    f"{self._shape(args[2])}, dilation {dilation}"
                )
            keep = self._keep_state(node)
            spec = conv_spec(
                m, c, taps, dilation, span, self.threads, keep_state=keep
            )
            if keep:
                self._call_for(node, spec, args[:3], first_only=True)
            else:
                self._call_for(node, spec, args, written=[1])

    def _keep_state(self, node):
        """Delete unused state outputs so the kernel can omit their writes."""
        items = [self.g.node_table[name] for name in node._children]
        if any(not isinstance(item, GetItemOp) for item in items):
            return False
        state_items = [item for item in items if item.args[1] != 0]
        if any(item._children for item in state_items):
            return False
        for item in state_items:
            self.delete(item)
        return True

    def rewrite_hyper_connections(self):
        """The elementwise operations of hyper-connection residuals (frontend
        hyper_connection.py) -> one kernel each (_grms_fn, _hcmix_fn,
        _hcpost_fn), after checking the shapes the kernels take: G groups of
        H values per row, H a multiple of HC_VW."""
        for node in list(self.g.body):
            if not isinstance(
                node, (GroupRMSNormOp, HCMixOp, HCMixInjectOp, HCPostOp)
            ):
                continue
            if self.PREFIX != "k3":
                raise RuntimeError(f"{self.PREFIX}_w4: no hyper-connections")
            if isinstance(node, GroupRMSNormOp):
                x, w = str(node.args[0]), str(node.args[1])
                m, width = self._shape(x)
                groups = int(node.args[3])
                self._check_hc(
                    node,
                    width,
                    groups,
                    self._shape(w) == [width],
                    f"x [T, G * H], w [G * H]; got x {[m, width]}, w "
                    f"{self._shape(w)}",
                )
                spec = grms_spec(
                    m,
                    groups,
                    width // groups,
                    float(node.args[2]),
                    self.threads,
                )
                self._call_for(node, spec, [x, w])
            elif isinstance(node, (HCMixOp, HCMixInjectOp)):
                inject = isinstance(node, HCMixInjectOp)
                args = [str(a) for a in node.args[: 3 if inject else 2]]
                m, width = self._shape(args[0])
                groups = int(node.args[-1])
                ok = self._shape(args[1]) == [m, width] and (
                    not inject or self._shape(args[2]) == [groups, width]
                )
                self._check_hc(
                    node,
                    width,
                    groups,
                    ok,
                    f"up, normed [T, G * H]{', winj [G, G * H]' if inject else ''}; "
                    f"got {[self._shape(a) for a in args]}",
                )
                spec = hcmix_spec(
                    m, groups, width // groups, inject, self.threads
                )
                self._call_for(node, spec, args)
            else:
                args = [str(a) for a in node.args[:3]]
                m, width = self._shape(args[0])
                groups = self._shape(args[2])[-1]
                self._check_hc(
                    node,
                    width,
                    groups,
                    self._shape(args[1]) == [m, width // groups]
                    and self._shape(args[2]) == [m, groups],
                    "hyper [T, G * H], y [T, H], inject [T, G]; got "
                    f"{[self._shape(a) for a in args]}",
                )
                spec = hcpost_spec(m, groups, width // groups, self.threads)
                self._call_for(node, spec, args)

    def _check_hc(self, node, width, groups, ok, shapes):
        """Refuse a hyper-connection operation whose shapes the kernels do
        not take."""
        if not ok or groups <= 0 or width % groups or (width // groups) % HC_VW:
            raise RuntimeError(
                f"k3_w4: {type(node).__name__}: needs G groups of H values, H "
                f"a multiple of {HC_VW}, and {shapes}"
            )

    def fuse_hcpost_grms(self):
        """grms(hcpost(hyper, y, inject), w) -> one kernel computing both
        (_hcpg_fn): the residual stream after a hyper-connection, and its
        group RMSNorm for the next one, in one pass over each group."""
        if self.PREFIX != "k3":
            return
        for node in list(self.g.body):
            if not (
                isinstance(node, CallExternalOp)
                and node.call_func_name.startswith("k3_grms_")
            ):
                continue
            x = self.g.node_table.get(str(node.args[0]))
            if not (
                isinstance(x, CallExternalOp)
                and x.call_func_name.startswith("k3_hcpost_")
            ):
                continue
            g = self.kernels[node.call_func_name]
            post = self.kernels[x.call_func_name]
            # the same groups (else the fused kernel reads inject with the
            # norm's group count)
            if any(g[key] != post[key] for key in ("m", "groups", "h")):
                continue
            # the fused call takes the place of hc_post: the norm's weight
            # must be defined before it (not computed from its result)
            w = self.g.node_table.get(str(node.args[1]))
            body = self.g.body
            if w in body and body.index(w) > body.index(x):
                continue
            shape = list(x.tensor_meta["shape"])
            spec = hcpg_spec(
                g["m"], g["groups"], g["h"], g["eps"], self.threads
            )
            args = [str(a) for a in x.args] + [str(node.args[1])]
            call = self.call(spec, args, [shape, shape], x)
            self.getitem(x, call, 0, shape)
            self.getitem(node, call, 1, shape)

    def _call_for(self, node, spec, args, written=(), first_only=False):
        """Put a call of the kernel `spec` with `args` in place of `node`
        (same name and results: getitems of a node of several results stay
        as they are)."""
        self.kernels[spec["name"]] = spec
        shape = node.tensor_meta["shape"]
        if first_only:
            shape = shape[0]
        multi = isinstance(shape, (list, tuple)) and isinstance(
            shape[0], (list, tuple, torch.Size)
        )
        shapes = [list(x) for x in shape] if multi else [list(shape)]
        call = CallExternalOp(
            call_func_name=spec["name"],
            args=args,
            args_index=[0] * len(args),
            tensor_meta={
                "shape": shapes if multi else shapes[0],
                "dtype": (
                    [TensorDType.Float32] * len(shapes)
                    if multi
                    else TensorDType.Float32
                ),
            },
            name=node.name,
            written_args=list(written),
        )
        self.replace(node, call)
        self.link(call, args)

    # Whether rewrite_narrow runs (the K3 kernels have _narrow_fn).
    NARROW_KERNELS = True

    def rewrite_narrow(self):
        """The f32 Linears of a few columns that the int4 kernels leave (the
        decay and gate inputs of the linear-attention layers) -> one f32
        kernel (_narrow_fn) per input, for the Linears of that input
        together: as MatmulOps they ran serially. Their weights are
        concatenated, each padded to whole vectors of HC_VW columns. A
        Linear of one column stays: a graph of one row computes it as a
        product and a sum (Qwen4's shared-expert gate), and the weights are
        shared by the prefill and decode graphs."""
        if not self.NARROW_KERNELS:
            return
        groups = {}
        for node in self.g.body:
            if not (
                isinstance(node, MatmulOp)
                and node.name not in self.keep_f32
                and self.is_linear(node, tiled=False)
                and not self.is_linear(node)
            ):
                continue
            x, w = str(node.args[0]), str(node.args[1])
            # the weight is repacked (padded, concatenated): only when this
            # matmul is its only consumer (a weight shared with another
            # matmul or operation keeps its layout, and its MatmulOps)
            if set(self.g.node_table[w]._children) != {node.name}:
                continue
            wshape = self._shape(w)
            if len(self._shape(x)) != 2 or len(wshape) != 2 or wshape[1] < 2:
                continue
            groups.setdefault(x, []).append(node)
        for x, nodes in groups.items():
            ws = [str(n.args[1]) for n in nodes]
            mats = [self.weight(w) for w in ws]
            m, k = self._shape(x)
            ns = [mm.shape[1] for mm in mats]
            packed = numpy.concatenate(
                [
                    numpy.pad(mm, ((0, 0), (0, -n % HC_VW)))
                    for mm, n in zip(mats, ns)
                ],
                axis=1,
            ).astype(numpy.float32)
            self.set_param(ws[0], packed, TensorDType.Float32)
            spec = narrow_spec(m, k, ns, self.threads)
            if len(nodes) == 1:
                self._call_for(nodes[0], spec, [x, ws[0]])
                continue
            for n in nodes:
                self.unlink(n)
                n._parents = []
            call = self.call(spec, [x, ws[0]], [(m, n) for n in ns], nodes[0])
            for i, n in enumerate(nodes):
                self.getitem(n, call, i, [m, ns[i]])
            for w in ws[1:]:
                self.drop_param(w)

    def _rmsnorm_of(self, name):
        """If `name` is view(w * (x * rsqrt(mean(x^2) + eps))) with a
        parameter w, return (x, w, eps), else None."""
        v = self.g.node_table.get(name)
        if isinstance(v, ViewOp):
            v = self.g.node_table.get(str(v.args[0]))
        while v is not None and type(v).__name__ == "AliasOp":
            v = self.g.node_table.get(str(v.args[0]))
        if not isinstance(v, MulOp):
            return None
        a, b = (self.g.node_table.get(str(x)) for x in v.args[:2])
        w, inner = (a, b) if isinstance(a, PlaceholderOp) else (b, a)
        if not isinstance(w, PlaceholderOp) or not isinstance(inner, MulOp):
            return None
        x = self.g.node_table.get(str(inner.args[0]))
        r = self.g.node_table.get(str(inner.args[1]))
        if not isinstance(r, RsqrtOp):
            return None
        ad = self.g.node_table.get(str(r.args[0]))
        if not isinstance(ad, _AddOp):
            return None
        mean = self.g.node_table.get(str(ad.args[0]))
        if not isinstance(mean, MeanOp):
            return None
        pw = self.g.node_table.get(str(mean.args[0]))
        if not (isinstance(pw, PowOp) and str(pw.args[0]) == x.name):
            return None
        return x.name, w.name, float(ad.args[1])

    def fuse_rmsnorm(self):
        """call(view(rmsnorm(x)), W, ...) -> call(view(x), W, ..., norm_w),
        for the matmul and the MoE kernels."""
        for node in list(self.g.body):
            if not isinstance(node, CallExternalOp) or not (
                "_q4_" in node.call_func_name
                or node.call_func_name.startswith("k3_moe_")
            ):
                continue
            found = self._rmsnorm_of(str(node.args[0]))
            if found is None:
                continue
            x, w, eps = found
            spec = dict(self.kernels[node.call_func_name])
            m, k = spec["m"], spec["k"]
            spec["norm_eps"] = eps
            spec["name"] = spec["name"] + "_rms"
            self.kernels[spec["name"]] = spec
            self.uid += 1
            view = ViewOp()
            view._name = f"k3view_{self.uid}"
            view._arguments = [x, [m, k]]
            view._tensor_meta = {
                "shape": torch.Size([m, k]),
                "dtype": TensorDType.Float32,
            }
            self.insert_before(node, view)
            self.link(view, [x])
            old_lhs = str(node.args[0])
            self.g.node_table[old_lhs]._children.remove(node.name)
            node._arguments = [view.name] + list(node.args[1:]) + [w]
            node._args_index = [0] * len(node._arguments)
            node._parents = (
                [view.name] + [p for p in node._parents if p != old_lhs] + [w]
            )
            self.g.node_table[w]._children.append(node.name)
            view._children.append(node.name)
            node.call_func_name = spec["name"]
        # drop the specs no call uses any more
        used = {
            n.call_func_name
            for n in self.g.body
            if isinstance(n, CallExternalOp)
        }
        self.kernels = {k: v for k, v in self.kernels.items() if k in used}

    def _view(self, x, shape, anchor):
        """A new view of node `x` as `shape`, inserted before `anchor`."""
        self.uid += 1
        view = ViewOp()
        view._name = f"k3view_{self.uid}"
        view._arguments = [x, list(shape)]
        view._tensor_meta = {
            "shape": torch.Size(shape),
            "dtype": TensorDType.Float32,
        }
        self.insert_before(anchor, view)
        self.link(view, [x])
        return view

    def fuse_residual(self):
        """add(h, view(call(...))) -> view(call(..., view(h))) for the
        one-row "plain" and "moe" kernels (decode: the o projection and the
        MoE block before the residual adds): the kernel writes h + its
        result, the same sum, on all threads instead of a serial loop of
        the graph. The K3 kernels only (the residual argument)."""
        if self.PREFIX != "k3":
            return
        # the order of the graph: the residual becomes an argument of the
        # call, so it must be computed before it (the views inserted below
        # and the adds they replace keep the order of the others)
        pos = {n.name: i for i, n in enumerate(self.g.body)}
        for node in list(self.g.body):
            if not isinstance(node, _AddOp) or len(node.args) != 2:
                continue
            out_shape = list(node.tensor_meta["shape"])
            for res, other in (node.args, node.args[::-1]):
                res, other = str(res), str(other)
                v = self.g.node_table.get(other)
                if not isinstance(v, ViewOp) or v._children != [node.name]:
                    continue
                call = self.g.node_table.get(str(v.args[0]))
                if (
                    not isinstance(call, CallExternalOp)
                    or call._children != [v.name]
                    or call.call_func_name not in self.kernels
                ):
                    continue
                spec = self.kernels[call.call_func_name]
                if (
                    spec["kind"] not in ("plain", "moe")
                    or spec["m"] != 1
                    or spec.get("ime")
                    or spec.get("prefill_logits")
                    or spec.get("residual")
                    or list(self.g.node_table[res].tensor_meta["shape"])
                    != out_shape
                    or pos.get(res, -1) >= pos[call.name]
                ):
                    continue
                cols = list(call.tensor_meta["shape"])
                spec = dict(spec, name=spec["name"] + "_res", residual=True)
                self.kernels[spec["name"]] = spec
                rv = self._view(res, cols, call)
                call._arguments = list(call.args) + [rv.name]
                call._args_index = [0] * len(call._arguments)
                call._parents = list(call._parents) + [rv.name]
                rv._children.append(call.name)
                call.call_func_name = spec["name"]
                # the add -> a view of the call's result
                self.unlink(node)
                node._parents = []
                out = ViewOp()
                out._name = node.name
                out._arguments = [call.name, out_shape]
                out._tensor_meta = {
                    "shape": torch.Size(out_shape),
                    "dtype": TensorDType.Float32,
                }
                self.replace(node, out)
                out._parents = [call.name]
                call._children.append(out.name)
                break
        used = {
            n.call_func_name
            for n in self.g.body
            if isinstance(n, CallExternalOp)
        }
        self.kernels = {k: v for k, v in self.kernels.items() if k in used}

    def remove_f32_routers(self):
        """Drop the f32 routers that rewrite_moe replaced by bf16 copies
        and nothing else uses (after remove_dead)."""
        for rw in self.f32_routers:
            if rw in self.g.node_table and not self.g.node_table[rw]._children:
                self.drop_param(rw)

    def remove_dead(self):
        """Delete computed nodes nothing uses (outputs are children)."""
        changed = True
        while changed:
            changed = False
            for node in list(self.g.body):
                if isinstance(node, (PlaceholderOp, OutputOp)):
                    continue
                if not node._children:
                    self.delete(node)
                    changed = True


def k3_w4_rewrite(
    graph: Graph,
    m: int,
    pos_input: str,
    threads: int,
    use_ime: bool = False,
    ime_weights: set = None,
    cache: dict = None,
    rewriter=_Rewriter,
    merge_pairs: bool = False,
    router_bf16: bool = False,
    moe_ime: bool = False,
    few: bool = False,
    mtp: bool = False,
) -> list:
    """Rewrite the Linear layers and attention of `graph` (m rows per call,
    start position in the graph input `pos_input`) to kernel calls; the
    kernels split their work over `threads` threads.

    "prefill_ime": with `use_ime`, the kernels of m (a multiple of
    IME_ROWS) rows run on
    the matrix engine, on a second copy of their weights in the IME layout,
    and their weights are added to `ime_weights`. The other graph is then
    rewritten with that set, so that its weights get the same copies.

    `cache` (a dict, optional) keeps the packed MoE weights for the rewrite
    of another graph traced from the same model.

    `merge_pairs`: two Linears of one input as one "multi" kernel too
    (rewrite_qkv; Qwen4's linear-attention qkv and z). `router_bf16`: the
    MoE routers stored as bf16 (exact for a bf16 checkpoint), read as f32.
    `moe_ime`: with `use_ime`, the MoE blocks on the matrix engine too
    (_moe_ime), in both graphs: the first rewritten decides.
    `few`: use the few-row kernels for verification.
    `mtp`: share packed weights between repeated projections within a graph.

    `rewriter`: the _Rewriter subclass of another kernel collection.

    Returns the kernel specs used. Must run after eliminate_transpose (the
    weights are [K, N]) and identically on graphs that share one weight
    layout (prefill and decode).
    """
    rw = rewriter(
        graph,
        m,
        threads,
        use_ime,
        ime_weights,
        cache=cache,
        merge_pairs=merge_pairs,
        router_bf16=router_bf16,
        moe_ime=moe_ime,
        few=few,
        mtp=mtp,
    )
    rw.mark_moe_routers()
    # The MTP KV graphs only use K and V; keep their packed weights in
    # separate parameters that also appear in the draft graph.
    if not mtp:
        rw.rewrite_qkv()
    rw.rewrite_glu()
    rw.rewrite_moe()
    rw.rewrite_plain()
    rw.rewrite_attention(pos_input)
    rw.rewrite_cache_attention()
    if mtp:
        rw.rewrite_cache_update()
    rw.rewrite_qk_norm_rope()
    rw.rewrite_gated_delta_rule()
    rw.rewrite_causal_conv1d()
    rw.rewrite_hyper_connections()
    rw.rewrite_narrow()
    rw.fuse_hcpost_grms()
    rw.fuse_rmsnorm()
    rw.fuse_residual()
    rw.remove_dead()
    rw.remove_f32_routers()
    graph._enable_external_calls = True
    return list(rw.kernels.values())


# ---------------------------------------------------------------------------
# Kernel generation, with the MLIR Python bindings
# ---------------------------------------------------------------------------
#
# Each kernel is a func.func of one module. The helpers below create
# operations at the current insertion point and return their result values.


def _vec(n, t):
    return ir.VectorType.get([n], t)


def _memref(shape, t, strides=None):
    """A memref type; `strides` (None: identity layout) and the offset are
    dynamic where they are None."""
    if strides is None:
        return ir.MemRefType.get(shape, t)
    dyn = ir.ShapedType.get_dynamic_stride_or_offset()
    layout = ir.StridedLayoutAttr.get(
        dyn, [dyn if s is None else s for s in strides]
    )
    return ir.MemRefType.get(shape, t, layout=layout)


class _Types:
    """The types of the kernels (created in the active context)."""

    def __init__(self):
        d = ir.ShapedType.get_dynamic_size()
        self.index = ir.IndexType.get()
        self.i1 = ir.IntegerType.get_signless(1)
        self.i8 = ir.IntegerType.get_signless(8)
        self.i16 = ir.IntegerType.get_signless(16)
        self.i32 = ir.IntegerType.get_signless(32)
        self.i64 = ir.IntegerType.get_signless(64)
        self.f16 = ir.F16Type.get()
        self.f32 = ir.F32Type.get()
        # memref<?x?xf32, strided<[?, 1], offset: ?>> and friends: the
        # layouts the graph passes its tensors with
        self.mat = _memref([d, d], self.f32, [None, 1])
        self.imat = _memref([d, d], self.i64, [None, 1])
        self.bytes = _memref([d], self.i8, [1])
        self.row = _memref([d], self.f32, [1])
        self.cache = _memref([d, d, d, d], self.f32, [None, None, None, 1])
        self.pos = _memref([d], self.i64, [None])


class _Fn:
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


def _addi(a, b):
    return arith.AddIOp(a, b).result


def _subi(a, b):
    return arith.SubIOp(a, b).result


def _muli(a, b):
    return arith.MulIOp(a, b).result


def _divui(a, b):
    return arith.DivUIOp(a, b).result


def _addf(a, b):
    return arith.AddFOp(a, b).result


def _subf(a, b):
    return arith.SubFOp(a, b).result


def _mulf(a, b):
    return arith.MulFOp(a, b).result


def _divf(a, b):
    return arith.DivFOp(a, b).result


def _fma(a, b, c):
    return math.FmaOp(a, b, c).result


def _bcast(t, v):
    return vector.BroadcastOp(t, v).result


def _reduce(t, kind, v, reassoc=False):
    fastmath = (
        ir.Attribute.parse("#arith.fastmath<reassoc>") if reassoc else None
    )
    return vector.ReductionOp(
        t, ir.Attribute.parse(f"#vector.kind<{kind}>"), v, fastmath=fastmath
    ).result


def _read(t, mem, indices, pad, column=False):
    """vector.transfer_read of a 1-D vector along the last dimension of
    `mem`, or along the first one of a 2-D `mem` (column)."""
    rank = ir.MemRefType(mem.type).rank
    perm = (
        ir.AffineMap.get(2, 0, [ir.AffineDimExpr.get(0)])
        if column
        else ir.AffineMap.get_minor_identity(rank, 1)
    )
    return vector.TransferReadOp(t, mem, indices, perm, pad, [True]).result


def _write(v, mem, indices, column=False):
    rank = ir.MemRefType(mem.type).rank
    perm = (
        ir.AffineMap.get(2, 0, [ir.AffineDimExpr.get(0)])
        if column
        else ir.AffineMap.get_minor_identity(rank, 1)
    )
    vector.TransferWriteOp(None, v, mem, indices, perm, [True])


def _alloc(t):
    return memref.AllocOp(t, [], [], alignment=128).result


def _row_block(mem, row0, rows, cols):
    """Rows [row0, row0 + rows) of a 2-D memref (last dim stride 1) as a
    [rows, cols] view."""
    t = ir.MemRefType(mem.type)
    dyn = ir.ShapedType.get_dynamic_stride_or_offset()
    strides, _ = t.get_strides_and_offset()
    rt = ir.MemRefType.get(
        [rows, cols],
        t.element_type,
        layout=ir.StridedLayoutAttr.get(dyn, [strides[0], 1]),
    )
    return memref.SubViewOp(
        rt, mem, [row0], [], [], [dyn, 0], [rows, cols], [1, 1]
    ).result


def _parallel(fn, his):
    """scf.parallel over [0, hi) for each hi; returns (op, induction vars).
    The body must end with scf.ReduceOp([], 0)."""
    n = len(his)
    op = scf.ParallelOp([], [fn.idx(0)] * n, his, [fn.idx(1)] * n, [])
    block = op.region.blocks.append(*[ir.IndexType.get()] * n)
    return block, list(block.arguments)


def _exp(fn, ty, x, lanes):
    """exp(x) for vector<lanes x f32> (|x| <= 87): 2^n * p(r), p degree 6."""
    vf, vi = _vec(lanes, ty.f32), _vec(lanes, ty.i32)
    xd = arith.MinimumFOp(
        arith.MaximumFOp(x, fn.const(vf, -87.0)).result, fn.const(vf, 87.0)
    ).result
    # round to nearest even: (y + 1.5 2^23) - 1.5 2^23 in f32 arithmetic
    # (|y| < 2^22): the result of math.roundeven in two additions, where
    # LLVM expands math.roundeven for RVV into |y|, a compare, two masked
    # conversions between the two writes of the rounding mode (fsrm), and a
    # sign injection. The additions round in the current rounding mode:
    # this needs the default, round to nearest even (frm = RNE), which
    # nothing in the generated code or the runtime changes.
    magic = fn.const(vf, 12582912.0)
    nf = _subf(_addf(_mulf(xd, fn.const(vf, 1.4426950408889634)), magic), magic)
    r = _fma(nf, fn.const(vf, -0.6931471805599453), xd)
    coeffs = [1.0 / 720, 1.0 / 120, 1.0 / 24, 1.0 / 6, 0.5, 1.0, 1.0]
    p = fn.const(vf, coeffs[0])
    for c in coeffs[1:]:
        p = _fma(p, r, fn.const(vf, c))
    n = arith.FPToSIOp(vi, nf).result
    bits = arith.ShLIOp(_addi(n, fn.const(vi, 127)), fn.const(vi, 23)).result
    return _mulf(p, arith.BitcastOp(vf, bits).result)


def _silu_mul(fn, ty, g, u, lanes):
    """silu(g) * u = g / (1 + exp(-g)) * u."""
    vf = _vec(lanes, ty.f32)
    e = _exp(fn, ty, arith.NegFOp(g).result, lanes)
    return _mulf(_divf(g, _addf(e, fn.const(vf, 1.0))), u)


def _act_types(ty, spec):
    """The quantized activations: int8 values and one f32 scale per group;
    for IME tiles, the A operands of smt.vmadot ([group][row block of 8]
    [k 0-15 | k 16-31][row % 8][16]) and the scale of each row 8 times (f16,
    [group][row block][row % 8][8]), for the IME_ROWS rows of one IME
    call."""
    m, k = spec["m"], spec["k"]
    if spec.get("ime"):
        # ime_direct: those of all the row blocks, block after block
        blocks = m // IME_ROWS if spec.get("ime_direct") else 1
        return (
            _memref([blocks * k // G, IME_ROWS // 8, 256], ty.i8),
            _memref([blocks * k // G, IME_ROWS // 8, 64], ty.f16),
        )
    return (
        _memref([m, k], ty.i8),
        _memref([m, k // G], ty.f32),
    )


def _tile_types(ty, spec):
    t = [ty.bytes, *_act_types(ty, spec), ty.index, ty.mat, ty.index]
    if spec["kind"] == "glu":
        t.append(ty.mat)
    if spec["bias"]:
        t += [ty.row, ty.index]
    if spec.get("residual"):
        t.append(ty.mat)  # added to the outputs (fuse_residual)
    if spec.get("ime"):
        t.append(ty.index)  # the first group of the pass (_ime_pass_groups)
    return t


def _accumulate(fn, ty, spec, a, wtile, rows, g_lo=None, g_hi=None):
    """f32 accumulators (vector<NB x f32>) of `rows` over the groups
    [g_lo, g_hi) (default: all) of weight tile `wtile`."""
    k = spec["k"]
    vf, v8, v16, v32 = (_vec(NB, t) for t in (ty.f32, ty.i8, ty.i16, ty.i32))
    four = fn.const(v8, 4)
    tbase = _muli(wtile, fn.idx(tile_bytes(k)))
    zero = fn.const(vf, 0.0)
    loop = scf.ForOp(
        fn.idx(0) if g_lo is None else g_lo,
        fn.idx(k // G) if g_hi is None else g_hi,
        fn.idx(1),
        [zero] * len(rows),
    )
    with ir.InsertionPoint(loop.body):
        g = loop.induction_variable
        gbase = _addi(tbase, _muli(g, fn.idx(G // 2 * NB + NB * 2)))
        kg = _muli(g, fn.idx(G))
        acc16 = [fn.const(v16, 0)] * len(rows)
        for p in range(G // 2):
            # 4 row pairs (512 bytes, contiguous) per load: a vector load
            # costs about the same whatever its size on the A100, and with
            # the exact VLEN given to llc the 128-byte slices are register
            # halves of one vl4r.
            if p % 4 == 0:
                wide = vector.LoadOp(
                    _vec(4 * NB, ty.i8), a["w"], [_addi(gbase, fn.idx(p * NB))]
                ).result
            w = vector.ExtractStridedSliceOp(
                v8, wide, [(p % 4) * NB], [NB], [1]
            ).result
            lo = arith.ShRSIOp(arith.ShLIOp(w, four).result, four).result
            hi = arith.ShRSIOp(w, four).result
            halves = [arith.ExtSIOp(v16, h).result for h in (lo, hi)]
            for i, row in enumerate(rows):
                for j, half in enumerate(halves):
                    xb = memref.LoadOp(
                        a["xq"], [row, _addi(kg, fn.idx(2 * p + j))]
                    ).result
                    xv = _bcast(v16, arith.ExtSIOp(ty.i16, xb).result)
                    acc16[i] = _addi(acc16[i], _muli(half, xv))
        raw = vector.LoadOp(
            _vec(2 * NB, ty.i8), a["w"], [_addi(gbase, fn.idx(G // 2 * NB))]
        ).result
        scale = arith.ExtFOp(
            vf, vector.BitCastOp(_vec(NB, ty.f16), raw).result
        ).result
        outs = []
        for i, row in enumerate(rows):
            xs = _bcast(vf, memref.LoadOp(a["xs"], [row, g]).result)
            # the scale before the conversion: with the conversion first, llc
            # allocates the registers of the 4-row prefill tiles worse
            # (prefill ~5% slower on the K3)
            sx = _mulf(scale, xs)
            prod = arith.SIToFPOp(
                vf, arith.ExtSIOp(v32, acc16[i]).result
            ).result
            outs.append(_fma(prod, sx, loop.inner_iter_args[i]))
        scf.YieldOp(outs)
    return list(loop.results)


def _tile_fn(ty, spec):
    """One weight tile (NB output columns) for all the rows."""
    m = spec["m"]
    mb = m if m in (1, 2, 3) else PREFILL_MB
    assert m % mb == 0, (m, mb)
    names = ["w", "xq", "xs", "wt", "out", "ocol"]
    if spec["kind"] == "glu":
        names.append("out2")
    if spec["bias"]:
        names += ["bias", "bcol"]
    if spec.get("residual"):
        names.append("res")
    fn = _Fn(f"{spec['name']}__tile", _tile_types(ty, spec), [], public=False)
    a = dict(zip(names, fn.args))
    vf = _vec(NB, ty.f32)
    with ir.InsertionPoint(fn.entry):
        loop = scf.ForOp(fn.idx(0), fn.idx(m), fn.idx(mb))
        with ir.InsertionPoint(loop.body):
            rows = [
                _addi(loop.induction_variable, fn.idx(i)) for i in range(mb)
            ]
            if spec["kind"] == "glu":
                tg = _muli(a["wt"], fn.idx(2))
                gate = _accumulate(fn, ty, spec, a, tg, rows)
                up = _accumulate(fn, ty, spec, a, _addi(tg, fn.idx(1)), rows)
                vals = [_silu_mul(fn, ty, g, u, NB) for g, u in zip(gate, up)]
            else:
                vals = _accumulate(fn, ty, spec, a, a["wt"], rows)
                if spec["bias"]:
                    bias = _read(
                        vf, a["bias"], [a["bcol"]], fn.const(ty.f32, 0.0)
                    )
                    vals = [_addf(v, bias) for v in vals]
            for row, v in zip(rows, vals):
                if spec.get("residual"):
                    f0 = fn.const(ty.f32, 0.0)
                    v = _addf(_read(vf, a["res"], [row, a["ocol"]], f0), v)
                vector.StoreOp(v, a["out"], [row, a["ocol"]])
            scf.YieldOp([])
        func.ReturnOp([])


def _q8_group(fn, ty, xv):
    """A group of G activations to int8 (absmax / 127): (values, scale)."""
    vg = _vec(G, ty.f32)
    f0 = fn.const(ty.f32, 0.0)
    mx = _reduce(ty.f32, "maximumf", math.AbsFOp(xv).result)
    c127 = fn.const(ty.f32, 127.0)
    nonzero = arith.CmpFOp(arith.CmpFPredicate.OGT, mx, f0).result
    inv = arith.SelectOp(nonzero, _divf(c127, mx), f0).result
    xr = math.RoundEvenOp(_mulf(xv, _bcast(vg, inv))).result
    xr = arith.MinimumFOp(xr, fn.const(vg, 127.0)).result
    xr = arith.MaximumFOp(xr, fn.const(vg, -127.0)).result
    xi = arith.FPToSIOp(_vec(G, ty.i8), xr).result
    return xi, _divf(mx, c127)


def _ksplit(spec) -> int:
    """Parts of K of a decode plain kernel with fewer tiles than threads.
    Also split long tiles when there are only a few tiles per thread."""
    few_rows = spec["m"] in (1, 2, 3) or spec.get("few")
    if not few_rows or spec["kind"] != "plain" or spec.get("ime"):
        return 1
    tiles, threads = spec["ns"][0] // NB, spec["threads"]
    if tiles >= threads:
        # long tiles (k 4096: 288 KiB each), two per thread: in halves,
        # if the groups halve
        if (
            spec["k"] >= 4096
            and tiles < 4 * threads
            and (spec["k"] // G) % 2 == 0
        ):
            return 2
        return 1
    ks = threads // tiles
    while (spec["k"] // G) % ks:
        ks -= 1
    return ks


def _tiles_ksplit(fn, ty, spec, a, xq, xs, y, ks):
    """The tiles of a one-row plain kernel, each split into ks parts of K
    over the threads: the parts' sums into a scratch row each, then added
    up serially (with the bias and the fused residual, as _tile_fn)."""
    n, groups = spec["ns"][0], spec["k"] // G
    assert groups % ks == 0, (groups, ks)
    nt, gpp = n // NB, groups // ks
    vf = _vec(NB, ty.f32)
    f0 = fn.const(ty.f32, 0.0)
    part = _alloc(_memref([ks, n], ty.f32))
    body, (it,) = _parallel(fn, [fn.idx(nt * ks)])
    with ir.InsertionPoint(body):
        t = _divui(it, fn.idx(ks))
        p = arith.RemUIOp(it, fn.idx(ks)).result
        g_lo = _muli(p, fn.idx(gpp))
        (v,) = _accumulate(
            fn,
            ty,
            spec,
            a | {"xq": xq, "xs": xs},
            t,
            [fn.idx(0)],
            g_lo,
            _addi(g_lo, fn.idx(gpp)),
        )
        vector.StoreOp(v, part, [p, _muli(t, fn.idx(NB))])
        scf.ReduceOp([], 0)
    for t in range(nt):
        col = fn.idx(t * NB)
        v = vector.LoadOp(vf, part, [fn.idx(0), col]).result
        for p in range(1, ks):
            v = _addf(v, vector.LoadOp(vf, part, [fn.idx(p), col]).result)
        if spec["bias"]:
            v = _addf(v, _read(vf, a["bias"], [col], f0))
        if spec.get("residual"):
            v = _addf(_read(vf, a["res"], [fn.idx(0), col], f0), v)
        vector.StoreOp(v, y, [fn.idx(0), col])
    memref.DeallocOp(part)


def _store_ksplit_tile(fn, ty, spec, a, y, part, ks, rows, col, f0):
    """Sum a tile's scratch values in the same K-slice order for every row."""
    vf = _vec(NB, ty.f32)
    for r in rows:
        at = [col] if spec["m"] == 1 else [r, col]
        v = vector.LoadOp(vf, part, [fn.idx(0), *at]).result
        for p in range(1, ks):
            v = _addf(v, vector.LoadOp(vf, part, [fn.idx(p), *at]).result)
        if spec["bias"]:
            v = _addf(v, _read(vf, a["bias"], [col], f0))
        if spec.get("residual"):
            v = _addf(_read(vf, a["res"], [r, col], f0), v)
        vector.StoreOp(v, y, [r, col])


def _ksplit_part_fn(ty, spec):
    """Accumulate one slice into its tile view, separate from scheduling."""
    m, n = spec["m"], spec["ns"][0]
    out_type = _memref([m, NB], ty.f32, [n, 1])
    args = [ty.bytes, *_act_types(ty, spec), *([ty.index] * 3), out_type]
    fn = _Fn(f"{spec['name']}__part", args, [], public=False)
    fn.op.attributes["no_inline"] = ir.UnitAttr.get()
    w, xq, xs, tile, g_lo, g_hi, out = fn.args
    with ir.InsertionPoint(fn.entry):
        rows = [fn.idx(r) for r in range(m)]
        values = _accumulate(
            fn, ty, spec, {"w": w, "xq": xq, "xs": xs}, tile, rows, g_lo, g_hi
        )
        for row, value in zip(rows, values):
            vector.StoreOp(value, out, [row, fn.idx(0)])
        func.ReturnOp([])


def _tiles_ksplit_few(fn, ty, spec, a, xq, xs, y, ks):
    """Keep all parts of a tile local when there are enough tiles to fill
    the pool; otherwise spread each tile's individual K slices."""
    m, n, groups = spec["m"], spec["ns"][0], spec["k"] // G
    nt, groups_per_part = n // NB, groups // ks
    assert groups % ks == 0
    f0 = fn.const(ty.f32, 0.0)
    part = _alloc(_memref([ks, m, n], ty.f32))
    part_type = _memref([m, NB], ty.f32, [n, 1])
    dynamic = ir.ShapedType.get_dynamic_size()
    rows = [fn.idx(r) for r in range(m)]

    def accumulate(tile, slice_no, col):
        dst = memref.SubViewOp(
            part_type,
            part,
            [slice_no, col],
            [],
            [],
            [dynamic, 0, dynamic],
            [1, m, NB],
            [1, 1, 1],
        ).result
        span = fn.idx(groups_per_part)
        lo = _muli(slice_no, span)
        func.CallOp(
            [],
            f"{spec['name']}__part",
            [a["w"], xq, xs, tile, lo, _addi(lo, span), dst],
        )

    if nt >= spec["threads"]:
        body, (tile,) = _parallel(fn, [fn.idx(nt)])
        with ir.InsertionPoint(body):
            col = _muli(tile, fn.idx(NB))
            for p in range(ks):
                accumulate(tile, fn.idx(p), col)
            _store_ksplit_tile(fn, ty, spec, a, y, part, ks, rows, col, f0)
            scf.ReduceOp([], 0)
    else:
        body, (item,) = _parallel(fn, [fn.idx(nt * ks)])
        with ir.InsertionPoint(body):
            tile = _divui(item, fn.idx(ks))
            p = arith.RemUIOp(item, fn.idx(ks)).result
            accumulate(tile, p, _muli(tile, fn.idx(NB)))
            scf.ReduceOp([], 0)
        for tile in range(nt):
            col = fn.idx(tile * NB)
            _store_ksplit_tile(fn, ty, spec, a, y, part, ks, rows, col, f0)
    memref.DeallocOp(part)


def _matmul_fn(ty, spec):
    """One matmul kernel: quantize x (with the fused RMSNorm), then the
    tiles on all threads."""
    m, k, ns, kind = spec["m"], spec["k"], spec["ns"], spec["kind"]
    assert k % G == 0 and all(n % NB == 0 for n in ns), spec
    groups, threads = k // G, spec["threads"]
    norm = spec.get("norm_eps") is not None
    names = (
        ["x", "w"]
        + (["bias"] if spec["bias"] else [])
        + (["nw"] if norm else [])
        + (["res"] if spec.get("residual") else [])
    )
    types = {
        "x": ty.mat,
        "w": ty.bytes,
        "bias": ty.row,
        "nw": ty.row,
        "res": ty.mat,
    }
    outs = [_memref([m, n], ty.f32) for n in ns]
    fn = _Fn(spec["name"], [types[n] for n in names], outs)
    a = dict(zip(names, fn.args))
    vg = _vec(G, ty.f32)
    f0 = fn.const(ty.f32, 0.0)
    with ir.InsertionPoint(fn.entry):
        ys = [_alloc(t) for t in outs]
    # "prefill_logits": nothing while the session does not need the logits
    # (the outputs are then left unwritten)
    body_ip = ir.InsertionPoint(fn.entry)
    if spec.get("prefill_logits"):
        with ir.InsertionPoint(fn.entry):
            flag = llvm.LoadOp(
                ty.i32,
                llvm.AddressOfOp(_llvm_ptr(), PREFILL_LOGITS_FLAG).result,
            ).result
            needed = arith.CmpIOp(
                arith.CmpIPredicate.ne, flag, fn.const(ty.i32, 0)
            ).result
            cond = scf.IfOp(needed)
        body_ip = ir.InsertionPoint(cond.then_block)
    with body_ip:
        xq_t, xs_t = _act_types(ty, spec)
        xq, xs = _alloc(xq_t), _alloc(xs_t)

        def run_direct(a, ys, m):
            """ime_direct: quantize the m rows (run_rows' quantization,
            every row block's), then the (row block, tile) items."""
            run_rows(a, ys, m, tiles_too=False)
            tw = _tile_width(spec)
            tiles = ns[0] // tw if kind == "glu" else sum(ns) // tw
            blocks = m // IME_ROWS
            body, (slot,) = _parallel(fn, [fn.idx(threads)])
            with ir.InsertionPoint(body):
                total, nthreads = fn.idx(blocks * tiles), fn.idx(threads)
                lo = _divui(_muli(slot, total), nthreads)
                hi = _divui(_muli(_addi(slot, fn.idx(1)), total), nthreads)
                il = scf.ForOp(lo, hi, fn.idx(1))
                with ir.InsertionPoint(il.body):
                    it = il.induction_variable
                    b = _divui(it, fn.idx(tiles))
                    t = arith.RemUIOp(it, fn.idx(tiles)).result
                    row0 = _muli(b, fn.idx(IME_ROWS))
                    col = _muli(t, fn.idx(tw))
                    dsts = [
                        memref.CastOp(
                            ty.mat, _row_block(y, row0, IME_ROWS, n)
                        ).result
                        for y, n in zip(ys, ns)
                    ]
                    dst = dsts[-1]
                    dcol = _subi(col, fn.idx(sum(ns[:-1])))
                    for i in range(len(ns) - 2, -1, -1):
                        inside = arith.CmpIOp(
                            arith.CmpIPredicate.ult,
                            t,
                            fn.idx(sum(ns[: i + 1]) // tw),
                        ).result
                        dst = arith.SelectOp(inside, dsts[i], dst).result
                        dcol = arith.SelectOp(
                            inside, _subi(col, fn.idx(sum(ns[:i]))), dcol
                        ).result
                    args = [a["w"], xq, xs, t, dst, dcol]
                    if kind == "glu":
                        args.append(dst)
                    if spec["bias"]:
                        args += [a["bias"], col]
                    args.append(b)
                    func.CallOp([], f"{spec['name']}__tile", args)
                    scf.YieldOp([])
                scf.ReduceOp([], 0)

        def run_rows(a, ys, m, tiles_too=True):
            """Quantize the m rows of a["x"] and run the tiles into ys."""

            # quantize x: one row serially (a parallel region costs more),
            # but a long row without a fused norm (K >= 4096: 128 groups and
            # more) in slices of its groups over the threads
            split = m == 1 and not norm and groups >= 128
            g_lo, g_hi = fn.idx(0), fn.idx(groups)
            if split:
                body, (sl,) = _parallel(fn, [fn.idx(threads)])
                r = fn.idx(0)
            elif m == 1:
                rloop = scf.ForOp(fn.idx(0), fn.idx(1), fn.idx(1))
                body, r = rloop.body, rloop.induction_variable
            else:
                body, (r,) = _parallel(fn, [fn.idx(m)])
            with ir.InsertionPoint(body):
                if split:
                    nt = fn.idx(threads)
                    g_lo = _divui(_muli(sl, fn.idx(groups)), nt)
                    g_hi = _divui(
                        _muli(_addi(sl, fn.idx(1)), fn.idx(groups)), nt
                    )
                if norm:
                    ss = scf.ForOp(
                        fn.idx(0),
                        fn.idx(groups),
                        fn.idx(1),
                        [fn.const(vg, 0.0)],
                    )
                    with ir.InsertionPoint(ss.body):
                        kk = _muli(ss.induction_variable, fn.idx(G))
                        xv = _read(vg, a["x"], [r, kk], f0)
                        scf.YieldOp([_fma(xv, xv, ss.inner_iter_args[0])])
                    total = _reduce(ty.f32, "add", ss.results[0], reassoc=True)
                    mean = _divf(total, fn.const(ty.f32, float(k)))
                    rinv = math.RsqrtOp(
                        _addf(mean, fn.const(ty.f32, spec["norm_eps"]))
                    ).result
                    rinv = _bcast(vg, rinv)
                gl = scf.ForOp(g_lo, g_hi, fn.idx(1))
                with ir.InsertionPoint(gl.body):
                    g = gl.induction_variable
                    kk = _muli(g, fn.idx(G))
                    xv = _read(vg, a["x"], [r, kk], f0)
                    if norm:
                        xv = _mulf(
                            _mulf(xv, rinv), _read(vg, a["nw"], [kk], f0)
                        )
                    xi, scale = _q8_group(fn, ty, xv)
                    if spec.get("ime"):
                        if spec.get("ime_direct"):
                            # row r of the chunk: block r / IME_ROWS
                            g = _addi(
                                g,
                                _muli(
                                    _divui(r, fn.idx(IME_ROWS)), fn.idx(groups)
                                ),
                            )
                            rb = _divui(
                                arith.RemUIOp(r, fn.idx(IME_ROWS)).result,
                                fn.idx(8),
                            )
                        else:
                            rb = _divui(r, fn.idx(8))
                        at = _muli(
                            arith.RemUIOp(r, fn.idx(8)).result, fn.idx(16)
                        )
                        for half in (0, 1):
                            part = vector.ExtractStridedSliceOp(
                                _vec(16, ty.i8), xi, [16 * half], [16], [1]
                            ).result
                            vector.StoreOp(
                                part, xq, [g, rb, _addi(at, fn.idx(128 * half))]
                            )
                        sh = arith.TruncFOp(ty.f16, scale).result
                        vector.StoreOp(
                            _bcast(_vec(8, ty.f16), sh),
                            xs,
                            [
                                g,
                                rb,
                                _muli(
                                    arith.RemUIOp(r, fn.idx(8)).result,
                                    fn.idx(8),
                                ),
                            ],
                        )
                    else:
                        vector.StoreOp(xi, xq, [r, kk])
                        memref.StoreOp(scale, xs, [r, g])
                    scf.YieldOp([])
                if m == 1 and not split:
                    scf.YieldOp([])
                else:
                    scf.ReduceOp([], 0)

            if not tiles_too:
                return
            # the tiles on all threads: thread i gets tiles
            # [tiles * i / threads, tiles * (i + 1) / threads); IME tiles in
            # passes over K, each after a copy of its activations into the TCM
            tw = _tile_width(spec)
            tiles = ns[0] // tw if kind == "glu" else sum(ns) // tw
            ks = _ksplit(spec)
            # one row of many tiles: on DECODE_BW_THREADS threads
            tthreads = threads
            if m == 1 and ks == 1 and tiles >= 16:
                tthreads = min(threads, DECODE_BW_THREADS)
            if ks > 1:
                if 2 <= m <= 4:
                    _tiles_ksplit_few(fn, ty, spec, a, xq, xs, ys[0], ks)
                else:
                    _tiles_ksplit(fn, ty, spec, a, xq, xs, ys[0], ks)
                passes = []
            elif spec.get("ime"):
                gp = _ime_pass_groups(groups)
                passes = [p * gp for p in range(groups // gp)]
            else:
                passes = [None]
            for g0 in passes:
                if g0 is not None:
                    _ime_stage(fn, ty, xq, xs, g0, gp)
                _tiles(fn, ty, spec, a, xq, xs, ys, tw, tiles, tthreads, g0)

        rows = spec["m"]
        if spec.get("ime_direct"):
            run_direct(a, ys, rows)
        elif spec.get("ime") and rows > IME_ROWS:
            # IME tiles of IME_ROWS rows: the chunk in blocks of IME_ROWS
            # rows, each quantized and run as one IME call
            bl = scf.ForOp(fn.idx(0), fn.idx(rows // IME_ROWS), fn.idx(1))
            with ir.InsertionPoint(bl.body):
                row0 = _muli(bl.induction_variable, fn.idx(IME_ROWS))
                ab = dict(a, x=_row_block(a["x"], row0, IME_ROWS, k))
                yb = [_row_block(y, row0, IME_ROWS, n) for y, n in zip(ys, ns)]
                run_rows(ab, yb, IME_ROWS)
                scf.YieldOp([])
        else:
            run_rows(a, ys, rows)
        memref.DeallocOp(xs)
        memref.DeallocOp(xq)
        if spec.get("prefill_logits"):
            scf.YieldOp([])
    with ir.InsertionPoint(fn.entry):
        func.ReturnOp(ys)


# The lm_head of a prefill chunk (spec["prefill_logits"]) computes the
# chunk's logits only while this flag is non-zero (the default). A chunked
# prefill session clears it with buddy_set_prefill_logits for the calls
# whose logits it does not use: all but the last (gen_session.py).
PREFILL_LOGITS_FLAG = "buddy_prefill_logits"
PREFILL_LOGITS_SET_FN = "buddy_set_prefill_logits"


def _prefill_logits_flag(ty):
    """The flag of the prefill lm_head kernels and its setter,
    buddy_set_prefill_logits(int32_t)."""
    llvm.GlobalOp(
        ty.i32,
        PREFILL_LOGITS_FLAG,
        ir.Attribute.parse("#llvm.linkage<internal>"),
        value=ir.IntegerAttr.get(ty.i32, 1),
    )
    fn = _Fn(PREFILL_LOGITS_SET_FN, [ty.i32], [])
    with ir.InsertionPoint(fn.entry):
        addr = llvm.AddressOfOp(_llvm_ptr(), PREFILL_LOGITS_FLAG).result
        llvm.StoreOp(fn.args[0], addr)
        func.ReturnOp([])


def _tile_output(fn, ty, ns, ys, tile, width):
    """The destination and local column of a tile in concatenated outputs."""
    col = _muli(tile, fn.idx(width))
    dsts = [memref.CastOp(ty.mat, y).result for y in ys]
    dst = dsts[-1]
    dcol = _subi(col, fn.idx(sum(ns[:-1])))
    for i in range(len(ns) - 2, -1, -1):
        inside = arith.CmpIOp(
            arith.CmpIPredicate.ult, tile, fn.idx(sum(ns[: i + 1]) // width)
        ).result
        dst = arith.SelectOp(inside, dsts[i], dst).result
        dcol = arith.SelectOp(
            inside, _subi(col, fn.idx(sum(ns[:i]))), dcol
        ).result
    return dst, dcol, col


def _tiles(fn, ty, spec, a, xq, xs, ys, tw, tiles, threads, g0):
    """The parallel loop of the tiles of _matmul_fn (IME: of the pass from
    group g0 on)."""
    ns, kind = spec["ns"], spec["kind"]
    body, (slot,) = _parallel(fn, [fn.idx(threads)])
    with ir.InsertionPoint(body):
        ntiles, nthreads = fn.idx(tiles), fn.idx(threads)
        lo = _divui(_muli(slot, ntiles), nthreads)
        hi = _divui(_muli(_addi(slot, fn.idx(1)), ntiles), nthreads)
        tl = scf.ForOp(lo, hi, fn.idx(1))
        with ir.InsertionPoint(tl.body):
            t = tl.induction_variable
            dst, dcol, col = _tile_output(fn, ty, ns, ys, t, tw)
            args = [a["w"], xq, xs, t, dst, dcol]
            if kind == "glu":
                args.append(dst)
            if spec["bias"]:
                args += [a["bias"], col]
            if spec.get("residual"):
                args.append(a["res"])
            if g0 is not None:
                args.append(fn.idx(g0))
            func.CallOp([], f"{spec['name']}__tile", args)
            scf.YieldOp([])
        scf.ReduceOp([], 0)


def bf16_bytes(w: numpy.ndarray) -> numpy.ndarray:
    """The bf16 values of f32 `w`, rounded to nearest even as torch's
    .to(torch.bfloat16) (NaN as the quiet NaN 0x7fc0: rounding its bits
    could carry into the sign), as the bytes of a u16 array, int8."""
    w = numpy.ascontiguousarray(w, numpy.float32).reshape(-1)
    bits = w.view(numpy.uint32).astype(numpy.uint64)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    bits = numpy.where(numpy.isnan(w), 0x7FC0, bits)
    return bits.astype("<u2").view(numpy.int8)


def moe_spec(
    m,
    k,
    inter,
    experts,
    topk,
    threads,
    shared=False,
    ime=False,
    few=False,
) -> dict:
    """A MoE block (buddy::moe_experts, frontend moe.py, with its routing):
    m rows of k, `topk` of `experts` experts each, of intermediate size
    `inter`. With `shared` (buddy::moe_experts_shared), also a gated shared
    expert of the same intermediate size: expert number `experts` of the
    packed weights, in one more slot of every row (_moe_slots). With `ime`,
    on the matrix engine (_moe_ime, pack_moe_ime weights). The opt-in `few`
    path uses one activation block shared by all experts for 2 to 8 rows."""
    if few:
        assert 2 <= m <= 8, m
    spec = {
        "name": f"k3_moe_m{m}_k{k}_i{inter}_e{experts}_t{topk}"
        + ("_s" if shared else "")
        + ("_ime" if ime else ""),
        "ime": ime,
        "kind": "moe",
        "m": m,
        "k": k,
        "inter": inter,
        "experts": experts,
        "topk": topk,
        "shared": shared,
        "threads": threads,
        "bias": False,
    }
    if few:
        spec["few"] = True
        spec["name"] += "_few"
    return spec


def _moe_slots(spec) -> int:
    """The experts each row runs: its topk, and the shared expert."""
    return spec["topk"] + int(bool(spec.get("shared")))


def _moe_packed_experts(spec) -> int:
    """The experts of the packed weights: the routed ones, and the shared
    one after them."""
    return spec["experts"] + int(bool(spec.get("shared")))


def pack_moe(gate_up: numpy.ndarray, down: numpy.ndarray):
    """The int4 weights of all the experts of a MoE block, from the HF
    parameters gate_up [E, 2I, H] and down [E, H, I], the experts one after
    the other: expert e's gate / up (its [H, I] gate and up: pack_glu tiles)
    and its down ([I, H]: pack_q4 tiles)."""
    inter = down.shape[2]
    gu = [pack_glu(g[:inter].T, g[inter:].T) for g in gate_up]
    dn = [pack_q4(d.T) for d in down]
    return numpy.concatenate(gu), numpy.concatenate(dn)


def _moe_fn(ty, spec):
    """A MoE block for m rows, routing included (_moe_route):
      y[r] = sum_j w[r, j] down_e(silu(gate_e x[r]) * up_e x[r]),
             e = idx[r, j]
    x is quantized to int8 per group (as for the matmuls). One row
    (decode): the gate / up tiles of every (slot j, tile) are spread over
    the threads into h [topk, inter]; h is quantized; then every output
    tile sums its topk down tiles, scaled by their weights.

    Several rows (prefill): the (row, slot) pairs are grouped by expert
    (_moe_groups), and the work items are (expert, tile): an expert's
    weight tile is unpacked once for MOE_MB of its rows at a time (as the
    matmul tiles share theirs between PREFILL_MB rows), which reads each
    selected expert's weights once per call instead of once per row. The
    down tiles write z [m * topk, k] per (row, slot); the last loop sums
    the topk rows of z of each row, scaled by their weights."""
    m, k, inter, kk = spec["m"], spec["k"], spec["inter"], _moe_slots(spec)
    # the vector kernel's tiles are NB columns of h; _moe_ime's gate / up
    # items 64 (its own assertion)
    inter_tile = 64 if spec.get("ime") else NB
    assert k % G == 0 and k % NB == 0 and inter % inter_tile == 0, spec
    threads = spec["threads"]
    ti, th = inter // NB, k // NB  # tiles of gate (and up) / of down
    out = _memref([m, k], ty.f32)
    fn = _Fn(spec["name"], _moe_arg_types(ty, spec), [out])
    x, wr, wgu, wd = fn.args[:4]
    vg, vf = _vec(G, ty.f32), _vec(NB, ty.f32)
    f0 = fn.const(ty.f32, 0.0)
    hrows = m * kk

    def quantize(src, rows, cols, q, s):
        if rows == 1:
            rl = scf.ForOp(fn.idx(0), fn.idx(1), fn.idx(1))
            body, r = rl.body, rl.induction_variable
        else:
            body, (r,) = _parallel(fn, [fn.idx(rows)])
        with ir.InsertionPoint(body):
            gl = scf.ForOp(fn.idx(0), fn.idx(cols // G), fn.idx(1))
            with ir.InsertionPoint(gl.body):
                g = gl.induction_variable
                kc = _muli(g, fn.idx(G))
                xi, scale = _q8_group(fn, ty, _read(vg, src, [r, kc], f0))
                vector.StoreOp(xi, q, [r, kc])
                memref.StoreOp(scale, s, [r, g])
                scf.YieldOp([])
            if rows == 1:
                scf.YieldOp([])
            else:
                scf.ReduceOp([], 0)

    def items(n, body_fn):
        """body_fn(item) for items [0, n) (an int or an index value) spread
        over the threads in equal contiguous ranges."""
        body, (slot,) = _parallel(fn, [fn.idx(threads)])
        with ir.InsertionPoint(body):
            total = fn.idx(n) if isinstance(n, int) else n
            nthreads = fn.idx(threads)
            lo = _divui(_muli(slot, total), nthreads)
            hi = _divui(_muli(_addi(slot, fn.idx(1)), total), nthreads)
            il = scf.ForOp(lo, hi, fn.idx(1))
            with ir.InsertionPoint(il.body):
                body_fn(il.induction_variable)
                scf.YieldOp([])
            scf.ReduceOp([], 0)

    def expert(r, j):
        return memref.LoadOp(idx, [r, j]).result

    with ir.InsertionPoint(fn.entry):
        y = _alloc(out)
        xn = _moe_norm(fn, ty, spec)
        x = xn if xn is not None else x
        idx = _alloc(_memref([m, kk], ty.index))
        wts = _alloc(_memref([m, kk], ty.f32))
        _moe_route(fn, ty, spec, x, wr, idx, wts)
        xq = _alloc(_memref([m, k], ty.i8))
        xs = _alloc(_memref([m, k // G], ty.f32))
        if spec.get("ime"):
            h = hq = hs = None  # _moe_ime's own buffers
        else:
            h = _alloc(_memref([hrows, inter], ty.f32))
            hq = _alloc(_memref([hrows, inter], ty.i8))
            hs = _alloc(_memref([hrows, inter // G], ty.f32))
        quantize(x, m, k, xq, xs)
        bufs = [idx, wts, xq, xs, h, hq, hs]
        if spec.get("ime"):
            _moe_ime(fn, ty, spec, bufs, wgu, wd, y)
        elif m == 1:
            _moe_decode(fn, ty, spec, items, quantize, expert, wgu, wd, bufs, y)
        else:
            _moe_prefill(fn, ty, spec, items, quantize, wgu, wd, bufs, y)
        # in the reverse order of the allocations: the arena gives the
        # memory back (runtime/arena/BuddyArena.c)
        for buf in reversed([xn] + bufs):
            if buf is not None:
                memref.DeallocOp(buf)
        func.ReturnOp([y])


def _moe_arg_types(ty, spec):
    """x, the f32 router (with spec["router_bf16"]: its bf16 values, the
    bytes of [k, experts] u16), the gate / up and the down weights; with
    spec["shared"], the f32 gate weight [k] of the shared expert; with
    spec["norm_eps"] (k3_w4_rewrite fuse_rmsnorm), the RMSNorm weight of x
    too; with spec["residual"] (fuse_residual), the rows added to y."""
    shared = [ty.row] if spec.get("shared") else []
    norm = [ty.row] if spec.get("norm_eps") is not None else []
    res = [ty.mat] if spec.get("residual") else []
    router = ty.bytes if spec.get("router_bf16") else ty.mat
    return [ty.mat, router, ty.bytes, ty.bytes] + shared + norm + res


def _moe_norm(fn, ty, spec):
    """With spec["norm_eps"]: x (argument 0) normalized by the RMSNorm of
    the weight after the expert weights (_moe_arg_types) into a new [m, k]
    buffer, computed as the matmul
    kernels' fused RMSNorm (_matmul_rows); one row serially, several rows
    one per work item. Else None."""
    eps = spec.get("norm_eps")
    if eps is None:
        return None
    m, k = spec["m"], spec["k"]
    x, nw = fn.args[0], fn.args[4 + int(bool(spec.get("shared")))]
    vg = _vec(G, ty.f32)
    f0 = fn.const(ty.f32, 0.0)
    xn = _alloc(_memref([m, k], ty.f32))
    if m == 1:
        rl = scf.ForOp(fn.idx(0), fn.idx(1), fn.idx(1))
        body, r = rl.body, rl.induction_variable
    else:
        body, (r,) = _parallel(fn, [fn.idx(m)])
    with ir.InsertionPoint(body):
        ss = scf.ForOp(
            fn.idx(0), fn.idx(k // G), fn.idx(1), [fn.const(vg, 0.0)]
        )
        with ir.InsertionPoint(ss.body):
            xv = _read(vg, x, [r, _muli(ss.induction_variable, fn.idx(G))], f0)
            scf.YieldOp([_fma(xv, xv, ss.inner_iter_args[0])])
        total = _reduce(ty.f32, "add", ss.results[0], reassoc=True)
        mean = _divf(total, fn.const(ty.f32, float(k)))
        rinv = math.RsqrtOp(_addf(mean, fn.const(ty.f32, eps))).result
        rinv = _bcast(vg, rinv)
        gl = scf.ForOp(fn.idx(0), fn.idx(k // G), fn.idx(1))
        with ir.InsertionPoint(gl.body):
            kc = _muli(gl.induction_variable, fn.idx(G))
            xv = _read(vg, x, [r, kc], f0)
            xv = _mulf(_mulf(xv, rinv), _read(vg, nw, [kc], f0))
            vector.StoreOp(xv, xn, [r, kc])
            scf.YieldOp([])
        if m == 1:
            scf.YieldOp([])
        else:
            scf.ReduceOp([], 0)
    return xn


def _moe_route(fn, ty, spec, x, wr, idx, wts):
    """The routing of each row r, in f32 as HF Qwen3-MoE computes it:
    logits = x[r] Wr ([k, experts]), p = softmax(logits), the topk largest
    p in idx[r] (among equal ones the lowest expert index first; torch.topk
    does not specify which), their p / sum of the topk in wts[r]. Several
    rows: one row per work item. One row (decode): the logits in slices of
    k over the threads (reading the f32 router, 1 MiB for
    Qwen3-VL-30B-A3B, on one core took a quarter of the decode MoE block),
    summed serially.

    With spec["shared"], also the slot topk of each row: the shared expert
    (number `experts`), weighted by sigmoid(x[r] . shared gate weight),
    the dot product computed with the logits."""
    m, k, ne, kk = spec["m"], spec["k"], spec["experts"], spec["topk"]
    # The number of routing partitions fixes the summation order. A few-row
    # kernel can use fewer expert workers while retaining decode's partitions.
    threads = spec.get("router_threads", spec["threads"])
    shared = bool(spec.get("shared"))
    wsg = fn.args[4] if shared else None
    ve = _vec(ne, ty.f32)
    f0 = fn.const(ty.f32, 0.0)

    def dot(rows, k0, k1):
        """Router logits and shared gate dot products for slices of x."""
        nrows = len(rows)
        init = [fn.const(ve, 0.0)] * nrows + ([f0] * nrows if shared else [])
        dl = scf.ForOp(k0, k1, fn.idx(1), init)
        with ir.InsertionPoint(dl.body):
            c = dl.induction_variable
            logits, gates = [], []
            for i, row in enumerate(rows):
                xs = memref.LoadOp(x, [row, c]).result
                if i == 0:
                    if spec.get("router_bf16"):
                        raw = vector.LoadOp(
                            _vec(2 * ne, ty.i8), wr, [_muli(c, fn.idx(2 * ne))]
                        ).result
                        bits = arith.ExtUIOp(
                            _vec(ne, ty.i32),
                            vector.BitCastOp(_vec(ne, ty.i16), raw).result,
                        ).result
                        wv = vector.BitCastOp(
                            ve,
                            arith.ShLIOp(
                                bits, fn.const(_vec(ne, ty.i32), 16)
                            ).result,
                        ).result
                    else:
                        wv = _read(ve, wr, [c, fn.idx(0)], f0)
                logits.append(_fma(_bcast(ve, xs), wv, dl.inner_iter_args[i]))
                if shared:
                    if i == 0:
                        ws = memref.LoadOp(wsg, [c]).result
                    gates.append(_fma(xs, ws, dl.inner_iter_args[nrows + i]))
            scf.YieldOp(logits + gates)
        return [
            (dl.results[i], dl.results[nrows + i] if shared else None)
            for i in range(nrows)
        ]

    def select(r, logits, sg):
        iota = _const_vec(ve, [float(i) for i in range(ne)])
        mx = _reduce(ty.f32, "maximumf", logits)
        e = _exp(fn, ty, _subf(logits, _bcast(ve, mx)), ne)
        p = _divf(e, _bcast(ve, _reduce(ty.f32, "add", e, reassoc=True)))
        vals = []
        for j in range(kk):
            v = _reduce(ty.f32, "maximumf", p)
            hit = arith.CmpFOp(arith.CmpFPredicate.OEQ, p, _bcast(ve, v)).result
            cand = arith.SelectOp(hit, iota, fn.const(ve, float(ne))).result
            i = _reduce(ty.f32, "minimumf", cand)
            memref.StoreOp(
                arith.IndexCastOp(
                    ty.index, arith.FPToSIOp(ty.i32, i).result
                ).result,
                idx,
                [r, fn.idx(j)],
            )
            vals.append(v)
            taken = arith.CmpFOp(
                arith.CmpFPredicate.OEQ, iota, _bcast(ve, i)
            ).result
            p = arith.SelectOp(taken, fn.const(ve, float("-inf")), p).result
        total = vals[0]
        for v in vals[1:]:
            total = _addf(total, v)
        for j, v in enumerate(vals):
            memref.StoreOp(_divf(v, total), wts, [r, fn.idx(j)])
        if shared:
            one = fn.const(ty.f32, 1.0)
            e = math.ExpOp(arith.NegFOp(sg).result).result
            memref.StoreOp(fn.idx(ne), idx, [r, fn.idx(kk)])
            memref.StoreOp(_divf(one, _addf(one, e)), wts, [r, fn.idx(kk)])

    if spec.get("few"):
        part = _alloc(_memref([threads, m, ne], ty.f32))
        psg = _alloc(_memref([threads, m], ty.f32)) if shared else None
        rows = [fn.idx(r) for r in range(m)]
        body, (t,) = _parallel(fn, [fn.idx(threads)])
        with ir.InsertionPoint(body):
            nt = fn.idx(threads)
            k0 = _divui(_muli(t, fn.idx(k)), nt)
            k1 = _divui(_muli(_addi(t, fn.idx(1)), fn.idx(k)), nt)
            for r, (lv, sv) in zip(rows, dot(rows, k0, k1)):
                vector.StoreOp(lv, part, [t, r, fn.idx(0)])
                if shared:
                    memref.StoreOp(sv, psg, [t, r])
            scf.ReduceOp([], 0)
        body, (r,) = _parallel(fn, [fn.idx(m)])
        with ir.InsertionPoint(body):
            logits = fn.const(ve, 0.0)
            sg = f0 if shared else None
            for i in range(threads):
                logits = _addf(
                    logits,
                    vector.LoadOp(ve, part, [fn.idx(i), r, fn.idx(0)]).result,
                )
                if shared:
                    sg = _addf(sg, memref.LoadOp(psg, [fn.idx(i), r]).result)
            select(r, logits, sg)
            scf.ReduceOp([], 0)
        if shared:
            memref.DeallocOp(psg)
        memref.DeallocOp(part)
        return

    if m > 1:
        body, (r,) = _parallel(fn, [fn.idx(m)])
        with ir.InsertionPoint(body):
            select(r, *dot([r], fn.idx(0), fn.idx(k))[0])
            scf.ReduceOp([], 0)
        return
    r0 = fn.idx(0)
    part = _alloc(_memref([threads, ne], ty.f32))
    psg = _alloc(_memref([threads], ty.f32)) if shared else None
    body, (t,) = _parallel(fn, [fn.idx(threads)])
    with ir.InsertionPoint(body):
        nt = fn.idx(threads)
        k0 = _divui(_muli(t, fn.idx(k)), nt)
        k1 = _divui(_muli(_addi(t, fn.idx(1)), fn.idx(k)), nt)
        ((lv, sv),) = dot([r0], k0, k1)
        vector.StoreOp(lv, part, [t, fn.idx(0)])
        if shared:
            memref.StoreOp(sv, psg, [t])
        scf.ReduceOp([], 0)
    logits = fn.const(ve, 0.0)
    sg = f0 if shared else None
    for i in range(threads):
        logits = _addf(
            logits, vector.LoadOp(ve, part, [fn.idx(i), fn.idx(0)]).result
        )
        if shared:
            sg = _addf(sg, memref.LoadOp(psg, [fn.idx(i)]).result)
    select(r0, logits, sg)
    if shared:
        memref.DeallocOp(psg)
    memref.DeallocOp(part)


def _moe_decode(fn, ty, spec, items, quantize, expert, wgu, wd, bufs, y):
    """_moe_fn for one row."""
    k, inter, kk = spec["k"], spec["inter"], _moe_slots(spec)
    ti, th = inter // NB, k // NB
    vf = _vec(NB, ty.f32)
    _, wts, xq, xs, h, hq, hs = bufs
    r = fn.idx(0)

    def gate_up(it):
        j = _divui(it, fn.idx(ti))
        t = arith.RemUIOp(it, fn.idx(ti)).result
        tg = _addi(_muli(expert(r, j), fn.idx(2 * ti)), _muli(t, fn.idx(2)))
        a = {"w": wgu, "xq": xq, "xs": xs}
        (g,) = _accumulate(fn, ty, {"k": k}, a, tg, [r])
        (u,) = _accumulate(fn, ty, {"k": k}, a, _addi(tg, fn.idx(1)), [r])
        vector.StoreOp(
            _silu_mul(fn, ty, g, u, NB), h, [j, _muli(t, fn.idx(NB))]
        )

    items(kk * ti, gate_up)
    quantize(h, kk, inter, hq, hs)

    def down(t):
        a = {"w": wd, "xq": hq, "xs": hs}
        jl = scf.ForOp(fn.idx(0), fn.idx(kk), fn.idx(1), [fn.const(vf, 0.0)])
        with ir.InsertionPoint(jl.body):
            j = jl.induction_variable
            wt = _addi(_muli(expert(r, j), fn.idx(th)), t)
            (v,) = _accumulate(fn, ty, {"k": inter}, a, wt, [j])
            wj = _bcast(vf, memref.LoadOp(wts, [r, j]).result)
            scf.YieldOp([_fma(v, wj, jl.inner_iter_args[0])])
        col = _muli(t, fn.idx(NB))
        val = jl.results[0]
        if spec.get("residual"):
            res = fn.args[-1]
            val = _addf(_read(vf, res, [r, col], fn.const(ty.f32, 0.0)), val)
        vector.StoreOp(val, y, [r, col])

    items(th, down)


# Prefill MoE: rows of one expert that share each unpacked weight vector.
MOE_MB = 4


def _moe_groups(fn, ty, spec, idx, mb=MOE_MB):
    """The (row, slot) pairs of the rows grouped by expert, serially: per
    expert e, cnt[e] pairs at lst[off[e] ...], each as row * topk + slot;
    and the blocks of mb pairs: nb[e] blocks from block fb[e] on, the
    expert of each block in be[], nblk blocks in all."""
    m, kk, ne = spec["m"], _moe_slots(spec), _moe_packed_experts(spec)
    cnt, off, nb, fb = (_alloc(_memref([ne], ty.index)) for _ in range(4))
    lst = _alloc(_memref([m * kk], ty.index))
    be = _alloc(_memref([_moe_max_blocks(spec, mb)], ty.index))
    c0, c1 = fn.idx(0), fn.idx(1)
    zl = scf.ForOp(c0, fn.idx(ne), c1)
    with ir.InsertionPoint(zl.body):
        memref.StoreOp(c0, cnt, [zl.induction_variable])
        scf.YieldOp([])

    def each_pair(body):
        pl = scf.ForOp(c0, fn.idx(m * kk), c1)
        with ir.InsertionPoint(pl.body):
            a = pl.induction_variable
            r = _divui(a, fn.idx(kk))
            j = arith.RemUIOp(a, fn.idx(kk)).result
            e = memref.LoadOp(idx, [r, j]).result
            body(a, e)
            scf.YieldOp([])

    def count(a, e):
        memref.StoreOp(_addi(memref.LoadOp(cnt, [e]).result, c1), cnt, [e])

    each_pair(count)
    # off / fb: exclusive prefix sums of the pairs / blocks; cnt is reset
    # and counts again while the pairs are placed
    sl = scf.ForOp(c0, fn.idx(ne), c1, [c0, c0])
    with ir.InsertionPoint(sl.body):
        e = sl.induction_variable
        po, bo = sl.inner_iter_args
        n = memref.LoadOp(cnt, [e]).result
        nbe = _divui(_addi(n, fn.idx(mb - 1)), fn.idx(mb))
        memref.StoreOp(po, off, [e])
        memref.StoreOp(bo, fb, [e])
        memref.StoreOp(nbe, nb, [e])
        memref.StoreOp(c0, cnt, [e])
        bl = scf.ForOp(c0, nbe, c1)
        with ir.InsertionPoint(bl.body):
            memref.StoreOp(e, be, [_addi(bo, bl.induction_variable)])
            scf.YieldOp([])
        scf.YieldOp([_addi(po, n), _addi(bo, nbe)])
    nblk = sl.results[1]

    def place(a, e):
        n = memref.LoadOp(cnt, [e]).result
        memref.StoreOp(a, lst, [_addi(memref.LoadOp(off, [e]).result, n)])
        memref.StoreOp(_addi(n, c1), cnt, [e])

    each_pair(place)
    return {
        "cnt": cnt,
        "off": off,
        "lst": lst,
        "nb": nb,
        "fb": fb,
        "be": be,
        "nblk": nblk,
        "bufs": [cnt, off, nb, fb, lst, be],
    }


def _moe_max_blocks(spec, mb):
    """The most blocks of mb pairs the pairs of a call can make: every
    expert but the full blocks' one partial block."""
    pairs = spec["m"] * _moe_slots(spec)
    return min(pairs, pairs // mb + _moe_packed_experts(spec))


def _moe_unit(fn, ty, grp, tiles, u, body):
    """Work unit u of `tiles` weight tiles per expert: one tile of one
    expert for one block of MOE_MB of its pairs. The units of an expert
    are contiguous, its tiles one after the other with all its blocks per
    tile (the tile stays in cache), and all units cost about the same, so
    that equal ranges of units balance the threads. Calls body(expert,
    tile, pairs) with the pairs of the block: the last block of an expert
    can have fewer, and gets code of its own for each count (a 64-row
    prefill gives an expert 4 rows on average: repeating a pair to fill the
    block computed a quarter more)."""
    nt = fn.idx(tiles)
    e = memref.LoadOp(grp["be"], [_divui(u, nt)]).result
    nbe = memref.LoadOp(grp["nb"], [e]).result
    local = _subi(u, _muli(memref.LoadOp(grp["fb"], [e]).result, nt))
    t = _divui(local, nbe)
    b0 = _muli(arith.RemUIOp(local, nbe).result, fn.idx(MOE_MB))
    base = _addi(memref.LoadOp(grp["off"], [e]).result, b0)
    left = _subi(memref.LoadOp(grp["cnt"], [e]).result, b0)

    def block(n):
        pairs = [
            memref.LoadOp(grp["lst"], [_addi(base, fn.idx(i))]).result
            for i in range(n)
        ]
        body(e, t, pairs)

    def dispatch(n):
        """block(n) if `left` >= n, else the smaller blocks."""
        if n == 1:
            block(1)
            return
        full = arith.CmpIOp(arith.CmpIPredicate.uge, left, fn.idx(n)).result
        branch = scf.IfOp(full, has_else=True)
        with ir.InsertionPoint(branch.then_block):
            block(n)
            scf.YieldOp([])
        with ir.InsertionPoint(branch.else_block):
            dispatch(n - 1)
            scf.YieldOp([])

    dispatch(MOE_MB)


def _moe_prefill(fn, ty, spec, items, quantize, wgu, wd, bufs, y):
    """_moe_fn for several rows, grouped by expert."""
    m, k, inter, kk = spec["m"], spec["k"], spec["inter"], _moe_slots(spec)
    ti, th = inter // NB, k // NB
    vf = _vec(NB, ty.f32)
    idx, wts, xq, xs, h, hq, hs = bufs
    grp = _moe_groups(fn, ty, spec, idx)

    def gate_up(e, t, pairs):
        tg = _addi(_muli(e, fn.idx(2 * ti)), _muli(t, fn.idx(2)))
        rows = [_divui(p, fn.idx(kk)) for p in pairs]
        a = {"w": wgu, "xq": xq, "xs": xs}
        gs = _accumulate(fn, ty, {"k": k}, a, tg, rows)
        us = _accumulate(fn, ty, {"k": k}, a, _addi(tg, fn.idx(1)), rows)
        for p, g, u in zip(pairs, gs, us):
            vector.StoreOp(
                _silu_mul(fn, ty, g, u, NB), h, [p, _muli(t, fn.idx(NB))]
            )

    items(
        _muli(grp["nblk"], fn.idx(ti)),
        lambda u: _moe_unit(fn, ty, grp, ti, u, gate_up),
    )
    quantize(h, m * kk, inter, hq, hs)
    z = _alloc(_memref([m * kk, k], ty.f32))

    def down(e, t, pairs):
        wt = _addi(_muli(e, fn.idx(th)), t)
        a = {"w": wd, "xq": hq, "xs": hs}
        vs = _accumulate(fn, ty, {"k": inter}, a, wt, pairs)
        for p, v in zip(pairs, vs):
            vector.StoreOp(v, z, [p, _muli(t, fn.idx(NB))])

    items(
        _muli(grp["nblk"], fn.idx(th)),
        lambda u: _moe_unit(fn, ty, grp, th, u, down),
    )

    def combine(it):
        r = _divui(it, fn.idx(th))
        col = _muli(arith.RemUIOp(it, fn.idx(th)).result, fn.idx(NB))
        acc = fn.const(vf, 0.0)
        for j in range(kk):
            p = _addi(_muli(r, fn.idx(kk)), fn.idx(j))
            wj = _bcast(vf, memref.LoadOp(wts, [r, fn.idx(j)]).result)
            acc = _fma(vector.LoadOp(vf, z, [p, col]).result, wj, acc)
        vector.StoreOp(acc, y, [r, col])

    items(m * th, combine)
    for buf in reversed(grp["bufs"] + [z]):
        memref.DeallocOp(buf)


# ---------------------------------------------------------------------------
# MoE blocks on the matrix engine ("prefill_ime" with MoE blocks)
# ---------------------------------------------------------------------------
#
# The experts' weights in the IME layout (pack_moe_ime) for both graphs: the
# prefill computes each expert's rows on the matrix engine in blocks of 8
# (the rows of one smt.vmadot), the decode its one row the same way (the
# other 7 rows of the block zero), which still reads the weights at the
# memory's rate. The activations of a row block are gathered per group into
# MOE_AS bytes: A (the two 8 x 16 int8 operands, as IME_A_GROUP's row
# blocks) then S (the f16 scale of each row 8 times), loaded at once.

MOE_STEP_FN = "k3_moe_ime_step"
MOE_AS = 256 + 128  # A and S of one row block, per group
MOE_STEP_BLOCKS = 4  # IME column blocks (8 columns each) per step
MOE_TILE_BLOCKS = 16  # IME column blocks per work item
MOE_SUPER = 4  # row blocks of one expert per prefill work item


def _ime_step_tiles(packed: numpy.ndarray, k: int, n: int) -> numpy.ndarray:
    """pack_ime's [column block][group][IME_BLOCK] in tiles of
    MOE_STEP_BLOCKS column blocks: per tile, per group, the 128 int4 bytes
    of each block of the tile, then the 16 scale bytes of each. A step reads
    one contiguous range, a group's weights in two loads."""
    nsb = MOE_STEP_BLOCKS
    blocks = packed.reshape(n // 8 // nsb, nsb, k // G, IME_BLOCK)
    blocks = blocks.transpose(0, 2, 1, 3)  # tile, group, block, bytes
    out = numpy.concatenate(
        (
            blocks[..., :128].reshape(*blocks.shape[:2], nsb * 128),
            blocks[..., 128:].reshape(*blocks.shape[:2], nsb * 16),
        ),
        axis=2,
    )
    return numpy.ascontiguousarray(out).reshape(-1)


def pack_moe_ime(gate_up: numpy.ndarray, down: numpy.ndarray):
    """The int4 weights of all the experts of a MoE block in the IME layout,
    in step tiles (_ime_step_tiles), the experts one after the other: expert
    e's gate / up as one [H, 2I] matrix whose 8-column blocks alternate gate
    and up (block 2b: gate columns 8b .. 8b + 7, block 2b + 1: the same up
    columns), and its down [I, H]. Same bytes per weight as pack_moe."""
    inter = down.shape[2]
    gu, dn = [], []
    for g, d in zip(gate_up, down):
        gt, ut = g[:inter].T, g[inter:].T  # [H, I] each
        h = gt.shape[0]
        both = numpy.stack(
            (gt.reshape(h, inter // 8, 8), ut.reshape(h, inter // 8, 8)),
            axis=2,
        ).reshape(h, 2 * inter)
        gu.append(_ime_step_tiles(pack_ime(*quantize_q4(both)), h, 2 * inter))
        dn.append(_ime_step_tiles(pack_ime(*quantize_q4(d.T)), inter, h))
    return numpy.concatenate(gu), numpy.concatenate(dn)


def _moe_step_fn(ty, emulate=False):
    """k3_moe_ime_step(b, ng, gstride, as, acc, first, pf, vl): MOE_STEP_BLOCKS
    adjacent 8-column blocks of the IME layout (b: their tile of
    _ime_step_tiles in group 0, gstride bytes per group) times one block of
    8 rows (as:
    its group 0, MOE_AS bytes per group) over ng groups, into acc: per
    column block c, 64 f32 acc[64 c + 8 r + j'] (from 0 when `first` is
    non-zero, else added to). Per group: one load of A and S, one of the
    blocks' int4 values, one of their scales; per block c16 = (A0 . B0^T + A1 . B1^T) * ws (smt.vmadot.hp) and acc
    += c16 * xs, as k3_ime_hp_step does for one row block. With `emulate`,
    the same in scalar f32 arithmetic (the f16 products rounded as the IME
    does), without the IME (tests on a host). pf, when non-zero, is the
    next step's weights (as b), prefetched group by group: the prefill,
    whose row blocks reuse a tile from the cache, then reads the next tile
    while it computes. vl: the sums kept, -1 all of them, 8 the first row's
    (the decode's one row: the others are left undefined)."""
    i64, ptr = ty.i64, _llvm_ptr()
    nb = MOE_STEP_BLOCKS
    fn = _Fn(MOE_STEP_FN, [i64] * 8, [], public=False)
    b, ng, gstride, asp, o, first, pf, vl = fn.args
    with ir.InsertionPoint(fn.entry):
        bp, ap, op = (llvm.IntToPtrOp(ptr, v).result for v in (b, asp, o))
        n = arith.IndexCastOp(ty.index, ng).result
        is_first = arith.CmpIOp(
            arith.CmpIPredicate.ne, first, fn.const(i64, 0)
        ).result
        if emulate:
            _moe_step_emulated(fn, ty, bp, gstride, ap, op, n, is_first)
            func.ReturnOp([])
            return
        v8, v16i8, v32i8 = (_svec(w, ty.i8) for w in (8, 16, 32))
        v4h, v4f = _svec(4, ty.f16), _svec(4, ty.f32)
        ones16 = fn.const(_svec(16, ty.i1), 1)
        ones32 = fn.const(_svec(32, ty.i1), 1)
        four = fn.const(v8, 4)
        zero_h = fn.const(v4h, 0.0)

        def acc_ptr(c):
            return _gep(op, fn.const(i64, 256 * c))

        init = scf.IfOp(is_first, [v4f] * nb, has_else=True)
        with ir.InsertionPoint(init.then_block):
            scf.YieldOp([fn.const(v4f, 0.0)] * nb)
        with ir.InsertionPoint(init.else_block):
            scf.YieldOp(
                [
                    llvm.LoadOp(v4f, acc_ptr(c), alignment=4).result
                    for c in range(nb)
                ]
            )
        loop = scf.ForOp(fn.idx(0), n, fn.idx(1), list(init.results))
        with ir.InsertionPoint(loop.body):
            gi = arith.IndexCastOp(i64, loop.induction_variable).result
            bg = _gep(bp, _muli(gi, gstride))
            ag = _gep(ap, _muli(gi, fn.const(i64, MOE_AS)))
            aa = ir.Operation.create(
                "llvm.intr.vp.load",
                results=[v32i8],
                operands=[ag, ones32, fn.const(ty.i32, MOE_AS)],
            ).result
            a0 = vector.ScalableExtractOp(v8, aa, 0).result
            a1 = vector.ScalableExtractOp(v8, aa, 8).result
            xs16 = vector.BitCastOp(
                v4h, vector.ScalableExtractOp(v8, aa, 16).result
            ).result
            # the int4 bytes of the nb blocks; each block's scales (the
            # scales' operand of smt.vmadot.hp must be v0 / v1) loaded on
            # their own into it
            # pf (non-zero): the weights of the next step tile, group by group
            # into the cache while this one computes
            want = arith.CmpIOp(
                arith.CmpIPredicate.ne, pf, fn.const(i64, 0)
            ).result
            pfb = scf.IfOp(want)
            with ir.InsertionPoint(pfb.then_block):
                pg = _gep(llvm.IntToPtrOp(ptr, pf).result, _muli(gi, gstride))
                for line in range(0, nb * IME_BLOCK, 64):
                    llvm.Prefetch(
                        _gep(pg, fn.const(i64, line)), rw=0, hint=3, cache=1
                    )
                scf.YieldOp([])
            raws = llvm.LoadOp(_svec(8 * nb, ty.i8), bg, alignment=1).result
            scales = ir.Operation.create(
                "llvm.intr.vp.load",
                results=[v4h],
                operands=[
                    _gep(bg, fn.const(i64, 128 * nb)),
                    fn.const(_svec(4, ty.i1), 1),
                    fn.const(ty.i32, 8 * nb),
                ],
            ).result
            outs = []
            for c in range(nb):
                raw = vector.ScalableExtractOp(v8, raws, 8 * c).result
                wscale = scales
                if c:
                    wscale = llvm.CallIntrinsicOp(
                        v4h,
                        ir.StringAttr.get("llvm.riscv.vslidedown"),
                        [
                            llvm.UndefOp(v4h).result,
                            scales,
                            fn.const(i64, 8 * c),
                            fn.const(i64, 8),
                            fn.const(i64, 3),
                        ],
                        [],
                        [],
                    ).result
                lo = arith.ShRSIOp(arith.ShLIOp(raw, four).result, four).result
                hi = arith.ShRSIOp(raw, four).result
                p = _vmadot_hp(ty, zero_h, a0, lo, wscale)
                q = _vmadot_hp(ty, p, a1, hi, wscale)
                # acc += f32(q) * f32(xs): one widening fma (vfwmacc, dynamic
                # rounding, VLMAX, tail / mask agnostic)
                outs.append(
                    llvm.CallIntrinsicOp(
                        v4f,
                        ir.StringAttr.get("llvm.riscv.vfwmacc"),
                        [
                            loop.inner_iter_args[c],
                            xs16,
                            q,
                            fn.const(i64, 7),
                            vl,
                            fn.const(i64, 3),
                        ],
                        [],
                        [],
                    ).result
                )
                if c % 2 == 1 and c + 1 < nb:
                    # the next pair's scales after this pair's products
                    # (v0 / v1 hold one pair's): this pair's last products
                    # an operand of an empty barrier
                    llvm.InlineAsmOp(
                        None,
                        [q],
                        "",
                        "^vr,~{memory}",
                        has_side_effects=True,
                    )
            scf.YieldOp(outs)
        for c in range(nb):
            llvm.StoreOp(loop.results[c], acc_ptr(c), alignment=4)
        func.ReturnOp([])


def _moe_step_emulated(fn, ty, bp, gstride, ap, op, n, is_first):
    """The body of _moe_step_fn in scalar arithmetic."""
    i64 = ty.i64
    c0, c1, c8 = fn.idx(0), fn.idx(1), fn.idx(8)
    f0 = fn.const(ty.f32, 0.0)

    def i64_of(v):
        return arith.IndexCastOp(i64, v).result

    def byte(base, at):
        return llvm.LoadOp(ty.i8, _gep(base, at), alignment=1).result

    def f16_at(base, at):
        v = llvm.LoadOp(ty.f16, _gep(base, at), alignment=1).result
        return arith.ExtFOp(ty.f32, v).result

    def rnd16(v):
        return arith.ExtFOp(ty.f32, arith.TruncFOp(ty.f16, v).result).result

    four = fn.const(ty.i8, 4)
    bl = scf.ForOp(c0, fn.idx(MOE_STEP_BLOCKS), c1)
    with ir.InsertionPoint(bl.body):
        blk = i64_of(bl.induction_variable)
        rl = scf.ForOp(c0, c8, c1)
        with ir.InsertionPoint(rl.body):
            r = i64_of(rl.induction_variable)
            cl = scf.ForOp(c0, c8, c1)
            with ir.InsertionPoint(cl.body):
                c = i64_of(cl.induction_variable)
                lane = _addi(_muli(r, fn.const(i64, 8)), c)
                out_p = _gep(
                    op,
                    _muli(
                        _addi(_muli(blk, fn.const(i64, 64)), lane),
                        fn.const(i64, 4),
                    ),
                )
                start = arith.SelectOp(
                    is_first,
                    f0,
                    llvm.LoadOp(ty.f32, out_p, alignment=4).result,
                ).result
                gl = scf.ForOp(c0, n, c1, [start])
                with ir.InsertionPoint(gl.body):
                    g = i64_of(gl.induction_variable)
                    gb = _gep(bp, _muli(g, gstride))
                    bg = _gep(gb, _muli(blk, fn.const(i64, 128)))
                    ag = _gep(ap, _muli(g, fn.const(i64, MOE_AS)))
                    ws = f16_at(
                        gb,
                        _addi(
                            fn.const(i64, 128 * MOE_STEP_BLOCKS),
                            _addi(
                                _muli(blk, fn.const(i64, 16)),
                                _muli(c, fn.const(i64, 2)),
                            ),
                        ),
                    )
                    jl = scf.ForOp(c0, fn.idx(16), c1, [f0, f0])
                    with ir.InsertionPoint(jl.body):
                        j = i64_of(jl.induction_variable)
                        wb = byte(bg, _addi(_muli(c, fn.const(i64, 16)), j))
                        wlo = arith.ShRSIOp(
                            arith.ShLIOp(wb, four).result, four
                        ).result
                        whi = arith.ShRSIOp(wb, four).result
                        arow = _addi(_muli(r, fn.const(i64, 16)), j)
                        x0 = byte(ag, arow)
                        x1 = byte(ag, _addi(arow, fn.const(i64, 128)))
                        sums = []
                        for x, w_, acc in (
                            (x0, wlo, jl.inner_iter_args[0]),
                            (x1, whi, jl.inner_iter_args[1]),
                        ):
                            prod = arith.MulIOp(
                                arith.ExtSIOp(ty.i32, x).result,
                                arith.ExtSIOp(ty.i32, w_).result,
                            ).result
                            sums.append(
                                _addf(acc, arith.SIToFPOp(ty.f32, prod).result)
                            )
                        scf.YieldOp(sums)
                    p = rnd16(_mulf(jl.results[0], ws))
                    q = rnd16(_addf(p, rnd16(_mulf(jl.results[1], ws))))
                    xs = f16_at(
                        ag,
                        _addi(
                            fn.const(i64, 256), _muli(lane, fn.const(i64, 2))
                        ),
                    )
                    scf.YieldOp([_fma(q, xs, gl.inner_iter_args[0])])
                llvm.StoreOp(gl.results[0], out_p, alignment=4)
                scf.YieldOp([])
            scf.YieldOp([])
        scf.YieldOp([])


def _moe_ime(fn, ty, spec, bufs, wgu, wd, y):
    """_moe_fn's experts on the matrix engine (pack_moe_ime weights, after
    the routing and the int8 quantization of x in bufs). Work items of
    MOE_TILE_BLOCKS column blocks, MOE_STEP_BLOCKS per step; per thread a
    scratch of a step's sums. One row: the 8-row block of x (the other rows zero); the gate /
    up items (slot, 64 h columns), h quantized into a block per slot, the
    down items (128 output columns) summing the slots' products with their
    weights. Several rows: the (row, slot) pairs grouped by expert in
    blocks of 8 (_moe_groups); x gathered per block, then the gate / up
    items (block, 64 h columns), h quantized per block, the down items
    (block, 128 columns) into z per pair, and z's slots summed per row with
    their weights."""
    m, k, inter, kk = spec["m"], spec["k"], spec["inter"], _moe_slots(spec)
    threads = spec["threads"]
    # one row: its items on DECODE_BW_THREADS threads
    item_threads = min(threads, DECODE_BW_THREADS) if m == 1 else threads
    gk, gi = k // G, inter // G
    assert inter % 64 == 0 and k % (8 * MOE_TILE_BLOCKS) == 0, spec
    th8, th16 = inter // 64, k // (8 * MOE_TILE_BLOCKS)
    gu_bytes = 2 * inter // 8 * gk * IME_BLOCK  # one expert's gate / up
    dn_bytes = k // 8 * gi * IME_BLOCK  # one expert's down
    nsb = MOE_STEP_BLOCKS
    # a step tile (_ime_step_tiles): nsb blocks per group, all the groups
    tile_gstride = nsb * IME_BLOCK
    gu_tile, dn_tile = gk * tile_gstride, gi * tile_gstride
    gu_gstride = dn_gstride = tile_gstride
    idx, wts, xq, xs, _, _, _ = bufs
    i64 = ty.i64
    v8f, v16 = _vec(8, ty.f32), _vec(16, ty.i8)
    f0 = fn.const(ty.f32, 0.0)

    def c64(v):
        return fn.const(i64, v)

    def as_i64(v):
        return arith.IndexCastOp(i64, v).result

    def ptr_of(mem):
        meta = memref.ExtractStridedMetadataOp(mem)
        base = memref.ExtractAlignedPointerAsIndexOp(mem).result
        return as_i64(_addi(base, meta.offset))

    def step(b, ng, gstride, a, acc, pf=None):
        func.CallOp(
            [],
            MOE_STEP_FN,
            [
                b,
                c64(ng),
                c64(gstride),
                a,
                acc,
                c64(1),
                c64(0) if pf is None else pf,
                # Keep only the sums of the active rows during decode.
                c64(8 * m if m == 1 or spec.get("few") else -1),
            ],
        )

    scratch = _alloc(_memref([threads * 64 * nsb], ty.f32))
    scratch_p = ptr_of(scratch)

    def items(n, body):
        """body(item, scratch of the thread: a step's sums) for items
        [0, n) in equal contiguous ranges over item_threads threads."""
        pb, (slot,) = _parallel(fn, [fn.idx(item_threads)])
        with ir.InsertionPoint(pb):
            total = fn.idx(n) if isinstance(n, int) else n
            nt = fn.idx(item_threads)
            lo = _divui(_muli(slot, total), nt)
            hi = _divui(_muli(_addi(slot, fn.idx(1)), total), nt)
            sp = _addi(scratch_p, _muli(as_i64(slot), c64(256 * nsb)))
            il = scf.ForOp(lo, hi, fn.idx(1))
            with ir.InsertionPoint(il.body):
                body(il.induction_variable, sp)
                scf.YieldOp([])
            scf.ReduceOp([], 0)

    def sums(sp, blk, r):
        """Row r of the sums of column block blk of the step in scratch sp."""
        p = _addi(sp, c64(blk * 256 + r * 32))
        return llvm.LoadOp(
            v8f, llvm.IntToPtrOp(_llvm_ptr(), p).result, alignment=4
        ).result

    def store_row(dst, at, r, groups, q=None, s=None, row=None, xi_of=None):
        """Write row r of the row block at byte `at` of dst (groups groups):
        from int8 q / f32 s of `row`, or from xi_of(g) -> (int8 x 32,
        scale), or zeros."""
        gl = scf.ForOp(fn.idx(0), fn.idx(groups), fn.idx(1))
        with ir.InsertionPoint(gl.body):
            g = gl.induction_variable
            base = _addi(at, _muli(g, fn.idx(MOE_AS)))
            if xi_of is not None:
                xi, scale = xi_of(g)
                a0 = vector.ExtractStridedSliceOp(
                    v16, xi, [0], [16], [1]
                ).result
                a1 = vector.ExtractStridedSliceOp(
                    v16, xi, [16], [16], [1]
                ).result
            elif q is not None:
                kc = _muli(g, fn.idx(G))
                a0 = vector.LoadOp(v16, q, [row, kc]).result
                a1 = vector.LoadOp(v16, q, [row, _addi(kc, fn.idx(16))]).result
                scale = memref.LoadOp(s, [row, g]).result
            else:
                a0 = a1 = fn.const(v16, 0)
                scale = f0
            sh = _bcast(_vec(8, ty.f16), arith.TruncFOp(ty.f16, scale).result)
            sv = vector.BitCastOp(v16, sh).result
            for off, v in ((0, a0), (128, a1), (256, sv)):
                vector.StoreOp(v, dst, [_addi(base, fn.idx(off + 16 * r))])
            scf.YieldOp([])

    def q8_of(src, row):
        def xi_of(g):
            v = _read(_vec(G, ty.f32), src, [row, _muli(g, fn.idx(G))], f0)
            return _q8_group(fn, ty, v)

        return xi_of

    wgu_p, wd_p = ptr_of(wgu), ptr_of(wd)

    def gate_up_block(
        e,
        t,
        as_p,
        sp,
        rows,
        h,
        hrow0,
        halves=None,
        prefetch=False,
        visit_row=None,
    ):
        """The 64 h columns of tile t of expert e for the rows of the row
        block at as_p: h[hrow0 + r, ...] for r in rows (a step's blocks:
        gate / up of nsb / 2 groups of 8 h columns); only the step tiles
        `halves` of the tile when given; with `prefetch`, each step
        prefetches the next step tile (the weights' next bytes)."""
        for half in range(MOE_TILE_BLOCKS // nsb) if halves is None else halves:
            cb = _addi(_muli(t, c64(MOE_TILE_BLOCKS)), c64(nsb * half))
            b = _addi(
                _addi(wgu_p, _muli(e, c64(gu_bytes))),
                _muli(arith.DivUIOp(cb, c64(nsb)).result, c64(gu_tile)),
            )
            pf = _addi(b, c64(gu_tile)) if prefetch else None
            step(b, gk, gu_gstride, as_p, sp, pf)
            for hb in range(nsb // 2):
                col = _addi(
                    _muli(arith.IndexCastOp(ty.index, t).result, fn.idx(64)),
                    fn.idx(8 * (nsb // 2 * half + hb)),
                )
                for r in rows:

                    def put(r=r, hb=hb, col=col):
                        hv = _silu_mul(
                            fn,
                            ty,
                            sums(sp, 2 * hb, r),
                            sums(sp, 2 * hb + 1, r),
                            8,
                        )
                        vector.StoreOp(hv, h, [_addi(hrow0, fn.idx(r)), col])

                    if visit_row is None:
                        put()
                    else:
                        visit_row(r, put)

    if spec.get("few"):

        def down_step(e, t, half, a, sp):
            tile = _addi(
                _muli(as_i64(t), c64(MOE_TILE_BLOCKS // nsb)), c64(half)
            )
            b = _addi(
                _addi(wd_p, _muli(as_i64(e), c64(dn_bytes))),
                _muli(tile, c64(dn_tile)),
            )
            step(b, gi, dn_gstride, a, sp)

        _moe_ime_few(
            fn,
            ty,
            spec,
            bufs,
            y,
            items=items,
            ptr_of=ptr_of,
            as_i64=as_i64,
            store_row=store_row,
            q8_of=q8_of,
            gate_up_block=gate_up_block,
            down_step=down_step,
            sums=sums,
        )
        memref.DeallocOp(scratch)
        return

    as_x = None
    if m == 1:
        r0 = fn.idx(0)
        as_x = _alloc(_memref([gk * MOE_AS], ty.i8))
        store_row(as_x, fn.idx(0), 0, gk, q=xq, s=xs, row=r0)
        for r in range(1, 8):
            store_row(as_x, fn.idx(0), r, gk)
        h = _alloc(_memref([kk, inter], ty.f32))
        as_x_p = ptr_of(as_x)

        def gu_item(it, sp):
            j = _divui(it, fn.idx(th8))
            t = as_i64(arith.RemUIOp(it, fn.idx(th8)).result)
            e = as_i64(memref.LoadOp(idx, [r0, j]).result)
            gate_up_block(e, t, as_x_p, sp, [0], h, j)

        items(kk * th8, gu_item)
        as_h = _alloc(_memref([kk * gi * MOE_AS], ty.i8))
        qb, (j,) = _parallel(fn, [fn.idx(kk)])
        with ir.InsertionPoint(qb):
            at = _muli(j, fn.idx(gi * MOE_AS))
            store_row(as_h, at, 0, gi, xi_of=q8_of(h, j))
            for r in range(1, 8):
                store_row(as_h, at, r, gi)
            scf.ReduceOp([], 0)
        as_h_p = ptr_of(as_h)

        # down: (slot, tile) items, each reading one contiguous tile of its
        # expert, into zd [slot, k]; then the slots summed with their
        # weights (and the fused residual) per 128 columns
        zd = _alloc(_memref([kk, k], ty.f32))

        # `span` consecutive tiles per item: a longer contiguous read
        span = max(d for d in (1, 2, 4) if th16 % d == 0)

        def dn_item(it, sp):
            j = _divui(it, fn.idx(th16 // span))
            t0 = _muli(
                arith.RemUIOp(it, fn.idx(th16 // span)).result, fn.idx(span)
            )
            e = as_i64(memref.LoadOp(idx, [r0, j]).result)
            a = _addi(as_h_p, _muli(as_i64(j), c64(gi * MOE_AS)))
            tl = scf.ForOp(t0, _addi(t0, fn.idx(span)), fn.idx(1))
            with ir.InsertionPoint(tl.body):
                dn_one_tile(tl.induction_variable, j, e, a, sp)
                scf.YieldOp([])

        def dn_one_tile(t, j, e, a, sp):
            for half in range(MOE_TILE_BLOCKS // nsb):
                cb = _addi(
                    _muli(as_i64(t), c64(MOE_TILE_BLOCKS)), c64(nsb * half)
                )
                b = _addi(
                    _addi(wd_p, _muli(e, c64(dn_bytes))),
                    _muli(arith.DivUIOp(cb, c64(nsb)).result, c64(dn_tile)),
                )
                step(b, gi, dn_gstride, a, sp)
                for c in range(nsb):
                    col = _addi(
                        _muli(t, fn.idx(8 * MOE_TILE_BLOCKS)),
                        fn.idx(8 * (nsb * half + c)),
                    )
                    vector.StoreOp(sums(sp, c, 0), zd, [j, col])

        items(kk * (th16 // span), dn_item)
        vfn = _vec(NB, ty.f32)

        def combine(it, sp):
            col = _muli(it, fn.idx(NB))
            acc = fn.const(vfn, 0.0)
            for j in range(kk):
                wj = _bcast(vfn, memref.LoadOp(wts, [r0, fn.idx(j)]).result)
                acc = _fma(
                    vector.LoadOp(vfn, zd, [fn.idx(j), col]).result, wj, acc
                )
            if spec.get("residual"):
                acc = _addf(_read(vfn, fn.args[-1], [r0, col], f0), acc)
            vector.StoreOp(acc, y, [r0, col])

        items(k // NB, combine)
        for buf in (zd, as_h, h, as_x, scratch):
            memref.DeallocOp(buf)
        return

    # several rows
    grp = _moe_groups(fn, ty, spec, idx, mb=8)
    maxblk = _moe_max_blocks(spec, 8)
    nblk = grp["nblk"]
    as_x = _alloc(_memref([maxblk * gk * MOE_AS], ty.i8))
    hbuf = _alloc(_memref([maxblk * 8, inter], ty.f32))
    as_h = _alloc(_memref([maxblk * gi * MOE_AS], ty.i8))
    as_x_p, as_h_p = ptr_of(as_x), ptr_of(as_h)

    def block_rows(bi):
        """(expert, first pair index in lst, pairs left from it)."""
        e = memref.LoadOp(grp["be"], [bi]).result
        local = _subi(bi, memref.LoadOp(grp["fb"], [e]).result)
        base = _addi(
            memref.LoadOp(grp["off"], [e]).result, _muli(local, fn.idx(8))
        )
        left = _subi(
            memref.LoadOp(grp["cnt"], [e]).result, _muli(local, fn.idx(8))
        )
        return e, base, left

    def if_row(left, r, then, otherwise=None):
        ok = arith.CmpIOp(arith.CmpIPredicate.ugt, left, fn.idx(r)).result
        br = scf.IfOp(ok, has_else=otherwise is not None)
        with ir.InsertionPoint(br.then_block):
            then()
            scf.YieldOp([])
        if otherwise is not None:
            with ir.InsertionPoint(br.else_block):
                otherwise()
                scf.YieldOp([])

    gb, (bi,) = _parallel(fn, [nblk])
    with ir.InsertionPoint(gb):
        _, base, left = block_rows(bi)
        at = _muli(bi, fn.idx(gk * MOE_AS))
        for r in range(8):

            def present(r=r):
                pair = memref.LoadOp(
                    grp["lst"], [_addi(base, fn.idx(r))]
                ).result
                store_row(
                    as_x, at, r, gk, q=xq, s=xs, row=_divui(pair, fn.idx(kk))
                )

            if_row(left, r, present, lambda r=r: store_row(as_x, at, r, gk))
        scf.ReduceOp([], 0)

    # superblocks: up to MOE_SUPER consecutive row blocks of one expert, the
    # unit of a work item, whose steps run block after block on the same
    # weight tile (read from memory once for all of them)
    ne_p = _moe_packed_experts(spec)
    sbf = _alloc(_memref([maxblk], ty.index))
    sbc = _alloc(_memref([maxblk], ty.index))
    sl = scf.ForOp(fn.idx(0), fn.idx(ne_p), fn.idx(1), [fn.idx(0)])
    with ir.InsertionPoint(sl.body):
        ex = sl.induction_variable
        nbe = memref.LoadOp(grp["nb"], [ex]).result
        fbe = memref.LoadOp(grp["fb"], [ex]).result
        nsup = _divui(_addi(nbe, fn.idx(MOE_SUPER - 1)), fn.idx(MOE_SUPER))
        jl = scf.ForOp(fn.idx(0), nsup, fn.idx(1))
        with ir.InsertionPoint(jl.body):
            j = jl.induction_variable
            at = _addi(sl.inner_iter_args[0], j)
            first = _muli(j, fn.idx(MOE_SUPER))
            memref.StoreOp(_addi(fbe, first), sbf, [at])
            memref.StoreOp(
                arith.MinUIOp(fn.idx(MOE_SUPER), _subi(nbe, first)).result,
                sbc,
                [at],
            )
            scf.YieldOp([])
        scf.YieldOp([_addi(sl.inner_iter_args[0], nsup)])
    nsup_all = sl.results[0]

    def super_items(tiles, body):
        """body(tile, half, block, scratch) for every tile of every
        superblock, the superblocks spread over the threads by their row
        blocks (thread i: those whose first block is in [i nblk / threads,
        (i + 1) nblk / threads)), each step tile `half` of a tile run on
        the superblock's blocks in turn."""
        pb, (slot,) = _parallel(fn, [fn.idx(threads)])
        with ir.InsertionPoint(pb):
            nt = fn.idx(threads)
            lo = _divui(_muli(slot, nblk), nt)
            hi = _divui(_muli(_addi(slot, fn.idx(1)), nblk), nt)
            sp = _addi(scratch_p, _muli(as_i64(slot), c64(256 * nsb)))
            sl2 = scf.ForOp(fn.idx(0), nsup_all, fn.idx(1))
            with ir.InsertionPoint(sl2.body):
                sb = sl2.induction_variable
                f = memref.LoadOp(sbf, [sb]).result
                mine = arith.AndIOp(
                    arith.CmpIOp(arith.CmpIPredicate.uge, f, lo).result,
                    arith.CmpIOp(arith.CmpIPredicate.ult, f, hi).result,
                ).result
                br = scf.IfOp(mine)
                with ir.InsertionPoint(br.then_block):
                    n = memref.LoadOp(sbc, [sb]).result
                    tl = scf.ForOp(fn.idx(0), fn.idx(tiles), fn.idx(1))
                    with ir.InsertionPoint(tl.body):
                        for half in range(MOE_TILE_BLOCKS // nsb):
                            bl = scf.ForOp(f, _addi(f, n), fn.idx(1))
                            with ir.InsertionPoint(bl.body):
                                body(
                                    tl.induction_variable,
                                    half,
                                    bl.induction_variable,
                                    sp,
                                )
                                scf.YieldOp([])
                        scf.YieldOp([])
                    scf.YieldOp([])
                scf.YieldOp([])
            scf.ReduceOp([], 0)

    def gu_body(t, half, b_i, sp):
        e, _, _ = block_rows(b_i)
        a = _addi(as_x_p, _muli(as_i64(b_i), c64(gk * MOE_AS)))
        gate_up_block(
            as_i64(e),
            as_i64(t),
            a,
            sp,
            range(8),
            hbuf,
            _muli(b_i, fn.idx(8)),
            halves=[half],
            prefetch=True,
        )

    super_items(th8, gu_body)
    qb, (rr,) = _parallel(fn, [_muli(nblk, fn.idx(8))])
    with ir.InsertionPoint(qb):
        b_i = _divui(rr, fn.idx(8))
        r_i = arith.RemUIOp(rr, fn.idx(8)).result
        # row r_i of block b_i: the static row offsets of store_row as a loop
        at = _muli(b_i, fn.idx(gi * MOE_AS))
        gl = scf.ForOp(fn.idx(0), fn.idx(gi), fn.idx(1))
        with ir.InsertionPoint(gl.body):
            g = gl.induction_variable
            v = _read(_vec(G, ty.f32), hbuf, [rr, _muli(g, fn.idx(G))], f0)
            xi, scale = _q8_group(fn, ty, v)
            base = _addi(
                _addi(at, _muli(g, fn.idx(MOE_AS))), _muli(r_i, fn.idx(16))
            )
            sh = _bcast(_vec(8, ty.f16), arith.TruncFOp(ty.f16, scale).result)
            parts = (
                vector.ExtractStridedSliceOp(v16, xi, [0], [16], [1]).result,
                vector.ExtractStridedSliceOp(v16, xi, [16], [16], [1]).result,
                vector.BitCastOp(v16, sh).result,
            )
            for off, pv in zip((0, 128, 256), parts):
                vector.StoreOp(pv, as_h, [_addi(base, fn.idx(off))])
            scf.YieldOp([])
        scf.ReduceOp([], 0)
    z = _alloc(_memref([m * kk, k], ty.f32))

    def dn_block(t, half, b_i, sp):
        """Step tile `half` of the down tile t for row block b_i, into z."""
        e, base, left = block_rows(b_i)
        a = _addi(as_h_p, _muli(as_i64(b_i), c64(gi * MOE_AS)))
        cb = _addi(_muli(as_i64(t), c64(MOE_TILE_BLOCKS)), c64(nsb * half))
        b = _addi(
            _addi(wd_p, _muli(as_i64(e), c64(dn_bytes))),
            _muli(arith.DivUIOp(cb, c64(nsb)).result, c64(dn_tile)),
        )
        step(b, gi, dn_gstride, a, sp, _addi(b, c64(dn_tile)))
        for r in range(8):

            def put(r=r):
                pair = memref.LoadOp(
                    grp["lst"], [_addi(base, fn.idx(r))]
                ).result
                for c in range(nsb):
                    col = _addi(
                        _muli(t, fn.idx(8 * MOE_TILE_BLOCKS)),
                        fn.idx(8 * (nsb * half + c)),
                    )
                    vector.StoreOp(sums(sp, c, r), z, [pair, col])

            if_row(left, r, put)

    super_items(th16, dn_block)
    vf = _vec(NB, ty.f32)
    th = k // NB

    def combine(it, sp):
        r = _divui(it, fn.idx(th))
        col = _muli(arith.RemUIOp(it, fn.idx(th)).result, fn.idx(NB))
        acc = fn.const(vf, 0.0)
        for j in range(kk):
            p = _addi(_muli(r, fn.idx(kk)), fn.idx(j))
            wj = _bcast(vf, memref.LoadOp(wts, [r, fn.idx(j)]).result)
            acc = _fma(vector.LoadOp(vf, z, [p, col]).result, wj, acc)
        vector.StoreOp(acc, y, [r, col])

    items(m * th, combine)
    # in the reverse order of the allocations (the arena gives them back)
    for buf in [z, sbc, sbf, as_h, hbuf, as_x] + grp["bufs"][::-1] + [scratch]:
        memref.DeallocOp(buf)


def _moe_ime_few(
    fn,
    ty,
    spec,
    bufs,
    y,
    *,
    items,
    ptr_of,
    as_i64,
    store_row,
    q8_of,
    gate_up_block,
    down_step,
    sums,
):
    """Collect the active experts and share one block of input across them.

    Record each expert's slot in every row, then merge its results in the
    original slot order for that row.
    """
    m, k, inter, kk = spec["m"], spec["k"], spec["inter"], _moe_slots(spec)
    idx, wts, xq, xs, _, _, _ = bufs
    experts = _moe_packed_experts(spec)
    max_union = min(m * kk, experts)
    zero, one, missing = fn.idx(0), fn.idx(1), fn.idx(-1)
    expert_to_union = _alloc(_memref([experts], ty.index))
    union_to_expert = _alloc(_memref([max_union], ty.index))
    slots = _alloc(_memref([max_union, m], ty.index))
    init = scf.ForOp(zero, fn.idx(experts), one)
    with ir.InsertionPoint(init.body):
        memref.StoreOp(missing, expert_to_union, [init.induction_variable])
        scf.YieldOp([])
    collect = scf.ForOp(zero, fn.idx(m * kk), one, [zero])
    with ir.InsertionPoint(collect.body):
        pair, used = collect.induction_variable, collect.inner_iter_args[0]
        row = _divui(pair, fn.idx(kk))
        slot = arith.RemUIOp(pair, fn.idx(kk)).result
        expert = memref.LoadOp(idx, [row, slot]).result
        prev = memref.LoadOp(expert_to_union, [expert]).result
        first = arith.CmpIOp(arith.CmpIPredicate.eq, prev, missing).result
        insert = scf.IfOp(first, [ty.index, ty.index], has_else=True)
        with ir.InsertionPoint(insert.then_block):
            memref.StoreOp(used, expert_to_union, [expert])
            memref.StoreOp(expert, union_to_expert, [used])
            for r in range(m):
                memref.StoreOp(missing, slots, [used, fn.idx(r)])
            scf.YieldOp([used, _addi(used, one)])
        with ir.InsertionPoint(insert.else_block):
            scf.YieldOp([prev, used])
        at, next_used = insert.results
        memref.StoreOp(slot, slots, [at, row])
        scf.YieldOp([next_used])
    union_size = collect.results[0]

    def with_slot(u, r, present, absent=None):
        slot = memref.LoadOp(slots, [u, fn.idx(r)]).result
        exists = arith.CmpIOp(arith.CmpIPredicate.ne, slot, missing).result
        chosen = scf.IfOp(exists, has_else=absent is not None)
        with ir.InsertionPoint(chosen.then_block):
            present(slot)
            scf.YieldOp([])
        if absent is not None:
            with ir.InsertionPoint(chosen.else_block):
                absent()
                scf.YieldOp([])

    gk, gi = k // G, inter // G
    th8, th16 = inter // 64, k // (8 * MOE_TILE_BLOCKS)
    as_x = _alloc(_memref([gk * MOE_AS], ty.i8))
    for r in range(m):
        store_row(as_x, zero, r, gk, q=xq, s=xs, row=fn.idx(r))
    for r in range(m, 8):
        store_row(as_x, zero, r, gk)
    as_x_p = ptr_of(as_x)
    h = _alloc(_memref([max_union * m, inter], ty.f32))

    def gate_up(it, scratch):
        u = _divui(it, fn.idx(th8))
        t = arith.RemUIOp(it, fn.idx(th8)).result
        expert = memref.LoadOp(union_to_expert, [u]).result

        def visit_row(r, put):
            with_slot(u, r, lambda _slot: put())

        gate_up_block(
            as_i64(expert),
            as_i64(t),
            as_x_p,
            scratch,
            range(m),
            h,
            _muli(u, fn.idx(m)),
            visit_row=visit_row,
        )

    items(_muli(union_size, fn.idx(th8)), gate_up)
    as_h = _alloc(_memref([max_union * gi * MOE_AS], ty.i8))
    quantize, (u,) = _parallel(fn, [union_size])
    with ir.InsertionPoint(quantize):
        at = _muli(u, fn.idx(gi * MOE_AS))
        for r in range(8):

            def empty(r=r):
                store_row(as_h, at, r, gi)

            if r < m:

                def quantize_row(_slot, r=r):
                    row = _addi(_muli(u, fn.idx(m)), fn.idx(r))
                    store_row(as_h, at, r, gi, xi_of=q8_of(h, row))

                with_slot(u, r, quantize_row, empty)
            else:
                empty()
        scf.ReduceOp([], 0)
    as_h_p = ptr_of(as_h)
    z = _alloc(_memref([m * kk, k], ty.f32))

    def down(it, scratch):
        u = _divui(it, fn.idx(th16))
        t = arith.RemUIOp(it, fn.idx(th16)).result
        expert = memref.LoadOp(union_to_expert, [u]).result
        offset = _muli(u, fn.idx(gi * MOE_AS))
        activation = _addi(as_h_p, as_i64(offset))
        for half in range(MOE_TILE_BLOCKS // MOE_STEP_BLOCKS):
            down_step(expert, t, half, activation, scratch)
            for r in range(m):

                def put(slot, r=r, half=half):
                    row = _addi(fn.idx(r * kk), slot)
                    for c in range(MOE_STEP_BLOCKS):
                        col = _addi(
                            _muli(t, fn.idx(8 * MOE_TILE_BLOCKS)),
                            fn.idx(8 * (MOE_STEP_BLOCKS * half + c)),
                        )
                        vector.StoreOp(sums(scratch, c, r), z, [row, col])

                with_slot(u, r, put)

    items(_muli(union_size, fn.idx(th16)), down)
    vf, tiles = _vec(NB, ty.f32), fn.idx(k // NB)

    def combine(it, _scratch):
        r = _divui(it, tiles)
        col = _muli(arith.RemUIOp(it, tiles).result, fn.idx(NB))
        acc = fn.const(vf, 0.0)
        for j in range(kk):
            pair = _addi(_muli(r, fn.idx(kk)), fn.idx(j))
            wj = _bcast(vf, memref.LoadOp(wts, [r, fn.idx(j)]).result)
            acc = _fma(vector.LoadOp(vf, z, [pair, col]).result, wj, acc)
        if spec.get("residual"):
            f0 = fn.const(ty.f32, 0.0)
            acc = _addf(_read(vf, fn.args[-1], [r, col], f0), acc)
        vector.StoreOp(acc, y, [r, col])

    items(m * (k // NB), combine)
    for buf in (z, as_h, h, as_x, slots, union_to_expert, expert_to_union):
        memref.DeallocOp(buf)


def _attn_fn(ty, spec, q_norm=True, rope_rows=1):
    """The attention kernel's function, its arguments, and the prologue
    shared by decode and prefill: the outputs, the start position, cos / sin
    of (start + i) * inv_freq in %cs / %sn [m][d/2], and the rotated k and
    the v of the m new rows (kp / vp [m, kv_heads * d]) written into the KV
    caches kc / vc at positions start + i (in place). With q / k norms and
    not `q_norm`, the caller normalizes q itself (per work item). With
    `rope_rows` 2, %cs / %sn are [m][2][d/2], their two rows the same, for
    the !vir.vec<2x?xf32> heads of _attn_decode_vir_fn."""
    m, h, kvh, d = spec["m"], spec["heads"], spec["kv_heads"], spec["dim"]
    hd = d // 2
    cache = _memref([1, kvh, spec["ctx"], d], ty.f32)
    outs = [
        _memref([m, h * d], ty.f32),
        _memref([1, h, m], ty.f32),
        cache,
        cache,
    ]
    names = ["q", "kp", "vp", "kc", "vc", "pos", "if"]
    types = [ty.mat, ty.mat, ty.mat, ty.cache, ty.cache, ty.pos, ty.row]
    qk_norm = spec.get("qk_norm_eps") is not None
    if qk_norm:
        names += ["qn", "kn"]
        types += [ty.row, ty.row]
    fn = _Fn(spec["name"], types, outs)
    a = dict(zip(names, fn.args))
    vh = _vec(hd, ty.f32)
    f0 = fn.const(ty.f32, 0.0)
    q_norm = qk_norm and q_norm
    with ir.InsertionPoint(fn.entry):
        a["o"] = _alloc(outs[0])
        a["lse"] = _alloc(outs[1])
        if q_norm:
            # q normalized per head (Qwen3 q_norm), which the attention
            # reads instead of the projection's output (after the outputs,
            # which stay: the arena takes back only the last buffer)
            a["qbuf"] = _alloc(_memref([m, h * d], ty.f32))
        a["start"] = arith.IndexCastOp(
            ty.index, memref.LoadOp(a["pos"], [fn.idx(0)]).result
        ).result
        cs_t = _memref(
            [m, hd] if rope_rows == 1 else [m, rope_rows, hd], ty.f32
        )
        a["cs"], a["sn"] = _alloc(cs_t), _alloc(cs_t)
        invf = _read(vh, a["if"], [fn.idx(0)], f0)
        if m == 1:
            rl = scf.ForOp(fn.idx(0), fn.idx(1), fn.idx(1))
            body, ri = rl.body, rl.induction_variable
        else:
            body, (ri,) = _parallel(fn, [fn.idx(m)])
        with ir.InsertionPoint(body):
            pp = _addi(a["start"], ri)
            pf = arith.SIToFPOp(
                ty.f32, arith.IndexCastOp(ty.i64, pp).result
            ).result
            ang = _mulf(invf, _bcast(vh, pf))
            cv, sv = math.CosOp(ang).result, math.SinOp(ang).result
            for r in range(rope_rows):
                at = (
                    [ri, fn.idx(0)]
                    if rope_rows == 1
                    else [ri, fn.idx(r), fn.idx(0)]
                )
                vector.StoreOp(cv, a["cs"], at)
                vector.StoreOp(sv, a["sn"], at)
            hl = scf.ForOp(fn.idx(0), fn.idx(kvh), fn.idx(1))
            with ir.InsertionPoint(hl.body):
                c_lo = _muli(hl.induction_variable, fn.idx(d))
                c_hi = _addi(c_lo, fn.idx(hd))
                klo = _read(vh, a["kp"], [ri, c_lo], f0)
                khi = _read(vh, a["kp"], [ri, c_hi], f0)
                if qk_norm:
                    klo, khi = _head_rmsnorm(fn, ty, spec, a["kn"], klo, khi)
                rlo = _fma(klo, cv, arith.NegFOp(_mulf(khi, sv)).result)
                rhi = _fma(khi, cv, _mulf(klo, sv))
                at = [fn.idx(0), hl.induction_variable, pp]
                _write(rlo, a["kc"], at + [fn.idx(0)])
                _write(rhi, a["kc"], at + [fn.idx(hd)])
                _write(
                    _read(vh, a["vp"], [ri, c_lo], f0),
                    a["vc"],
                    at + [fn.idx(0)],
                )
                _write(
                    _read(vh, a["vp"], [ri, c_hi], f0),
                    a["vc"],
                    at + [fn.idx(hd)],
                )
                scf.YieldOp([])
            if q_norm:
                ql = scf.ForOp(fn.idx(0), fn.idx(h), fn.idx(1))
                with ir.InsertionPoint(ql.body):
                    c_lo = _muli(ql.induction_variable, fn.idx(d))
                    c_hi = _addi(c_lo, fn.idx(hd))
                    qlo, qhi = _head_rmsnorm(
                        fn,
                        ty,
                        spec,
                        a["qn"],
                        _read(vh, a["q"], [ri, c_lo], f0),
                        _read(vh, a["q"], [ri, c_hi], f0),
                    )
                    vector.StoreOp(qlo, a["qbuf"], [ri, c_lo])
                    vector.StoreOp(qhi, a["qbuf"], [ri, c_hi])
                    scf.YieldOp([])
            if m == 1:
                scf.YieldOp([])
            else:
                scf.ReduceOp([], 0)
        if q_norm:
            a["q"] = a["qbuf"]
    return fn, a, outs


def _head_rmsnorm(fn, ty, spec, nw, lo, hi):
    """RMSNorm of one head given as its two halves (vector<d/2 x f32>),
    with the weight nw [d]."""
    hd = spec["dim"] // 2
    vh = _vec(hd, ty.f32)
    f0 = fn.const(ty.f32, 0.0)
    ss = _reduce(ty.f32, "add", _fma(lo, lo, _mulf(hi, hi)), reassoc=True)
    mean = _divf(ss, fn.const(ty.f32, float(spec["dim"])))
    rinv = _bcast(
        vh,
        math.RsqrtOp(_addf(mean, fn.const(ty.f32, spec["qk_norm_eps"]))).result,
    )
    wlo = _read(vh, nw, [fn.idx(0)], f0)
    whi = _read(vh, nw, [fn.idx(hd)], f0)
    return _mulf(_mulf(lo, rinv), wlo), _mulf(_mulf(hi, rinv), whi)


def _attn_epilogue(fn, a, outs):
    # the scratch buffers in the reverse order of their allocations (the
    # arena gives them back)
    memref.DeallocOp(a["sn"])
    memref.DeallocOp(a["cs"])
    if "qbuf" in a:
        memref.DeallocOp(a["qbuf"])
    kco = memref.CastOp(outs[2], a["kc"]).result
    vco = memref.CastOp(outs[3], a["vc"]).result
    func.ReturnOp([a["o"], a["lse"], kco, vco])


def _kv_update_fn(ty, spec):
    """Write each normalized K and projected V row into the given cache."""
    rows, heads, context, dim = (spec[k] for k in ("m", "heads", "ctx", "dim"))
    cache = _memref([1, heads, context, dim], ty.f32)
    fn = _Fn(
        spec["name"],
        [ty.mat, ty.mat, ty.cache, ty.cache, ty.pos],
        [cache, cache],
    )
    key, value, k_cache, v_cache, position = fn.args
    lane = _vec(dim, ty.f32)
    with ir.InsertionPoint(fn.entry):
        body, (row, head) = _parallel(fn, [fn.idx(rows), fn.idx(heads)])
        with ir.InsertionPoint(body):
            src = [row, _muli(head, fn.idx(dim))]
            pos = arith.IndexCastOp(
                ty.index, memref.LoadOp(position, [row]).result
            ).result
            dst = [fn.idx(0), head, pos, fn.idx(0)]
            for projected, stored in ((key, k_cache), (value, v_cache)):
                vector.StoreOp(
                    vector.LoadOp(lane, projected, src).result, stored, dst
                )
            scf.ReduceOp([], 0)
        func.ReturnOp(
            [memref.CastOp(cache, x).result for x in (k_cache, v_cache)]
        )


def _decode_heads_per_item(spec) -> int:
    """Heads per work item of _attn_decode_fn: the fewest heads of one KV
    group (a divisor of heads / kv_heads) for which there are no more work
    items than threads, so that no thread runs two items (DeepSeek R1, 12
    heads in 2 groups on 8 threads: 2 heads, 6 items). Without
    spec["threads"], one head per item."""
    h, kvh, m = spec["heads"], spec["kv_heads"], spec["m"]
    group = h // kvh
    threads = spec.get("threads")
    if not threads:
        return 1
    for g in range(1, group + 1):
        if group % g == 0 and (h // g) * m <= threads:
            return g
    return group


def _attn_decode_fn(ty, spec, block=16):
    """Causal attention of m query rows (positions start .. start + m - 1)
    against the updated KV cache, G heads of one KV group and one row per
    work item (G = _decode_heads_per_item): keys 0 .. start + i only,
    online softmax over blocks of `block` keys (one rescale per block,
    vectorized exp), then a per-key tail. The G heads share the loads of
    each key and value row; each head computes exactly what it computes
    alone. The decode (m == 1) attention of the A210 kernels (a210_w4.py);
    that of the K3 kernels is _attn_decode_vir_fn.

    The keys of a block are loops, not unrolled: the scores go through a
    small stack buffer into the vector of the block, and each value row is
    scaled by its probability read back from that buffer as a scalar. On
    the K3 A100 cores, the unrolled block spilled vector registers and
    broadcast each probability with a vrgather (four times the cost of an
    fma); the loops compute the same operations in the same order."""
    m, h, kvh, d = spec["m"], spec["heads"], spec["kv_heads"], spec["dim"]
    hd, B = d // 2, block
    G = _decode_heads_per_item(spec)
    # q normalized per work item (Qwen3 q_norm), not serially beforehand
    fn, a, outs = _attn_fn(ty, spec, q_norm=False)
    qk_norm = spec.get("qk_norm_eps") is not None
    vd, vb, vh = _vec(d, ty.f32), _vec(B, ty.f32), _vec(hd, ty.f32)
    f0 = fn.const(ty.f32, 0.0)
    c0 = fn.idx(0)
    with ir.InsertionPoint(fn.entry):
        body, (hg, i) = _parallel(fn, [fn.idx(h // G), fn.idx(m)])
        with ir.InsertionPoint(body):
            # heads hg * G .. hg * G + G - 1 (one KV group: G divides it)
            kh = _divui(_muli(hg, fn.idx(G)), fn.idx(h // kvh))
            ca = vector.LoadOp(vh, a["cs"], [i, c0]).result
            sa = vector.LoadOp(vh, a["sn"], [i, c0]).result
            heads, qss = [], []
            for g in range(G):
                hh = _addi(_muli(hg, fn.idx(G)), fn.idx(g))
                q_lo = _muli(hh, fn.idx(d))
                qa = _read(vh, a["q"], [i, q_lo], f0)
                qb = _read(vh, a["q"], [i, _addi(q_lo, fn.idx(hd))], f0)
                if qk_norm:
                    qa, qb = _head_rmsnorm(fn, ty, spec, a["qn"], qa, qb)
                rl = _fma(qa, ca, arith.NegFOp(_mulf(qb, sa)).result)
                rh = _fma(qb, ca, _mulf(qa, sa))
                qv = vector.InsertStridedSliceOp(
                    rl, fn.const(vd, 0.0), [0], [1]
                ).result
                qv = vector.InsertStridedSliceOp(rh, qv, [hd], [1]).result
                qss.append(_mulf(qv, fn.const(vd, spec["scale"])))
                heads.append((hh, q_lo))
            length = arith.MinUIOp(
                _addi(_addi(a["start"], i), fn.idx(1)), fn.idx(spec["ctx"])
            ).result
            nblk = _divui(length, fn.idx(B))
            ninf = fn.const(ty.f32, float("-inf"))

            def key(j):
                return _read(vd, a["kc"], [c0, kh, j, c0], f0)

            def value(j):
                return _read(vd, a["vc"], [c0, kh, j, c0], f0)

            def score(qs, kv):
                return _reduce(ty.f32, "add", _mulf(qs, kv), reassoc=True)

            # the scores, then the probabilities, of a block's keys
            buf = memref.AllocaOp(
                _memref([G, B], ty.f32), [], [], alignment=128
            ).result
            # blocks of B keys; per head (max, sum, acc)
            init = [ninf, f0, fn.const(vd, 0.0)] * G
            bl = scf.ForOp(c0, nblk, fn.idx(1), init)
            with ir.InsertionPoint(bl.body):
                state = list(bl.inner_iter_args)
                j0 = _muli(bl.induction_variable, fn.idx(B))
                sl = scf.ForOp(c0, fn.idx(B), fn.idx(1))
                with ir.InsertionPoint(sl.body):
                    u = sl.induction_variable
                    kv = key(_addi(j0, u))
                    for g in range(G):
                        memref.StoreOp(score(qss[g], kv), buf, [fn.idx(g), u])
                    scf.YieldOp([])
                ss = [
                    vector.LoadOp(vb, buf, [fn.idx(g), c0]).result
                    for g in range(G)
                ]
                news, ps, accs = [], [], []
                for g in range(G):
                    mx, l, acc = state[3 * g : 3 * g + 3]
                    mn = arith.MaximumFOp(
                        mx, _reduce(ty.f32, "maximumf", ss[g])
                    ).result
                    alpha = math.ExpOp(_subf(mx, mn)).result
                    p = _exp(fn, ty, _subf(ss[g], _bcast(vb, mn)), B)
                    accs.append(_mulf(acc, _bcast(vd, alpha)))
                    ps.append(p)
                    news.append((mn, alpha, l))
                for g in range(G):
                    vector.StoreOp(ps[g], buf, [fn.idx(g), c0])
                vl = scf.ForOp(c0, fn.idx(B), fn.idx(1), accs)
                with ir.InsertionPoint(vl.body):
                    u = vl.induction_variable
                    vv = value(_addi(j0, u))
                    scf.YieldOp(
                        [
                            _fma(
                                vv,
                                _bcast(
                                    vd,
                                    memref.LoadOp(buf, [fn.idx(g), u]).result,
                                ),
                                acc,
                            )
                            for g, acc in enumerate(vl.inner_iter_args)
                        ]
                    )
                accs = list(vl.results)
                out = []
                for g in range(G):
                    mn, alpha, l = news[g]
                    psum = _reduce(ty.f32, "add", ps[g], reassoc=True)
                    out += [mn, _addf(_mulf(l, alpha), psum), accs[g]]
                scf.YieldOp(out)
            # the remaining keys, one at a time
            tl = scf.ForOp(
                _muli(nblk, fn.idx(B)), length, fn.idx(1), list(bl.results)
            )
            with ir.InsertionPoint(tl.body):
                state = list(tl.inner_iter_args)
                j = tl.induction_variable
                kv, vv = key(j), value(j)
                out = []
                for g in range(G):
                    mx, l, acc = state[3 * g : 3 * g + 3]
                    s = score(qss[g], kv)
                    mn = arith.MaximumFOp(mx, s).result
                    alpha = math.ExpOp(_subf(mx, mn)).result
                    beta = math.ExpOp(_subf(s, mn)).result
                    acc = _fma(
                        vv, _bcast(vd, beta), _mulf(acc, _bcast(vd, alpha))
                    )
                    out += [mn, _addf(_mulf(l, alpha), beta), acc]
                scf.YieldOp(out)
            results = list(tl.results)
            for g, (hh, q_lo) in enumerate(heads):
                mx, l, acc = results[3 * g : 3 * g + 3]
                vector.StoreOp(_divf(acc, _bcast(vd, l)), a["o"], [i, q_lo])
                lse = _addf(math.LogOp(l).result, mx)
                memref.StoreOp(lse, a["lse"], [c0, hh, i])
            scf.ReduceOp([], 0)
        _attn_epilogue(fn, a, outs)


# The VIR dialect (midend/include/Dialect/VIR, docs/DynamicVector.md): a
# vir.set_vl region computes on dynamic vectors (!vir.vec<?xT>, or rows of
# them, !vir.vec<2x?xT>) of the length it sets. With results, the vl is a
# constant and -lower-vir-to-vector sizes its vectors for the target, so
# values flow through the region (a vir.reduce over all lanes, loops
# carrying dynamic vectors) and out of it.


def _rows_view(mem, rows, n):
    """`mem` (last dim stride 1) with its last dim of rows * n elements
    split into `rows` rows of n, the layout of a !vir.vec<rows x ?> of vl
    n; the other dims and strides as `mem`'s."""
    t = ir.MemRefType(mem.type)
    shape, (strides, offset) = list(t.shape), t.get_strides_and_offset()

    strided = isinstance(t.layout, ir.StridedLayoutAttr)

    def typ(shape, strides):
        layout = ir.StridedLayoutAttr.get(offset, strides) if strided else None
        return ir.MemRefType.get(shape, t.element_type, layout=layout)

    if shape[-1] != rows * n:
        mem = memref.CastOp(typ(shape[:-1] + [rows * n], strides), mem).result
    sizes = [
        memref.DimOp(mem, arith.ConstantOp(ir.IndexType.get(), k)).result
        for k, s in enumerate(shape[:-1])
        if s == ir.ShapedType.get_dynamic_size()
    ]
    return memref.ExpandShapeOp(
        typ(shape[:-1] + [rows, n], strides[:-1] + [n, 1]),
        mem,
        [[k] for k in range(len(shape) - 1)] + [[len(shape) - 1, len(shape)]],
        sizes,
        shape[:-1] + [rows, n],
    ).result


def _attn_decode_vir_fn(ty, spec, block=16):
    """The decode attention of the K3 kernels: _attn_decode_fn written in
    the VIR dialect. The attention of a work item is one vir.set_vl region
    of d / 2 lanes, a head as its two RoPE halves (!vir.vec<2x?xf32>), which
    yields the (max, sum) of each head: q, its rotation (rotate_half is a
    vir.shuffle of the halves), the accumulators and the key and value rows
    are dynamic vectors, the scores vir.reduce of them, the online softmax
    over the keys of a block the vector code of _attn_decode_fn, in the
    same order. With q / k norms, a region of d / 2 lanes per work item sums
    the squares of each head first. The results are those of
    _attn_decode_fn bit for bit when each head lowers to one vector (the
    vir.shuffle requires it)."""
    m, h, kvh, d = spec["m"], spec["heads"], spec["kv_heads"], spec["dim"]
    hd, B = d // 2, block
    # The one-row head grouping keeps the same RVV reduction width. Fewer
    # work items via wider head groups can change the score's rounding.
    G = _decode_heads_per_item({**spec, "m": 1})
    fn, a, outs = _attn_fn(ty, spec, q_norm=False, rope_rows=2)
    qk_norm = spec.get("qk_norm_eps") is not None
    vb = _vec(B, ty.f32)
    dyn = ir.ShapedType.get_dynamic_size()
    hv = vir.DynamicVectorType.get([dyn], ty.f32)
    dv = vir.DynamicVectorType.get([2, dyn], ty.f32)
    f0 = fn.const(ty.f32, 0.0)
    # the start of each score: -0.0 + s == s
    fz = fn.const(ty.f32, -0.0)
    c0 = fn.idx(0)
    with ir.InsertionPoint(fn.entry):
        # the heads as rows of their two halves
        qr = _rows_view(a["q"], 2 * h, hd)
        kr = _rows_view(a["kc"], 2, hd)
        vr = _rows_view(a["vc"], 2, hd)
        orr = _rows_view(a["o"], 2 * h, hd)
        if qk_norm:
            nr = _rows_view(a["qn"], 2, hd)
        body, (hg, i) = _parallel(fn, [fn.idx(h // G), fn.idx(m)])
        with ir.InsertionPoint(body):
            kh = _divui(_muli(hg, fn.idx(G)), fn.idx(h // kvh))
            # the scores, then the probabilities, of a block's keys
            buf = memref.AllocaOp(
                _memref([G, B], ty.f32), [], [], alignment=128
            ).result
            heads = [_addi(_muli(hg, fn.idx(G)), fn.idx(g)) for g in range(G)]
            # row 2 hh of qr: the first half of head hh
            q_at = [[i, _muli(hh, fn.idx(2)), c0] for hh in heads]
            if qk_norm:
                # the sums of the squares of the heads, as _head_rmsnorm
                sq = vir.SetVLOp(fn.idx(hd), [ty.f32] * G)
                with ir.InsertionPoint(sq.body):
                    sums = []
                    for at in q_at:
                        lo = vir.load(hv, qr, at)
                        hi = vir.load(
                            hv, qr, at[:1] + [_addi(at[1], fn.idx(1)), c0]
                        )
                        sums.append(
                            vir.reduce(
                                ty.f32,
                                vir.fma(lo, lo, _mulf(hi, hi)),
                                fz,
                                "add",
                                reassoc=True,
                            )
                        )
                    vector.YieldOp(sums)
                eps = fn.const(ty.f32, spec["qk_norm_eps"])
                rinvs = [
                    math.RsqrtOp(
                        _addf(_divf(s, fn.const(ty.f32, float(d))), eps)
                    ).result
                    for s in sq.results
                ]
            length = arith.MinUIOp(
                _addi(_addi(a["start"], i), fn.idx(1)), fn.idx(spec["ctx"])
            ).result
            nblk = _divui(length, fn.idx(B))
            ninf = fn.const(ty.f32, float("-inf"))

            region = vir.SetVLOp(fn.idx(hd), [ty.f32] * (2 * G))
            with ir.InsertionPoint(region.body):
                cos = vir.load(dv, a["cs"], [i, c0, c0])
                sin = vir.load(dv, a["sn"], [i, c0, c0])
                if qk_norm:
                    nw = vir.load(dv, nr, [c0, c0])
                scale = vir.broadcast(dv, fn.const(ty.f32, spec["scale"]))
                qss = []
                for g, at in enumerate(q_at):
                    x = vir.load(dv, qr, at)
                    if qk_norm:
                        x = _mulf(_mulf(x, vir.broadcast(dv, rinvs[g])), nw)
                    # RoPE: x cos + rotate_half(x) sin, rotate_half(x) =
                    # [-x[1], x[0]]
                    rot = vir.shuffle(arith.NegFOp(x).result, x, [1, 2])
                    qss.append(_mulf(vir.fma(x, cos, _mulf(rot, sin)), scale))

                def key(j):
                    return vir.load(dv, kr, [c0, kh, j, c0, c0])

                def value(j):
                    return vir.load(dv, vr, [c0, kh, j, c0, c0])

                def score(qs, kv):
                    return vir.reduce(
                        ty.f32, _mulf(qs, kv), fz, "add", reassoc=True
                    )

                # blocks of B keys; per head (max, sum, acc)
                init = [ninf, f0, vir.broadcast(dv, f0)] * G
                bl = scf.ForOp(c0, nblk, fn.idx(1), init)
                with ir.InsertionPoint(bl.body):
                    state = list(bl.inner_iter_args)
                    j0 = _muli(bl.induction_variable, fn.idx(B))
                    sl = scf.ForOp(c0, fn.idx(B), fn.idx(1))
                    with ir.InsertionPoint(sl.body):
                        u = sl.induction_variable
                        kv = key(_addi(j0, u))
                        for g in range(G):
                            memref.StoreOp(
                                score(qss[g], kv), buf, [fn.idx(g), u]
                            )
                        scf.YieldOp([])
                    ss = [
                        vector.LoadOp(vb, buf, [fn.idx(g), c0]).result
                        for g in range(G)
                    ]
                    news, ps, accs = [], [], []
                    for g in range(G):
                        mx, l, acc = state[3 * g : 3 * g + 3]
                        mn = arith.MaximumFOp(
                            mx, _reduce(ty.f32, "maximumf", ss[g])
                        ).result
                        alpha = math.ExpOp(_subf(mx, mn)).result
                        p = _exp(fn, ty, _subf(ss[g], _bcast(vb, mn)), B)
                        accs.append(_mulf(acc, vir.broadcast(dv, alpha)))
                        ps.append(p)
                        news.append((mn, alpha, l))
                    for g in range(G):
                        vector.StoreOp(ps[g], buf, [fn.idx(g), c0])
                    vl = scf.ForOp(c0, fn.idx(B), fn.idx(1), accs)
                    with ir.InsertionPoint(vl.body):
                        u = vl.induction_variable
                        vv = value(_addi(j0, u))
                        scf.YieldOp(
                            [
                                vir.fma(
                                    vv,
                                    vir.broadcast(
                                        dv,
                                        memref.LoadOp(
                                            buf, [fn.idx(g), u]
                                        ).result,
                                    ),
                                    acc,
                                )
                                for g, acc in enumerate(vl.inner_iter_args)
                            ]
                        )
                    accs = list(vl.results)
                    out = []
                    for g in range(G):
                        mn, alpha, l = news[g]
                        psum = _reduce(ty.f32, "add", ps[g], reassoc=True)
                        out += [mn, _addf(_mulf(l, alpha), psum), accs[g]]
                    scf.YieldOp(out)
                # the remaining keys, one at a time
                tl = scf.ForOp(
                    _muli(nblk, fn.idx(B)), length, fn.idx(1), list(bl.results)
                )
                with ir.InsertionPoint(tl.body):
                    state = list(tl.inner_iter_args)
                    j = tl.induction_variable
                    kv, vv = key(j), value(j)
                    out = []
                    for g in range(G):
                        mx, l, acc = state[3 * g : 3 * g + 3]
                        s = score(qss[g], kv)
                        mn = arith.MaximumFOp(mx, s).result
                        alpha = math.ExpOp(_subf(mx, mn)).result
                        beta = math.ExpOp(_subf(s, mn)).result
                        acc = vir.fma(
                            vv,
                            vir.broadcast(dv, beta),
                            _mulf(acc, vir.broadcast(dv, alpha)),
                        )
                        out += [mn, _addf(_mulf(l, alpha), beta), acc]
                    scf.YieldOp(out)
                results = list(tl.results)
                stats = []
                for g, at in enumerate(q_at):
                    mx, l, acc = results[3 * g : 3 * g + 3]
                    vir.store(_divf(acc, vir.broadcast(dv, l)), orr, at)
                    stats += [mx, l]
                vector.YieldOp(stats)
            for g, hh in enumerate(heads):
                mx, l = region.results[2 * g], region.results[2 * g + 1]
                lse = _addf(math.LogOp(l).result, mx)
                memref.StoreOp(lse, a["lse"], [c0, hh, i])
            scf.ReduceOp([], 0)
        _attn_epilogue(fn, a, outs)


def _attn_prefill_fn(ty, spec):
    """Causal attention for a prefill chunk (m > 1 rows at positions
    start .. start + m - 1) against the updated KV cache, vectorized across
    R query rows; per work item (head, R rows):
      S[j][r]   = scale * sum_d Q[r][d] K[j][d]   (Q^T 16 dims at a time)
      P[j][r]   = exp(S[j][r] - max_j), masked to j <= start + r
      O^T[d][r] = sum_j V[j][d] P[j][r] / sum_j P[j][r]
    """
    m, h, kvh, d, ctx = (
        spec["m"],
        spec["heads"],
        spec["kv_heads"],
        spec["dim"],
        spec["ctx"],
    )
    R, DB = ATTN_ROWS, ATTN_DIMS
    assert m % R == 0 and d % DB == 0, spec  # checked by gen_config.py
    hd = d // 2
    fn, a, outs = _attn_fn(ty, spec)
    vr, vri = _vec(R, ty.f32), _vec(R, ty.index)
    f0 = fn.const(ty.f32, 0.0)
    c0, c1 = fn.idx(0), fn.idx(1)
    zero = fn.const(vr, 0.0)
    ninf = fn.const(vr, float("-inf"))
    with ir.InsertionPoint(fn.entry):
        iota = vector.StepOp(vri).result
        body, (hh, rb) = _parallel(fn, [fn.idx(h), fn.idx(m // R)])
        with ir.InsertionPoint(body):
            kh = _divui(hh, fn.idx(h // kvh))
            i0 = _muli(rb, fn.idx(R))
            p0 = _addi(a["start"], i0)
            length = _addi(p0, fn.idx(R))  # keys 0 .. start + i0 + R - 1
            qt = _alloc(_memref([d, R], ty.f32))
            sp = _alloc(_memref([ctx, R], ty.f32))
            scale = fn.const(vr, spec["scale"])
            q_lo = _muli(hh, fn.idx(d))
            # rotated, scaled Q^T: rows dd and dd + d / 2
            rl = scf.ForOp(c0, fn.idx(hd), c1)
            with ir.InsertionPoint(rl.body):
                dd = rl.induction_variable
                dh = _addi(dd, fn.idx(hd))
                qa = _read(vr, a["q"], [i0, _addi(q_lo, dd)], f0, column=True)
                qb = _read(vr, a["q"], [i0, _addi(q_lo, dh)], f0, column=True)
                ca = _read(vr, a["cs"], [i0, dd], f0, column=True)
                sa = _read(vr, a["sn"], [i0, dd], f0, column=True)
                lo = _fma(qa, ca, arith.NegFOp(_mulf(qb, sa)).result)
                hi = _fma(qb, ca, _mulf(qa, sa))
                vector.StoreOp(_mulf(lo, scale), qt, [dd, c0])
                vector.StoreOp(_mulf(hi, scale), qt, [dh, c0])
                scf.YieldOp([])
            # scores, 16 dims of Q^T in registers per pass
            sl = scf.ForOp(c0, fn.idx(d), fn.idx(DB))
            with ir.InsertionPoint(sl.body):
                db = sl.induction_variable
                dims = [_addi(db, fn.idx(u)) for u in range(DB)]
                qs = [vector.LoadOp(vr, qt, [di, c0]).result for di in dims]
                first = arith.CmpIOp(arith.CmpIPredicate.eq, db, c0).result
                jl = scf.ForOp(c0, length, c1)
                with ir.InsertionPoint(jl.body):
                    j = jl.induction_variable
                    old = vector.LoadOp(vr, sp, [j, c0]).result
                    acc = arith.SelectOp(first, zero, old).result
                    for di, qv in zip(dims, qs):
                        kd = memref.LoadOp(a["kc"], [c0, kh, j, di]).result
                        acc = _fma(qv, _bcast(vr, kd), acc)
                    vector.StoreOp(acc, sp, [j, c0])
                    scf.YieldOp([])
                scf.YieldOp([])
            # softmax over j <= start + i0 + r
            posv = _addi(_bcast(vri, p0), iota)

            def visible(j):
                return arith.CmpIOp(
                    arith.CmpIPredicate.ule, _bcast(vri, j), posv
                ).result

            ml = scf.ForOp(c0, length, c1, [ninf])
            with ir.InsertionPoint(ml.body):
                j = ml.induction_variable
                s = arith.SelectOp(
                    visible(j), vector.LoadOp(vr, sp, [j, c0]).result, ninf
                ).result
                scf.YieldOp([arith.MaximumFOp(ml.inner_iter_args[0], s).result])
            mx = ml.results[0]
            ll = scf.ForOp(c0, length, c1, [zero])
            with ir.InsertionPoint(ll.body):
                j = ll.induction_variable
                e = _exp(
                    fn, ty, _subf(vector.LoadOp(vr, sp, [j, c0]).result, mx), R
                )
                pj = arith.SelectOp(visible(j), e, zero).result
                vector.StoreOp(pj, sp, [j, c0])
                scf.YieldOp([_addf(ll.inner_iter_args[0], pj)])
            lsum = ll.results[0]
            # O^T = V^T P, 16 dims at a time
            ol = scf.ForOp(c0, fn.idx(d), fn.idx(DB))
            with ir.InsertionPoint(ol.body):
                db = ol.induction_variable
                dims = [_addi(db, fn.idx(u)) for u in range(DB)]
                vl = scf.ForOp(c0, length, c1, [zero] * DB)
                with ir.InsertionPoint(vl.body):
                    j = vl.induction_variable
                    pj = vector.LoadOp(vr, sp, [j, c0]).result
                    accs = []
                    for di, acc in zip(dims, vl.inner_iter_args):
                        vd = memref.LoadOp(a["vc"], [c0, kh, j, di]).result
                        accs.append(_fma(pj, _bcast(vr, vd), acc))
                    scf.YieldOp(accs)
                for di, acc in zip(dims, vl.results):
                    _write(
                        _divf(acc, lsum),
                        a["o"],
                        [i0, _addi(q_lo, di)],
                        column=True,
                    )
                scf.YieldOp([])
            # lse (not used by the model, written for completeness)
            lse = _addf(math.LogOp(lsum).result, mx)
            vector.StoreOp(lse, a["lse"], [c0, hh, i0])
            memref.DeallocOp(sp)
            memref.DeallocOp(qt)
            scf.ReduceOp([], 0)
        _attn_epilogue(fn, a, outs)


# ---------------------------------------------------------------------------
# Prefill tiles on the matrix engine ("prefill_ime")
# ---------------------------------------------------------------------------
#
# The A100 cores of the SpacemiT K3 have a matrix engine (IME). A prefill
# tile of IME_ROWS rows multiplies int8 activations by the IME layout of the
# int4 weights with smt.vmadot.hp (ime.intr.vmadot.hp of buddy-mlir's IME
# dialect, -lower-ime target=k3). These functions are built into a module of
# their own (gen_kernels(..., "ime")), which compile_pipeline.py compiles
# with the A100 options (pipeline "kernels_ime").

IME_STEP_FN = "k3_ime_hp_step"
IME_A_GROUP = 2048  # bytes of int8 activations per group (64 rows x 32)
IME_S_GROUP = 1024  # bytes of f16 activation scales per group


def _tile_width(spec) -> int:
    """Output columns per work item. IME tiles use 64: the 1536-column
    projections then make 24 items (3 per thread) instead of 12. GLU uses 32:
    the gate and up accumulators take 16 KiB instead of 64 KiB (all of L1),
    and the 280 items of k 1536 x n 8960 split evenly over 8 threads."""
    if spec.get("ime"):
        return 32 if spec["kind"] == "glu" else 64
    return NB


def _ime_kchunk(groups: int) -> int:
    """Groups per K chunk of an IME tile. The activations of a group and
    their scales (3 KiB for the 64 rows) are read again for every 8-column
    block: from L2 when they fit there (k 1536); else (k 8960: 840 KiB, while
    the L2 of 4 cores is 1 MiB and the weights stream through it too) K is
    chunked so that a chunk's activations stay in L1. Measured on k 8960
    (280 groups): 10 groups per chunk 1.80 ms, 7: 1.83, 14: 1.85, 20: 1.90,
    28 and more: 2.03 (a chunk reloads the accumulators)."""
    if groups * 3 <= 512:
        return groups
    return max(d for d in range(1, 11) if groups % d == 0)


# The activations of an IME call are read from the TCM of the core pair a
# tile runs on, through SpacemiT's /dev/tcm (runtime/spacemit/
# BuddySpacemitTcm.c): a core loads 1 KiB from it in ~9 ns whatever the
# other cores do, while cached loads take ~40 ns when 3 or 4 cores of a
# cluster load (k3_ime_hp_step on 8 cores: 61 instead of 102 ns per group).
# The K3 has 4 core pairs of 768 KiB; a call copies its activations and
# their scales into each, in passes over K small enough for them
# (_ime_pass_groups).
K3_TCM_REGIONS = 4
K3_TCM_REGION_BYTES = 768 * 1024
SPACEMIT_TCM_PAIR_FN = "buddy_spacemit_tcm_pair"
SPACEMIT_TCM_HERE_FN = "buddy_spacemit_tcm_here"


def _ime_pass_groups(groups: int) -> int:
    """Groups per pass of an IME call: the activations and scales of a pass
    (IME_A_GROUP + IME_S_GROUP bytes per group) fit in a TCM region, and a
    pass is whole K chunks (_ime_kchunk). k 1536: one pass (144 KiB); k 8960:
    two of 140 groups (420 KiB), the second one adding to the output of the
    first, so that the weights are still read once."""
    kc = _ime_kchunk(groups)
    for passes in range(1, groups + 1):
        gp = groups // passes
        if (
            groups % passes == 0
            and gp % kc == 0
            and gp * (IME_A_GROUP + IME_S_GROUP) <= K3_TCM_REGION_BYTES
        ):
            return gp
    raise ValueError(f"k3_w4: no IME pass for {groups} groups")


def _ime_stage(fn, ty, xq, xs, g0, gp):
    """Copies the activations and scales of groups g0 .. g0 + gp - 1 into
    the TCM region of every core pair: A at 0, S at gp * IME_A_GROUP, with
    the strides of xq / xs. Work item i copies half i % 2 of region i / 2
    (the pool runs item i on the i-th core, so a pair copies into its own
    TCM); nothing when there is no TCM (buddy_spacemit_tcm_pair returns 0)."""
    i64 = ty.i64
    ptr = _llvm_ptr()

    def c64(v):
        return fn.const(i64, v)

    def ptr_of(mem):
        return arith.IndexCastOp(
            i64, memref.ExtractAlignedPointerAsIndexOp(mem).result
        ).result

    xq_p, xs_p = ptr_of(xq), ptr_of(xs)
    nbytes = gp * (IME_A_GROUP + IME_S_GROUP)
    body, (item,) = _parallel(fn, [fn.idx(2 * K3_TCM_REGIONS)])
    with ir.InsertionPoint(body):
        item64 = arith.IndexCastOp(i64, item).result
        region = arith.DivUIOp(item64, c64(2)).result
        part = arith.RemUIOp(item64, c64(2)).result
        dst = func.CallOp(
            [i64],
            SPACEMIT_TCM_PAIR_FN,
            [region, c64(K3_TCM_REGIONS), c64(nbytes)],
        ).result
        have = arith.CmpIOp(arith.CmpIPredicate.ne, dst, c64(0)).result
        cond = scf.IfOp(have)
        with ir.InsertionPoint(cond.then_block):
            # (source, destination, bytes per group) of A and of S
            for src0, dst0, per in (
                (_addi(xq_p, c64(g0 * IME_A_GROUP)), dst, IME_A_GROUP),
                (
                    _addi(xs_p, c64(g0 * IME_S_GROUP)),
                    _addi(dst, c64(gp * IME_A_GROUP)),
                    IME_S_GROUP,
                ),
            ):
                half = gp * per // 2
                off = _muli(part, c64(half))
                src_p = llvm.IntToPtrOp(ptr, _addi(src0, off)).result
                dst_p = llvm.IntToPtrOp(ptr, _addi(dst0, off)).result
                # copy in 512-byte vectors
                vt = _vec(512, ty.i8)
                cl = scf.ForOp(fn.idx(0), fn.idx(half // 512), fn.idx(1))
                with ir.InsertionPoint(cl.body):
                    at = _muli(
                        arith.IndexCastOp(i64, cl.induction_variable).result,
                        c64(512),
                    )
                    v = llvm.LoadOp(vt, _gep(src_p, at), alignment=1).result
                    llvm.StoreOp(v, _gep(dst_p, at), alignment=1)
                    scf.YieldOp([])
            scf.YieldOp([])
        scf.ReduceOp([], 0)


def _llvm_ptr():
    return ir.Type.parse("!llvm.ptr")


def _gep(base, offset):
    """base + offset bytes."""
    return llvm.GEPOp(
        _llvm_ptr(),
        base,
        [offset],
        [-(2**31)],  # one dynamic index
        ir.IntegerType.get_signless(8),
        0,
    ).result


def _vmadot_hp(ty, acc, a, b, scale):
    """ime.intr.vmadot.hp: acc + (a . b^T) * scale, fp16, 8 x 8 per block."""
    return ir.Operation.create(
        "ime.intr.vmadot.hp",
        results=[_svec(4, ty.f16)],
        operands=[acc, a, b, scale],
        attributes={"group": ir.IntegerAttr.get(ty.i32, 0)},
    ).result


def _svec(n, t):
    return ir.VectorType.get([n], t, scalable=[True])


def _ime_step_fn(ty):
    """k3_ime_hp_step(b, ng, a, s, acc, first): one 8-column block of the IME
    layout times 32 rows (4 row blocks of 8) of the chunk, over ng groups
    from b on. A100 vector loads cost ~10 ns each whatever their size (up to
    LMUL 8), so a group takes three loads:
      B: the 144-byte block (VP load, e8 m2): 8 x 32 int4 and the 8 f16
         column scales (the mask-register operand of smt.vmadot.hp, v0 / v1);
      A: 4 row blocks x (k 0-15 | k 16-31), 1 KiB;
      S: the activation scales of the 4 row blocks, 512 bytes;
    then per row block:  c16 = (A0 . B0^T + A1 . B1^T) * ws  (vmadot.hp)
                         acc += c16 * xs                      (f16 -> f32)
    The 4 accumulators (4 x 64 f32, rows r * 8 + c) start at 0 when `first`
    is non-zero, else they are loaded from acc, and are stored back there, as
    one 1 KiB vector each way. a / s point at the 32 rows in group 0 (stride
    IME_A_GROUP / IME_S_GROUP bytes).

    compile_pipeline.py compiles it with -mcpu=spacemit-a100
    -misched-prera-direction=topdown: LLVM then issues the B load first and
    unpacks it while A loads (bottom-up scheduling sinks the loads next to
    their uses: 75 instead of 59 ns per group on one A100 core)."""
    fn = _Fn(IME_STEP_FN, [ty.i64] * 6, [], public=False)
    b, ng, a, s, o, first = fn.args
    v8, v16i8 = _svec(8, ty.i8), _svec(16, ty.i8)
    v4h, v4f, v16f = _svec(4, ty.f16), _svec(4, ty.f32), _svec(16, ty.f32)
    with ir.InsertionPoint(fn.entry):
        ptr = _llvm_ptr()
        bp, ap, sp, op = (llvm.IntToPtrOp(ptr, v).result for v in (b, a, s, o))
        zero_acc = fn.const(v16f, 0.0)
        is_first = arith.CmpIOp(
            arith.CmpIPredicate.ne, first, fn.const(ty.i64, 0)
        ).result
        init = scf.IfOp(is_first, [v16f], has_else=True)
        with ir.InsertionPoint(init.then_block):
            scf.YieldOp([zero_acc])
        with ir.InsertionPoint(init.else_block):
            scf.YieldOp([llvm.LoadOp(v16f, op, alignment=4).result])
        accs = [
            vector.ScalableExtractOp(v4f, init.result, 4 * i).result
            for i in range(4)
        ]
        ones = fn.const(_svec(16, ty.i1), 1)
        four = fn.const(v8, 4)
        zero_h = fn.const(v4h, 0.0)
        n = arith.IndexCastOp(ty.index, ng).result
        loop = scf.ForOp(fn.idx(0), n, fn.idx(1), accs)
        with ir.InsertionPoint(loop.body):
            gi = arith.IndexCastOp(ty.i64, loop.induction_variable).result
            bg = _gep(bp, _muli(gi, fn.const(ty.i64, IME_BLOCK)))
            ag = _gep(ap, _muli(gi, fn.const(ty.i64, IME_A_GROUP)))
            sg = _gep(sp, _muli(gi, fn.const(ty.i64, IME_S_GROUP)))
            bb = ir.Operation.create(
                "llvm.intr.vp.load",
                results=[v16i8],
                operands=[bg, ones, fn.const(ty.i32, IME_BLOCK)],
            ).result
            raw = vector.ScalableExtractOp(v8, bb, 0).result
            wscale = vector.BitCastOp(
                v4h, vector.ScalableExtractOp(v8, bb, 8).result
            ).result
            lo = arith.ShRSIOp(arith.ShLIOp(raw, four).result, four).result
            hi = arith.ShRSIOp(raw, four).result
            aa = llvm.LoadOp(_svec(64, ty.i8), ag, alignment=1).result
            ss = llvm.LoadOp(_svec(16, ty.f16), sg, alignment=2).result
            avs = [
                vector.ScalableExtractOp(v8, aa, 8 * j).result for j in range(8)
            ]
            svs = [
                vector.ScalableExtractOp(v4h, ss, 4 * i).result
                for i in range(4)
            ]
            ps = [
                _vmadot_hp(ty, zero_h, avs[2 * i], lo, wscale) for i in range(4)
            ]
            outs = []
            for i in range(4):
                q = _vmadot_hp(ty, ps[i], avs[2 * i + 1], hi, wscale)
                w = arith.ExtFOp(v4f, q).result
                xs = arith.ExtFOp(v4f, svs[i]).result
                outs.append(_fma(w, xs, loop.inner_iter_args[i]))
            scf.YieldOp(outs)
        res = zero_acc
        for i in range(4):
            res = vector.ScalableInsertOp(loop.results[i], res, 4 * i).result
        llvm.StoreOp(res, op, alignment=4)
        func.ReturnOp([])


def _ime_step_emulated(ty):
    """k3_ime_hp_step (_ime_step_fn) in scalar arithmetic, for tests on a
    host: per row block i of the 4, row r and column c, over the groups,
    p = round16((A0[r] . B0[c]) * ws[c]), q = round16(p + round16((A1[r] .
    B1[c]) * ws[c])) (the two smt.vmadot.hp, fp16 sums), and the f32
    accumulator += q * xs[i][r]."""
    fn = _Fn(IME_STEP_FN, [ty.i64] * 6, [], public=False)
    b, ng, a, s, o, first = fn.args
    i64 = ty.i64
    with ir.InsertionPoint(fn.entry):
        ptr = _llvm_ptr()
        bp, ap, sp, op = (llvm.IntToPtrOp(ptr, v).result for v in (b, a, s, o))
        is_first = arith.CmpIOp(
            arith.CmpIPredicate.ne, first, fn.const(i64, 0)
        ).result
        n = arith.IndexCastOp(ty.index, ng).result
        c0, c1, c8 = fn.idx(0), fn.idx(1), fn.idx(8)
        f0 = fn.const(ty.f32, 0.0)
        four = fn.const(ty.i8, 4)

        def i64_of(v):
            return arith.IndexCastOp(i64, v).result

        def c64(v):
            return fn.const(i64, v)

        def byte(base, at):
            return llvm.LoadOp(ty.i8, _gep(base, at), alignment=1).result

        def f16_at(base, at):
            v = llvm.LoadOp(ty.f16, _gep(base, at), alignment=1).result
            return arith.ExtFOp(ty.f32, v).result

        def rnd16(v):
            return arith.ExtFOp(ty.f32, arith.TruncFOp(ty.f16, v).result).result

        il = scf.ForOp(c0, fn.idx(4), c1)
        with ir.InsertionPoint(il.body):
            i = i64_of(il.induction_variable)
            rl = scf.ForOp(c0, c8, c1)
            with ir.InsertionPoint(rl.body):
                r = i64_of(rl.induction_variable)
                cl = scf.ForOp(c0, c8, c1)
                with ir.InsertionPoint(cl.body):
                    c = i64_of(cl.induction_variable)
                    lane = _addi(_muli(i, c64(64)), _addi(_muli(r, c64(8)), c))
                    out_p = _gep(op, _muli(lane, c64(4)))
                    start = arith.SelectOp(
                        is_first,
                        f0,
                        llvm.LoadOp(ty.f32, out_p, alignment=4).result,
                    ).result
                    gl = scf.ForOp(c0, n, c1, [start])
                    with ir.InsertionPoint(gl.body):
                        g = i64_of(gl.induction_variable)
                        bg = _gep(bp, _muli(g, c64(IME_BLOCK)))
                        ag = _gep(
                            ap,
                            _addi(
                                _muli(g, c64(IME_A_GROUP)), _muli(i, c64(256))
                            ),
                        )
                        ws = f16_at(bg, _addi(c64(128), _muli(c, c64(2))))
                        jl = scf.ForOp(c0, fn.idx(16), c1, [f0, f0])
                        with ir.InsertionPoint(jl.body):
                            j = i64_of(jl.induction_variable)
                            wb = byte(bg, _addi(_muli(c, c64(16)), j))
                            wlo = arith.ShRSIOp(
                                arith.ShLIOp(wb, four).result, four
                            ).result
                            whi = arith.ShRSIOp(wb, four).result
                            arow = _addi(_muli(r, c64(16)), j)
                            x0 = byte(ag, arow)
                            x1 = byte(ag, _addi(arow, c64(128)))
                            sums = []
                            for x, w_, acc in (
                                (x0, wlo, jl.inner_iter_args[0]),
                                (x1, whi, jl.inner_iter_args[1]),
                            ):
                                prod = arith.MulIOp(
                                    arith.ExtSIOp(ty.i32, x).result,
                                    arith.ExtSIOp(ty.i32, w_).result,
                                ).result
                                sums.append(
                                    _addf(
                                        acc, arith.SIToFPOp(ty.f32, prod).result
                                    )
                                )
                            scf.YieldOp(sums)
                        pv = rnd16(_mulf(jl.results[0], ws))
                        q = rnd16(_addf(pv, rnd16(_mulf(jl.results[1], ws))))
                        xs = f16_at(
                            _gep(sp, _muli(g, c64(IME_S_GROUP))),
                            _muli(lane, c64(2)),
                        )
                        scf.YieldOp([_fma(q, xs, gl.inner_iter_args[0])])
                    llvm.StoreOp(gl.results[0], out_p, alignment=4)
                    scf.YieldOp([])
                scf.YieldOp([])
            scf.YieldOp([])
        func.ReturnOp([])


def _tcm_absent(ty, name, nargs):
    """A runtime/spacemit/BuddySpacemitTcm.c function that reports no TCM
    (returns 0), for tests on a host: the IME tiles then read their
    activations from xq / xs."""
    fn = _Fn(name, [ty.i64] * nargs, [ty.i64], public=False)
    with ir.InsertionPoint(fn.entry):
        func.ReturnOp([fn.const(ty.i64, 0)])


def _ime_tile_fn(ty, spec):
    """One prefill tile on the matrix engine: _tile_width(spec) columns (GLU:
    of gate and of up) for the IME_ROWS rows. Loops: row half (32 rows) > K
    chunk > 8-column block; the f32 accumulators of every column block live
    in a scratch buffer between the K chunks. One call covers the pass of
    groups g0 .. g0 + _ime_pass_groups(groups) - 1, its activations read
    from the TCM of the core pair (see _ime_stage)."""
    m, k, ns, kind = spec["m"], spec["k"], spec["ns"], spec["kind"]
    assert m % IME_ROWS == 0, spec
    groups = k // G
    direct = bool(spec.get("ime_direct"))
    # ime_direct: one pass over all the groups, from xq / xs (no TCM)
    gp = groups if direct else _ime_pass_groups(groups)
    glu = kind == "glu"
    # several passes: a pass resumes the sums of the previous one from the
    # output, which holds them (no GLU product, no bias)
    assert gp == groups or not (glu or spec["bias"]), spec
    blocks = ns[0] // 8 if glu else sum(ns) // 8  # 8-column blocks of a part
    nbw = _tile_width(spec) // 8  # blocks per output tile
    nb_tile = 2 * nbw if glu else nbw  # blocks per call (GLU: gate and up)
    kc = _ime_kchunk(groups)
    names = ["w", "xq", "xs", "wt", "out", "ocol"]
    if glu:
        names.append("out2")
    if spec["bias"]:
        names += ["bias", "bcol"]
    names.append("rb" if direct else "g0")
    fn = _Fn(f"{spec['name']}__tile", _tile_types(ty, spec), [], public=False)
    a = dict(zip(names, fn.args))
    acc_t = _memref([nb_tile * 512], ty.f32)
    i64 = ty.i64

    def c64(v):
        return fn.const(i64, v)

    def as_i64(v):
        return arith.IndexCastOp(i64, v).result

    with ir.InsertionPoint(fn.entry):
        acc = memref.AllocaOp(acc_t, [], [], alignment=128).result
        meta = memref.ExtractStridedMetadataOp(a["w"])
        w_base = _addi(
            memref.ExtractAlignedPointerAsIndexOp(a["w"]).result, meta.offset
        )
        xq_p, xs_p, acc_p = (
            as_i64(memref.ExtractAlignedPointerAsIndexOp(v).result)
            for v in (a["xq"], a["xs"], acc)
        )
        if direct:
            # the row block's activations in xq / xs
            rbg = _muli(as_i64(a["rb"]), c64(groups))
            xq_p = _addi(xq_p, _muli(rbg, c64(IME_A_GROUP)))
            xs_p = _addi(xs_p, _muli(rbg, c64(IME_S_GROUP)))
        g0 = c64(0) if direct else as_i64(a["g0"])
        # the pass's activations and scales: in the TCM of this core pair
        # (_ime_stage), else in xq / xs
        tcm = (
            c64(0)
            if direct
            else func.CallOp(
                [i64],
                SPACEMIT_TCM_HERE_FN,
                [c64(K3_TCM_REGIONS), c64(gp * (IME_A_GROUP + IME_S_GROUP))],
            ).result
        )
        in_tcm = arith.CmpIOp(arith.CmpIPredicate.ne, tcm, c64(0)).result
        xq_p = arith.SelectOp(
            in_tcm, tcm, _addi(xq_p, _muli(g0, c64(IME_A_GROUP)))
        ).result
        xs_p = arith.SelectOp(
            in_tcm,
            _addi(tcm, c64(gp * IME_A_GROUP)),
            _addi(xs_p, _muli(g0, c64(IME_S_GROUP))),
        ).result
        first_block = _muli(a["wt"], fn.idx(nbw))
        half = nb_tile * 256
        v8f = _vec(8, ty.f32)

        def acc_at(nb, row):
            """Row `row` of column block nb in acc: f32
            ((row / 32) * nb_tile + nb) * 256 + (row % 32) * 8."""
            return _addi(
                _addi(
                    _muli(nb, fn.idx(256)),
                    _muli(_divui(row, fn.idx(32)), fn.idx(half)),
                ),
                _muli(arith.RemUIOp(row, fn.idx(32)).result, fn.idx(8)),
            )

        def rows_of_blocks(body):
            """body(column block, its first output column, row) for every
            row of every column block of the tile."""
            nl = scf.ForOp(fn.idx(0), fn.idx(nbw), fn.idx(1))
            with ir.InsertionPoint(nl.body):
                nb = nl.induction_variable
                col = _addi(a["ocol"], _muli(nb, fn.idx(8)))
                rl = scf.ForOp(fn.idx(0), fn.idx(IME_ROWS), fn.idx(1))
                with ir.InsertionPoint(rl.body):
                    body(nb, col, rl.induction_variable)
                    scf.YieldOp([])
                scf.YieldOp([])

        if gp < groups:
            later = arith.CmpIOp(
                arith.CmpIPredicate.ne, a["g0"], fn.idx(0)
            ).result
            # a later pass: the sums so far, from the output (exact f32, so
            # the result is that of one pass)
            resume = scf.IfOp(later)
            with ir.InsertionPoint(resume.then_block):

                def load_sums(nb, col, row):
                    val = vector.LoadOp(v8f, a["out"], [row, col]).result
                    vector.StoreOp(val, acc, [acc_at(nb, row)])

                rows_of_blocks(load_sums)
                scf.YieldOp([])
        # the accumulators of column block j (0 .. nb_tile), row half h: the
        # KiB h * nb_tile + j of acc
        for h in (0, 1):
            for part in (0, 1) if glu else (0,):
                kl = scf.ForOp(fn.idx(0), fn.idx(gp // kc), fn.idx(1))
                with ir.InsertionPoint(kl.body):
                    kci = as_i64(kl.induction_variable)
                    # zero sums: the first K chunk of the first pass
                    first = arith.CmpIOp(
                        arith.CmpIPredicate.eq,
                        kl.induction_variable,
                        fn.idx(0),
                    ).result
                    if gp < groups:
                        first = arith.AndIOp(
                            first,
                            arith.XOrIOp(later, fn.const(ty.i1, 1)).result,
                        ).result
                    first = arith.ExtUIOp(i64, first).result
                    xa = _addi(
                        _addi(xq_p, _muli(kci, c64(kc * IME_A_GROUP))),
                        c64(h * IME_A_GROUP // 2),
                    )
                    xs = _addi(
                        _addi(xs_p, _muli(kci, c64(kc * IME_S_GROUP))),
                        c64(h * IME_S_GROUP // 2),
                    )
                    kbytes = _muli(
                        _addi(
                            fn.idx(0) if direct else a["g0"],
                            _muli(kl.induction_variable, fn.idx(kc)),
                        ),
                        fn.idx(IME_BLOCK),
                    )
                    bl = scf.ForOp(fn.idx(0), fn.idx(nbw), fn.idx(1))
                    with ir.InsertionPoint(bl.body):
                        j = bl.induction_variable
                        # GLU: the up blocks follow all the gate blocks
                        blk = _addi(
                            _addi(first_block, j), fn.idx(part * blocks)
                        )
                        wb = _addi(
                            _addi(
                                w_base, _muli(blk, fn.idx(groups * IME_BLOCK))
                            ),
                            kbytes,
                        )
                        accj = _addi(
                            _addi(acc_p, _muli(as_i64(j), c64(1024))),
                            c64(1024 * (nb_tile * h + nbw * part)),
                        )
                        func.CallOp(
                            [],
                            IME_STEP_FN,
                            [as_i64(wb), c64(kc), xa, xs, accj, first],
                        )
                        scf.YieldOp([])
                    scf.YieldOp([])

        # the results (see acc_at)
        if glu:
            nl = scf.ForOp(fn.idx(0), fn.idx(nbw), fn.idx(1))
            with ir.InsertionPoint(nl.body):
                nb = nl.induction_variable
                col = _addi(a["ocol"], _muli(nb, fn.idx(8)))
                base = _muli(nb, fn.idx(256))
                # SiLU(gate) * up over a half block (32 rows x 8) at once
                v256 = _vec(256, ty.f32)
                for h in (0, 1):
                    gate_at = _addi(base, fn.idx(h * half))
                    up_at = _addi(gate_at, fn.idx(nbw * 256))
                    gate = vector.LoadOp(v256, acc, [gate_at]).result
                    up = vector.LoadOp(v256, acc, [up_at]).result
                    val = _silu_mul(fn, ty, gate, up, 256)
                    for r in range(32):
                        row = vector.ExtractStridedSliceOp(
                            v8f, val, [r * 8], [8], [1]
                        ).result
                        vector.StoreOp(row, a["out"], [fn.idx(32 * h + r), col])
                scf.YieldOp([])
        else:

            def store(nb, col, row):
                val = vector.LoadOp(v8f, acc, [acc_at(nb, row)]).result
                if spec["bias"]:
                    bias = _read(
                        v8f,
                        a["bias"],
                        [_addi(a["bcol"], _muli(nb, fn.idx(8)))],
                        fn.const(ty.f32, 0.0),
                    )
                    val = _addf(val, bias)
                vector.StoreOp(val, a["out"], [row, col])

            rows_of_blocks(store)
        func.ReturnOp([])


# ---------------------------------------------------------------------------
# Prefill attention on the matrix engine ("prefill_ime")
# ---------------------------------------------------------------------------
#
# smt.vfwmadot vd, vs1, vs2 (ime.intr.vfmadot; fp16 x fp16 -> f32, VLEN 1024):
#   C[8r + c] += sum_k A[8r + k] * B[8c + k],  r, c, k = 0..7
# with A and B one register of 64 f16 and C 64 f32 (a register pair).
#
# The f32 KV caches stay the source of truth (decode reads them). A prefill
# call packs the keys 0 .. len - 1 of each KV head into fp16 operands:
#   K: kp[dc][kb][8k + dd] = K[8kb + k][8dc + dd]   (B of S = Q K^T)
#   V: vp[kb][8i + k]      = V[8kb + k][i]          (B of O = P V)
# (dc: chunk of 8 dimensions, kb: block of 8 keys, i: dimension). A work item
# is 8 query rows of a head: Q in fp16 A operands, S = Q K^T for all keys in
# f32, the causal softmax, P in fp16 (exactly the A layout of P V), and
# O = P V / l.

# The IME attention needs head_dim % ATTN_IME_DIMS == 0 (the columns of one
# P V call) and ctx % ATTN_IME_KEYS == 0 (the keys of one Q K^T call);
# k3_w4_rewrite falls back to the RVV kernel otherwise.
ATTN_IME_DIMS = 64
ATTN_IME_KEYS = 64
ATTN_QK_FN = "k3_attn_ime_qk"
ATTN_PV_FN = "k3_attn_ime_pv"


def _const_vec(t, values):
    """A constant vector of the given values."""
    elt = t.element_type
    if isinstance(elt, ir.FloatType):
        dtype = numpy.float16 if elt.width == 16 else numpy.float32
    else:
        dtype = {32: numpy.int32, 64: numpy.int64}[elt.width]
    attr = ir.DenseElementsAttr.get(numpy.array(values, dtype=dtype), type=t)
    return arith.ConstantOp(t, attr).result


def _ptr_i64(ty, mem):
    """The aligned pointer of `mem` as an i64."""
    return arith.IndexCastOp(
        ty.i64, memref.ExtractAlignedPointerAsIndexOp(mem).result
    ).result


def _attn_mma_fns(ty, emulate=False):
    """The two matrix loops of the IME attention, functions of raw pointers
    and sizes (i64), with Q and P as A operands (8 rows) and C stored as
    8 blocks of 64 f32 at `out`:
      k3_attn_ime_qk(q, k, out, chunks, kstride): S of 8 key blocks,
        out[64j + 8r + c] = sum_dc sum_dd q[64dc + 8r + dd] k_dc[64j + 8c + dd]
        with k_dc = k + dc * kstride bytes, over `chunks` chunks dc;
      k3_attn_ime_pv(p, v, out, blocks, vstride): O of 64 dimensions,
        out[64j + 8r + c] = sum_kb sum_k p[64kb + 8r + k] v_kb[64j + 8c + k]
        with v_kb = v + kb * vstride bytes, over `blocks` key blocks kb.
    Both are the same loop: per step one A load (64 f16), one B load (8
    blocks of 64 f16) and 8 smt.vfwmadot. With `emulate`, the same with
    scalar f32 arithmetic, without the IME (tests on a host)."""
    for name in (ATTN_QK_FN, ATTN_PV_FN):
        _attn_mma_fn(ty, name, emulate)


def _attn_mma_fn(ty, name, emulate):
    """One of the loops of _attn_mma_fns."""
    i64, ptr = ty.i64, _llvm_ptr()
    v4h, v4f, v32h = _svec(4, ty.f16), _svec(4, ty.f32), _svec(32, ty.f16)
    fn = _Fn(name, [i64] * 5, [], public=False)
    ap, bp, outp, steps, bstride = fn.args
    with ir.InsertionPoint(fn.entry):
        a = llvm.IntToPtrOp(ptr, ap).result
        b = llvm.IntToPtrOp(ptr, bp).result
        out = llvm.IntToPtrOp(ptr, outp).result
        n = arith.IndexCastOp(ty.index, steps).result
        c0, c1, c8 = fn.idx(0), fn.idx(1), fn.idx(8)
        if emulate:
            f0 = fn.const(ty.f32, 0.0)

            def f16_at(base, index):
                p = _gep(base, _muli(index, fn.const(i64, 2)))
                v = llvm.LoadOp(ty.f16, p, alignment=2).result
                return arith.ExtFOp(ty.f32, v).result

            def i64_of(v):
                return arith.IndexCastOp(i64, v).result

            jl = scf.ForOp(c0, c8, c1)
            with ir.InsertionPoint(jl.body):
                j = i64_of(jl.induction_variable)
                rl = scf.ForOp(c0, c8, c1)
                with ir.InsertionPoint(rl.body):
                    r = i64_of(rl.induction_variable)
                    cl = scf.ForOp(c0, c8, c1)
                    with ir.InsertionPoint(cl.body):
                        c = i64_of(cl.induction_variable)
                        sl = scf.ForOp(c0, n, c1, [f0])
                        with ir.InsertionPoint(sl.body):
                            st = i64_of(sl.induction_variable)
                            bs = _gep(b, _muli(st, bstride))
                            kl = scf.ForOp(c0, c8, c1, [sl.inner_iter_args[0]])
                            with ir.InsertionPoint(kl.body):
                                k = i64_of(kl.induction_variable)
                                ai = _addi(
                                    _muli(st, fn.const(i64, 64)),
                                    _addi(_muli(r, fn.const(i64, 8)), k),
                                )
                                bi = _addi(
                                    _muli(j, fn.const(i64, 64)),
                                    _addi(_muli(c, fn.const(i64, 8)), k),
                                )
                                acc = _fma(
                                    f16_at(a, ai),
                                    f16_at(bs, bi),
                                    kl.inner_iter_args[0],
                                )
                                scf.YieldOp([acc])
                            scf.YieldOp([kl.results[0]])
                        at = _addi(
                            _muli(j, fn.const(i64, 64)),
                            _addi(_muli(r, fn.const(i64, 8)), c),
                        )
                        llvm.StoreOp(
                            sl.results[0],
                            _gep(out, _muli(at, fn.const(i64, 4))),
                            alignment=4,
                        )
                        scf.YieldOp([])
                    scf.YieldOp([])
                scf.YieldOp([])
        else:
            zero = fn.const(v4f, 0.0)
            sl = scf.ForOp(c0, n, c1, [zero] * 8)
            with ir.InsertionPoint(sl.body):
                st = arith.IndexCastOp(i64, sl.induction_variable).result
                av = llvm.LoadOp(
                    v4h, _gep(a, _muli(st, fn.const(i64, 128))), alignment=2
                ).result
                bv = llvm.LoadOp(
                    v32h, _gep(b, _muli(st, bstride)), alignment=2
                ).result
                accs = []
                for j, acc in enumerate(sl.inner_iter_args):
                    bj = vector.ScalableExtractOp(v4h, bv, 4 * j).result
                    accs.append(
                        ir.Operation.create(
                            "ime.intr.vfmadot",
                            results=[v4f],
                            operands=[acc, av, bj],
                        ).result
                    )
                scf.YieldOp(accs)
            for j, acc in enumerate(sl.results):
                llvm.StoreOp(
                    acc, _gep(out, fn.const(i64, 256 * j)), alignment=4
                )
        func.ReturnOp([])


def _attn_prefill_ime_fn(ty, spec):
    """Prefill attention on the matrix engine (spec["ime"]): RoPE and the KV
    cache update as in _attn_fn, the fp16 packing of the keys 0 .. len - 1
    in parallel over (KV head, range of key blocks), then in parallel over
    (head, 8 query rows) S = Q K^T, the causal softmax and O = P V with the
    matrix loops of _attn_mma_fns."""
    m, h, kvh, d, ctx = (
        spec["m"],
        spec["heads"],
        spec["kv_heads"],
        spec["dim"],
        spec["ctx"],
    )
    assert m % 8 == 0 and d % ATTN_IME_DIMS == 0, spec
    assert ctx % ATTN_IME_KEYS == 0, spec
    kbs = ctx // 8  # key blocks per KV head
    hd = h * d  # row stride of q and o
    half = d // 2  # RoPE halves
    fn, a, outs = _attn_fn(ty, spec)
    i1, i32, i64, f16, f32 = ty.i1, ty.i32, ty.i64, ty.f16, ty.f32
    c0, c1 = fn.idx(0), fn.idx(1)
    v64f, v64i = _vec(64, f32), _vec(64, i32)
    vhf, vhh = _vec(half, f32), _vec(half, f16)
    f0 = fn.const(f32, 0.0)

    def i64_of(v):
        return arith.IndexCastOp(i64, v).result

    with ir.InsertionPoint(fn.entry):
        length = _addi(a["start"], fn.idx(m))
        nkb = _divui(_addi(length, fn.idx(7)), fn.idx(8))
        # the packed operands; K as i64 (4 f16 each) for 64-bit scatters
        kpk = _alloc(_memref([kvh * kbs * d * 2], i64))
        vpk = _alloc(_memref([kvh * kbs * d * 8], f16))
        # K row: i64 element e (dimensions 4e .. 4e + 3) goes to chunk e / 2,
        # half e % 2 of a key; V row: dimension i to 8i
        k_idx = _const_vec(
            _vec(d // 4, i32),
            [(e // 2) * kbs * 16 + e % 2 for e in range(d // 4)],
        )
        v_idx = _const_vec(_vec(d, i32), [8 * i for i in range(d)])
        k_mask = fn.const(_vec(d // 4, i1), 1)
        v_mask = fn.const(_vec(d, i1), 1)
        zero_row = fn.const(_vec(d, f16), 0.0)
        len32 = arith.IndexCastOp(i32, length).result
        body, (kh, part) = _parallel(fn, [fn.idx(kvh), fn.idx(8)])
        with ir.InsertionPoint(body):
            per = _divui(_addi(nkb, fn.idx(7)), fn.idx(8))
            kb0 = arith.MinUIOp(_muli(part, per), nkb).result
            kb1 = arith.MinUIOp(_addi(kb0, per), nkb).result
            bl = scf.ForOp(kb0, kb1, c1)
            with ir.InsertionPoint(bl.body):
                kb = bl.induction_variable
                for k in range(8):
                    key = _addi(_muli(kb, fn.idx(8)), fn.idx(k))
                    inside = arith.CmpIOp(
                        arith.CmpIPredicate.ult,
                        arith.IndexCastOp(i32, key).result,
                        len32,
                    ).result
                    rows = []
                    for cache in ("kc", "vc"):
                        row = _read(
                            _vec(d, f32), a[cache], [c0, kh, key, c0], f0
                        )
                        row = arith.TruncFOp(_vec(d, f16), row).result
                        rows.append(
                            arith.SelectOp(inside, row, zero_row).result
                        )
                    k_at = _addi(
                        _muli(kh, fn.idx(kbs * d * 2)),
                        _addi(_muli(kb, fn.idx(16)), fn.idx(2 * k)),
                    )
                    k64 = vector.BitCastOp(_vec(d // 4, i64), rows[0]).result
                    vector.ScatterOp(None, kpk, [k_at], k_idx, k_mask, k64)
                    v_at = _addi(
                        _muli(kh, fn.idx(kbs * d * 8)),
                        _addi(_muli(kb, fn.idx(d * 8)), fn.idx(k)),
                    )
                    vector.ScatterOp(None, vpk, [v_at], v_idx, v_mask, rows[1])
                scf.YieldOp([])
            scf.ReduceOp([], 0)

        o_flat = memref.CollapseShapeOp(
            _memref([m * hd], f32), a["o"], [[0, 1]]
        ).result
        kp_base, vp_base = _ptr_i64(ty, kpk), _ptr_i64(ty, vpk)
        lanes = range(64)
        row_of = _const_vec(v64i, [i // 8 for i in lanes])
        col_of = _const_vec(v64i, [i % 8 for i in lanes])
        o_idx = _const_vec(v64i, [(i // 8) * hd + i % 8 for i in lanes])
        # Q, per RoPE half of a row: i64 element e goes to chunk e / 2 of the
        # half, half e % 2 of the row's 8 dimensions
        q_idx = _const_vec(
            _vec(d // 8, i32), [(e // 2) * 16 + e % 2 for e in range(d // 8)]
        )
        q_mask = fn.const(_vec(d // 8, i1), 1)
        o_mask = fn.const(_vec(64, i1), 1)
        neg_inf = fn.const(v64f, float("-inf"))
        zero64 = fn.const(v64f, 0.0)
        scale = fn.const(vhf, spec["scale"])

        def per_row(v, op):
            """op over lanes 8r .. 8r + 7 of v, in each of them."""
            for by in (4, 2, 1):
                moved = [i + by if i + by < 64 else i for i in lanes]
                v = op(v, vector.ShuffleOp(v, v, moved).result)
            return vector.ShuffleOp(v, v, [i & ~7 for i in lanes]).result

        def vmax(x, y):
            return arith.MaximumFOp(x, y).result

        body, (hh, rb) = _parallel(fn, [fn.idx(h), fn.idx(m // 8)])
        with ir.InsertionPoint(body):
            kh = _divui(hh, fn.idx(h // kvh))
            r0 = _muli(rb, fn.idx(8))
            p0 = _addi(a["start"], r0)
            qp = memref.AllocaOp(_memref([d * 2], i64), [], [], alignment=128)
            ob = memref.AllocaOp(_memref([512], f32), [], [], alignment=128)
            qp, ob = qp.result, ob.result
            s = _alloc(_memref([kbs * 64], f32))
            pb = _alloc(_memref([kbs * 64], f16))
            # Q: RoPE, scale, fp16 A operands qp[dc][8r + dd]
            col = _muli(hh, fn.idx(d))
            for r in range(8):
                row = _addi(r0, fn.idx(r))
                qa = _read(vhf, a["q"], [row, col], f0)
                qb = _read(vhf, a["q"], [row, _addi(col, fn.idx(half))], f0)
                cv = vector.LoadOp(vhf, a["cs"], [row, c0]).result
                sv = vector.LoadOp(vhf, a["sn"], [row, c0]).result
                lo = _fma(qa, cv, arith.NegFOp(_mulf(qb, sv)).result)
                hi = _fma(qb, cv, _mulf(qa, sv))
                for part, val in enumerate((lo, hi)):
                    val = arith.TruncFOp(vhh, _mulf(val, scale)).result
                    q64 = vector.BitCastOp(_vec(d // 8, i64), val).result
                    at = fn.idx(part * d + 2 * r)
                    vector.ScatterOp(None, qp, [at], q_idx, q_mask, q64)
            # S = Q K^T, 8 key blocks per call
            kh64 = i64_of(kh)
            kp_h = _addi(kp_base, _muli(kh64, fn.const(i64, kbs * d * 16)))
            vp_h = _addi(vp_base, _muli(kh64, fn.const(i64, kbs * d * 16)))
            qp_i, s_i = _ptr_i64(ty, qp), _ptr_i64(ty, s)
            groups = _divui(_addi(nkb, fn.idx(7)), fn.idx(8))
            gl = scf.ForOp(c0, groups, c1)
            with ir.InsertionPoint(gl.body):
                g = i64_of(gl.induction_variable)
                func.CallOp(
                    [],
                    ATTN_QK_FN,
                    [
                        qp_i,
                        _addi(kp_h, _muli(g, fn.const(i64, 8 * 128))),
                        _addi(s_i, _muli(g, fn.const(i64, 8 * 256))),
                        fn.const(i64, d // 8),
                        fn.const(i64, kbs * 128),
                    ],
                )
                scf.YieldOp([])
            # softmax of row r over the keys <= p0 + r
            pos = _addi(_bcast(v64i, arith.IndexCastOp(i32, p0).result), row_of)

            def visible(kb):
                first = arith.IndexCastOp(i32, _muli(kb, fn.idx(8))).result
                key = _addi(_bcast(v64i, first), col_of)
                return arith.CmpIOp(arith.CmpIPredicate.ule, key, pos).result

            ml = scf.ForOp(c0, nkb, c1, [neg_inf])
            with ir.InsertionPoint(ml.body):
                kb = ml.induction_variable
                sv = vector.LoadOp(v64f, s, [_muli(kb, fn.idx(64))]).result
                mx = ml.inner_iter_args[0]
                new = arith.SelectOp(visible(kb), vmax(mx, sv), mx).result
                scf.YieldOp([new])
            mx = per_row(ml.results[0], vmax)
            ll = scf.ForOp(c0, nkb, c1, [zero64])
            with ir.InsertionPoint(ll.body):
                kb = ll.induction_variable
                at = [_muli(kb, fn.idx(64))]
                sv = vector.LoadOp(v64f, s, at).result
                ev = _exp(fn, ty, _subf(sv, mx), 64)
                ev = arith.SelectOp(visible(kb), ev, zero64).result
                vector.StoreOp(arith.TruncFOp(_vec(64, f16), ev).result, pb, at)
                scf.YieldOp([_addf(ll.inner_iter_args[0], ev)])
            total = per_row(ll.results[0], _addf)
            inv = _divf(fn.const(v64f, 1.0), total)
            # lse of the 8 rows (not used by the model)
            firsts = [8 * i for i in range(8)]
            lse = _addf(
                math.LogOp(
                    vector.ShuffleOp(total, total, firsts).result
                ).result,
                vector.ShuffleOp(mx, mx, firsts).result,
            )
            vector.StoreOp(lse, a["lse"], [c0, hh, r0])
            # O = P V / l, 64 dimensions per call
            pb_i, ob_i = _ptr_i64(ty, pb), _ptr_i64(ty, ob)
            for dg in range(d // ATTN_IME_DIMS):
                func.CallOp(
                    [],
                    ATTN_PV_FN,
                    [
                        pb_i,
                        _addi(vp_h, fn.const(i64, dg * 1024)),
                        ob_i,
                        i64_of(nkb),
                        fn.const(i64, d * 16),
                    ],
                )
                for j in range(8):
                    ov = vector.LoadOp(v64f, ob, [fn.idx(64 * j)]).result
                    at = _addi(
                        _muli(r0, fn.idx(hd)),
                        _addi(col, fn.idx(ATTN_IME_DIMS * dg + 8 * j)),
                    )
                    vector.ScatterOp(
                        None, o_flat, [at], o_idx, o_mask, _mulf(ov, inv)
                    )
            memref.DeallocOp(pb)
            memref.DeallocOp(s)
            scf.ReduceOp([], 0)
        memref.DeallocOp(vpk)
        memref.DeallocOp(kpk)
        _attn_epilogue(fn, a, outs)


def _declare(ty, name, types, results=()):
    """A private declaration of a function defined in another module (or in
    the runtime)."""
    op = func.FuncOp(name, ir.FunctionType.get(types, list(results)))
    op.attributes["sym_visibility"] = ir.StringAttr.get("private")


# Hyper-connection and convolution kernels: columns per vector (one f32
# register at VLEN 1024).
HC_VW = 32


def _eps_name(eps: float) -> str:
    """eps as a part of a symbol name: 1e-06 -> 1em06."""
    return repr(float(eps)).replace(".", "p").replace("-", "m").replace("+", "")


def gdr_spec(m, hk, hv, dk, dv, threads, eps, keep_state=False) -> dict:
    """The gated delta rule of a linear-attention layer and the gated
    RMSNorm of its output (buddy::gated_delta_rule, frontend
    linear_attention.py) over m tokens."""
    spec = {
        "name": f"k3_gdr_m{m}_hk{hk}_hv{hv}_dk{dk}_dv{dv}_e{_eps_name(eps)}",
        "kind": "gdr",
        "m": m,
        "hk": hk,
        "hv": hv,
        "dk": dk,
        "dv": dv,
        "eps": eps,
        "threads": threads,
    }
    if keep_state:
        spec["name"] += "_keep"
        spec["keep_state"] = True
    return spec


def gdr_commit_spec(m, hk, hv, dk, dv, threads) -> dict:
    """Update the recurrent state for the accepted prefix of m rows."""
    return {
        "name": f"k3_gdrc_m{m}_hk{hk}_hv{hv}_dk{dk}_dv{dv}",
        "kind": "gdrc",
        "m": m,
        "hk": hk,
        "hv": hv,
        "dk": dk,
        "dv": dv,
        "threads": threads,
    }


def _gdr_fn(ty, spec):
    _gdr_recurrence(ty, spec, commit=False)


def _gdr_commit_fn(ty, spec):
    """Apply accepted verification rows to the gated delta recurrent state."""
    _gdr_recurrence(ty, spec, commit=True)


def _gdr_recurrence(ty, spec, commit):
    """The gated delta rule (frontend linear_attention.py) with the state
    S [1, hv, dk, dv] updated in place:

      args q, k [m, hk * dk], v [m, hv * dv], g, beta [m, hv], S,
           z [m, hv * dv], norm weight [dv]
      -> o [m, hv * dv], S

    The value heads are the work items (spread over the threads); a head
    runs its tokens in order. For token t, with qn / kn the L2-normalized
    q / k of the head's key head (qn scaled by dk^-1/2) and e = exp(g):

      pass 1: S[i] = e S[i], u += kn[i] S[i]           (rows i of S, dv wide)
      delta = beta (v - u)
      pass 2: S[i] += kn[i] delta, o += qn[i] S[i]

    One pass over S per token: the pass 2 of token t with the pass 1 of
    token t + 1 (the same arithmetic per element, in the same order). qn /
    kn are kept per head in scratch rows (the current token's and the
    next's), read as scalars. The output
    o of each head is then RMS-normalized, scaled by the norm weight and by
    sigmoid(z) (the gated RMSNorm of the layer).

    Verification keeps the decay and updates in per-head scratch and only
    returns o. Commit skips the output work and runs the accepted prefix."""
    m, hk, hv, dk, dv = (spec[x] for x in ("m", "hk", "hv", "dk", "dv"))
    keep_state = spec.get("keep_state", False)
    rep = hv // hk
    assert hv % hk == 0 and dk % G == 0 and dv % G == 0, spec
    out = _memref([m, hv * dv], ty.f32)
    sres = _memref([1, hv, dk, dv], ty.f32)
    if commit:
        count = _memref([ir.ShapedType.get_dynamic_size()], ty.i64)
        fn = _Fn(spec["name"], [ty.mat] * 4 + [ty.cache, count], [])
        k, v, g, beta, st, nv = fn.args
    else:
        fn = _Fn(
            spec["name"],
            [ty.mat, ty.mat, ty.mat, ty.mat, ty.mat, ty.cache, ty.mat, ty.row],
            [out] if keep_state else [out, sres],
        )
        q, k, v, g, beta, st, z, nw = fn.args
    vk, vv = _vec(dk, ty.f32), _vec(dv, ty.f32)
    f0 = fn.const(ty.f32, 0.0)
    entry = fn.entry
    if commit:
        with ir.InsertionPoint(entry):
            n0 = fn.const(ty.i64, 0)
            n = memref.LoadOp(nv, [fn.idx(0)]).result
            n = arith.MaxSIOp(n, n0).result
            n = arith.MinSIOp(n, fn.const(ty.i64, m)).result
            positive = arith.CmpIOp(arith.CmpIPredicate.sgt, n, n0).result
            rows = arith.IndexCastOp(ty.index, n).result
            entry = scf.IfOp(positive).then_block
    with ir.InsertionPoint(entry):
        if not commit:
            o = _alloc(out)
            qs = _alloc(_memref([hv, 2, dk], ty.f32))
        ks = _alloc(_memref([hv, 2, dk], ty.f32))
        body, (h,) = _parallel(fn, [fn.idx(hv)])
        head = body
        if keep_state:
            with ir.InsertionPoint(body):
                head = memref.AllocaScopeOp([]).bodyRegion.blocks.append()
        with ir.InsertionPoint(head):
            if keep_state:
                scratch = memref.AllocaOp(
                    _memref([dk, dv], ty.f32), [], [], alignment=128
                ).result
            kh = _divui(h, fn.idx(rep))
            kcol = _muli(kh, fn.idx(dk))
            vcol = _muli(h, fn.idx(dv))

            def l2(src, t, scale):
                x = _read(vk, src, [t, kcol], f0)
                ss = _reduce(ty.f32, "add", _mulf(x, x), reassoc=True)
                r = math.RsqrtOp(_addf(ss, fn.const(ty.f32, 1e-6))).result
                if scale != 1.0:
                    r = _mulf(r, fn.const(ty.f32, scale))
                return _mulf(x, _bcast(vk, r))

            def prepare(t, slot):
                """qn / kn of token t into scratch slot `slot`; its decay."""
                if not commit:
                    vector.StoreOp(l2(q, t, dk**-0.5), qs, [h, slot, fn.idx(0)])
                vector.StoreOp(l2(k, t, 1.0), ks, [h, slot, fn.idx(0)])
                return _bcast(
                    vv, math.ExpOp(memref.LoadOp(g, [t, h]).result).result
                )

            def kq(slot, i, src):
                return _bcast(vv, memref.LoadOp(src, [h, slot, i]).result)

            def state_at(i):
                return [fn.idx(0), h, i, fn.idx(0)]

            def work_at(i):
                return [i, fn.idx(0)] if keep_state else state_at(i)

            work = scratch if keep_state else st

            def pass1(slot, ev):
                """S[i] = e S[i], u += kn[i] S[i]."""
                p1 = scf.ForOp(
                    fn.idx(0), fn.idx(dk), fn.idx(1), [fn.const(vv, 0.0)]
                )
                with ir.InsertionPoint(p1.body):
                    i = p1.induction_variable
                    row = _mulf(_read(vv, st, state_at(i), f0), ev)
                    _write(row, work, work_at(i))
                    scf.YieldOp(
                        [_fma(kq(slot, i, ks), row, p1.inner_iter_args[0])]
                    )
                return p1.results[0]

            def finish(t, ov):
                """The gated RMSNorm of the head's output of token t."""
                ss = _reduce(ty.f32, "add", _mulf(ov, ov), reassoc=True)
                rinv = math.RsqrtOp(
                    _addf(
                        _divf(ss, fn.const(ty.f32, float(dv))),
                        fn.const(ty.f32, spec["eps"]),
                    )
                ).result
                ov = _mulf(
                    _mulf(ov, _bcast(vv, rinv)), _read(vv, nw, [fn.idx(0)], f0)
                )
                ov = _mulf(
                    ov, _sigmoid(fn, ty, _read(vv, z, [t, vcol], f0), dv)
                )
                vector.StoreOp(ov, o, [t, vcol])

            def delta_of(t, u):
                bt = _bcast(vv, memref.LoadOp(beta, [t, h]).result)
                return _mulf(_subf(_read(vv, v, [t, vcol], f0), u), bt)

            # token 0's pass 1; then per token t its pass 2 fused with the
            # pass 1 of token t + 1 (one pass over S per token: each row
            # updated, read into o, decayed and read into the next u, the
            # same arithmetic in the same order), the last token's pass 2
            # alone
            u0 = pass1(fn.idx(0), prepare(fn.idx(0), fn.idx(0)))
            last = _subi(rows, fn.idx(1)) if commit else fn.idx(m - 1)
            tl = scf.ForOp(fn.idx(0), last, fn.idx(1), [u0])
            with ir.InsertionPoint(tl.body):
                t = tl.induction_variable
                cur = arith.RemUIOp(t, fn.idx(2)).result
                nxt = _subi(fn.idx(1), cur)
                delta = delta_of(t, tl.inner_iter_args[0])
                ev = prepare(_addi(t, fn.idx(1)), nxt)
                p2 = scf.ForOp(
                    fn.idx(0),
                    fn.idx(dk),
                    fn.idx(1),
                    [fn.const(vv, 0.0)] * (1 if commit else 2),
                )
                with ir.InsertionPoint(p2.body):
                    i = p2.induction_variable
                    at = work_at(i)
                    row = _fma(kq(cur, i, ks), delta, _read(vv, work, at, f0))
                    output = []
                    if not commit:
                        output.append(
                            _fma(kq(cur, i, qs), row, p2.inner_iter_args[0])
                        )
                    row = _mulf(row, ev)
                    _write(row, work, at)
                    un = _fma(kq(nxt, i, ks), row, p2.inner_iter_args[-1])
                    scf.YieldOp([*output, un])
                if not commit:
                    finish(t, p2.results[0])
                scf.YieldOp([p2.results[-1]])
            lslot = (
                arith.RemUIOp(last, fn.idx(2)).result
                if commit
                else fn.idx((m - 1) % 2)
            )
            delta = delta_of(last, tl.results[0])
            p2 = scf.ForOp(
                fn.idx(0),
                fn.idx(dk),
                fn.idx(1),
                [] if commit else [fn.const(vv, 0.0)],
            )
            with ir.InsertionPoint(p2.body):
                i = p2.induction_variable
                at = work_at(i)
                row = _fma(kq(lslot, i, ks), delta, _read(vv, work, at, f0))
                if not keep_state:
                    _write(row, work, at)
                output = []
                if not commit:
                    output.append(
                        _fma(kq(lslot, i, qs), row, p2.inner_iter_args[0])
                    )
                scf.YieldOp(output)
            if not commit:
                finish(last, p2.results[0])
            if keep_state:
                memref.AllocaScopeReturnOp([])
        with ir.InsertionPoint(body):
            scf.ReduceOp([], 0)
        memref.DeallocOp(ks)
        if commit:
            scf.YieldOp([])
        else:
            memref.DeallocOp(qs)
            func.ReturnOp(
                [o] if keep_state else [o, memref.CastOp(sres, st).result]
            )
    if commit:
        with ir.InsertionPoint(fn.entry):
            func.ReturnOp([])


def _sigmoid(fn, ty, x, lanes):
    """sigmoid(x) = 1 / (1 + exp(-x)) for vector<lanes x f32>."""
    vf = _vec(lanes, ty.f32)
    one = fn.const(vf, 1.0)
    return _divf(one, _addf(one, _exp(fn, ty, arith.NegFOp(x).result, lanes)))


# Narrow f32 Linears (_narrow_fn): rows per work item.
NARROW_RB = 8


def narrow_spec(m, k, ns, threads) -> dict:
    """f32 rows x [m, k] times f32 weights [k, n] for each n of ns, the
    weights concatenated, each padded to whole vectors of HC_VW columns
    (k3_w4_rewrite rewrite_narrow): one output [m, n] per weight."""
    return {
        "name": f"k3_narrow_m{m}_k{k}_n{'_'.join(str(n) for n in ns)}",
        "kind": "narrow",
        "m": m,
        "k": k,
        "ns": list(ns),
        "threads": threads,
    }


def _narrow_split(spec):
    """(rows per work item, parts of K): items of NARROW_RB rows (all the
    rows when m is not a multiple), and K split into parts so that there
    are about `threads` items (one row: one part of K per thread)."""
    m, k, threads = spec["m"], spec["k"], spec["threads"]
    rb = NARROW_RB if m % NARROW_RB == 0 else m
    ks = max(1, threads // (m // rb))
    while k % ks:
        ks -= 1
    return rb, ks


def _narrow_fn(ty, spec):
    """y_i = x W_i for each weight of _narrow_spec. A work item multiplies
    its rows by its part of K, one weight row (all the columns) at a time;
    with K split, the parts are added up after the parallel loop."""
    m, k, ns = spec["m"], spec["k"], spec["ns"]
    pads = [n + (-n % HC_VW) for n in ns]
    nv = sum(pads) // HC_VW
    starts = [sum(pads[:i]) for i in range(len(ns))]
    rb, ks = _narrow_split(spec)
    kc = k // ks
    outs = [_memref([m, n], ty.f32) for n in ns]
    fn = _Fn(spec["name"], [ty.mat, ty.mat], outs)
    x, w = fn.args
    vf = _vec(HC_VW, ty.f32)
    f0 = fn.const(ty.f32, 0.0)
    inb = ir.ArrayAttr.get([ir.BoolAttr.get(False)])

    def store(v, row, j):
        """Vector j of the concatenated columns into its output (the
        columns past n of a padded vector are not written)."""
        i = max(i for i in range(len(ns)) if starts[i] <= j * HC_VW)
        vector.TransferWriteOp(
            None,
            v,
            ys[i],
            [row, fn.idx(j * HC_VW - starts[i])],
            ir.AffineMap.get_minor_identity(2, 1),
            inb,
        )

    with ir.InsertionPoint(fn.entry):
        ys = [_alloc(o) for o in outs]
        part = _alloc(_memref([ks, m, nv * HC_VW], ty.f32)) if ks > 1 else None
        body, (it,) = _parallel(fn, [fn.idx(m // rb * ks)])
        with ir.InsertionPoint(body):
            kp = arith.RemUIOp(it, fn.idx(ks)).result
            r0 = _muli(_divui(it, fn.idx(ks)), fn.idx(rb))
            k0 = _muli(kp, fn.idx(kc))
            loop = scf.ForOp(
                fn.idx(0),
                fn.idx(kc),
                fn.idx(1),
                [fn.const(vf, 0.0)] * (rb * nv),
            )
            with ir.InsertionPoint(loop.body):
                kk = _addi(k0, loop.induction_variable)
                wv = [
                    vector.LoadOp(vf, w, [kk, fn.idx(j * HC_VW)]).result
                    for j in range(nv)
                ]
                acc = list(loop.inner_iter_args)
                new = []
                for r in range(rb):
                    xr = memref.LoadOp(x, [_addi(r0, fn.idx(r)), kk]).result
                    xs = _bcast(vf, xr)
                    new += [_fma(xs, wv[j], acc[r * nv + j]) for j in range(nv)]
                scf.YieldOp(new)
            for r in range(rb):
                row = _addi(r0, fn.idx(r))
                for j in range(nv):
                    v = loop.results[r * nv + j]
                    if part is None:
                        store(v, row, j)
                    else:
                        vector.StoreOp(v, part, [kp, row, fn.idx(j * HC_VW)])
            scf.ReduceOp([], 0)
        if part is not None:
            rl = scf.ForOp(fn.idx(0), fn.idx(m), fn.idx(1))
            with ir.InsertionPoint(rl.body):
                row = rl.induction_variable
                for j in range(nv):
                    col = fn.idx(j * HC_VW)
                    s = vector.LoadOp(vf, part, [fn.idx(0), row, col]).result
                    for p in range(1, ks):
                        s = _addf(
                            s,
                            vector.LoadOp(
                                vf, part, [fn.idx(p), row, col]
                            ).result,
                        )
                    store(s, row, j)
                scf.YieldOp([])
            memref.DeallocOp(part)
        func.ReturnOp(ys)


def grms_spec(m, groups, h, eps, threads) -> dict:
    """buddy::group_rms_norm (frontend hyper_connection.py): m rows of
    `groups` groups of h values."""
    return {
        "name": f"k3_grms_m{m}_g{groups}_h{h}_e{_eps_name(eps)}",
        "kind": "grms",
        "m": m,
        "groups": groups,
        "h": h,
        "eps": eps,
        "threads": threads,
    }


def _grms_fn(ty, spec):
    """y = x * rsqrt(mean(x^2 over each group of h) + eps) * w, the (row,
    group) pairs spread over the threads."""
    m, groups, h = spec["m"], spec["groups"], spec["h"]
    assert h % HC_VW == 0, spec
    out = _memref([m, groups * h], ty.f32)
    fn = _Fn(spec["name"], [ty.mat, ty.row], [out])
    x, w = fn.args
    vf = _vec(HC_VW, ty.f32)
    f0 = fn.const(ty.f32, 0.0)
    with ir.InsertionPoint(fn.entry):
        y = _alloc(out)
        body, (it,) = _parallel(fn, [fn.idx(m * groups)])
        with ir.InsertionPoint(body):
            r = _divui(it, fn.idx(groups))
            c0 = _muli(arith.RemUIOp(it, fn.idx(groups)).result, fn.idx(h))
            ss = scf.ForOp(
                fn.idx(0), fn.idx(h // HC_VW), fn.idx(1), [fn.const(vf, 0.0)]
            )
            with ir.InsertionPoint(ss.body):
                c = _addi(c0, _muli(ss.induction_variable, fn.idx(HC_VW)))
                xv = _read(vf, x, [r, c], f0)
                scf.YieldOp([_fma(xv, xv, ss.inner_iter_args[0])])
            total = _reduce(ty.f32, "add", ss.results[0], reassoc=True)
            rinv = math.RsqrtOp(
                _addf(
                    _divf(total, fn.const(ty.f32, float(h))),
                    fn.const(ty.f32, spec["eps"]),
                )
            ).result
            rv = _bcast(vf, rinv)
            sl = scf.ForOp(fn.idx(0), fn.idx(h // HC_VW), fn.idx(1))
            with ir.InsertionPoint(sl.body):
                c = _addi(c0, _muli(sl.induction_variable, fn.idx(HC_VW)))
                xv = _mulf(_read(vf, x, [r, c], f0), rv)
                vector.StoreOp(_mulf(xv, _read(vf, w, [c], f0)), y, [r, c])
                scf.YieldOp([])
            scf.ReduceOp([], 0)
        func.ReturnOp([y])


def hcmix_spec(m, groups, h, inject, threads) -> dict:
    """buddy::hc_mix / hc_mix_inject (frontend hyper_connection.py)."""
    return {
        "name": f"k3_hcmix_m{m}_g{groups}_h{h}" + ("_inj" if inject else ""),
        "kind": "hcmix",
        "m": m,
        "groups": groups,
        "h": h,
        "inject": inject,
        "threads": threads,
    }


def _hcmix_fn(ty, spec):
    """mixed[r, c] = mean over g of sigmoid(up[r, g h + c]) normed[r, g h + c],
    the (row, slice of column tiles) pairs spread over the threads; with
    "inject", also inject[r, j] = 2 sigmoid(sum_k normed[r, k] winj[j, k] /
    groups): each slice reduces its part of the dot products into a scratch
    array, which a loop over the rows sums. Many rows: _hcmix_rows."""
    m, groups, h, inj = spec["m"], spec["groups"], spec["h"], spec["inject"]
    assert h % HC_VW == 0, spec
    tiles = h // HC_VW
    outs = [_memref([m, h], ty.f32)]
    args = [ty.mat, ty.mat]
    if inj:
        outs.append(_memref([m, groups], ty.f32))
        args.append(ty.mat)
    fn = _Fn(spec["name"], args, outs)
    up, nx = fn.args[:2]
    vf = _vec(HC_VW, ty.f32)
    f0 = fn.const(ty.f32, 0.0)
    if m >= 4 * spec["threads"]:
        _hcmix_rows(fn, ty, spec, outs)
        return
    # few rows: each row's tiles in one slice per thread, the inject dot
    # products summed in vectors along a slice and reduced once per slice;
    # the slices' sums then added serially
    threads = spec["threads"]
    slices = max(1, min(threads, tiles))
    with ir.InsertionPoint(fn.entry):
        mixed = _alloc(outs[0])
        if inj:
            winj = fn.args[2]
            # the output before the scratch, which the arena can then take
            # back
            injv = _alloc(outs[1])
            part = _alloc(_memref([m, slices, groups], ty.f32))
        body, (it,) = _parallel(fn, [fn.idx(m * slices)])
        with ir.InsertionPoint(body):
            r = _divui(it, fn.idx(slices))
            sl = arith.RemUIOp(it, fn.idx(slices)).result
            t_lo = _divui(_muli(sl, fn.idx(tiles)), fn.idx(slices))
            t_hi = _divui(
                _muli(_addi(sl, fn.idx(1)), fn.idx(tiles)), fn.idx(slices)
            )
            tl = scf.ForOp(
                t_lo,
                t_hi,
                fn.idx(1),
                [fn.const(vf, 0.0)] * (groups if inj else 0),
            )
            with ir.InsertionPoint(tl.body):
                c = _muli(tl.induction_variable, fn.idx(HC_VW))
                acc = fn.const(vf, 0.0)
                dots = list(tl.inner_iter_args)
                for g in range(groups):
                    col = _addi(c, fn.idx(g * h))
                    nv = _read(vf, nx, [r, col], f0)
                    sg = _sigmoid(fn, ty, _read(vf, up, [r, col], f0), HC_VW)
                    acc = _fma(sg, nv, acc)
                    if inj:
                        for j in range(groups):
                            wv = _read(vf, winj, [fn.idx(j), col], f0)
                            dots[j] = _fma(nv, wv, dots[j])
                vector.StoreOp(
                    _mulf(acc, fn.const(vf, 1.0 / groups)), mixed, [r, c]
                )
                scf.YieldOp(dots)
            if inj:
                for j in range(groups):
                    memref.StoreOp(
                        _reduce(ty.f32, "add", tl.results[j], reassoc=True),
                        part,
                        [r, sl, fn.idx(j)],
                    )
            scf.ReduceOp([], 0)
        results = [mixed]
        if inj:
            rl = scf.ForOp(fn.idx(0), fn.idx(m), fn.idx(1))
            with ir.InsertionPoint(rl.body):
                r = rl.induction_variable
                for j in range(groups):
                    tot = memref.LoadOp(part, [r, fn.idx(0), fn.idx(j)]).result
                    for q in range(1, slices):
                        tot = _addf(
                            tot,
                            memref.LoadOp(
                                part, [r, fn.idx(q), fn.idx(j)]
                            ).result,
                        )
                    xs = _mulf(tot, fn.const(ty.f32, -1.0 / groups))
                    sg = _divf(
                        fn.const(ty.f32, 2.0),
                        _addf(fn.const(ty.f32, 1.0), math.ExpOp(xs).result),
                    )
                    memref.StoreOp(sg, injv, [r, fn.idx(j)])
                scf.YieldOp([])
            memref.DeallocOp(part)
            results.append(injv)
        func.ReturnOp(results)


def _hcmix_rows(fn, ty, spec, outs):
    """_hcmix_fn with one row per work item (many rows): the inject dot
    products summed in vectors along the row, reduced once each."""
    m, groups, h, inj = spec["m"], spec["groups"], spec["h"], spec["inject"]
    tiles = h // HC_VW
    up, nx = fn.args[:2]
    vf = _vec(HC_VW, ty.f32)
    f0 = fn.const(ty.f32, 0.0)
    with ir.InsertionPoint(fn.entry):
        mixed = _alloc(outs[0])
        injv = _alloc(outs[1]) if inj else None
        body, (r,) = _parallel(fn, [fn.idx(m)])
        with ir.InsertionPoint(body):
            # two passes over the row (fewer live vectors: no spills)
            ml = scf.ForOp(fn.idx(0), fn.idx(tiles), fn.idx(1))
            with ir.InsertionPoint(ml.body):
                c = _muli(ml.induction_variable, fn.idx(HC_VW))
                acc = fn.const(vf, 0.0)
                for g in range(groups):
                    col = _addi(c, fn.idx(g * h))
                    nv = _read(vf, nx, [r, col], f0)
                    sg = _sigmoid(fn, ty, _read(vf, up, [r, col], f0), HC_VW)
                    acc = _fma(sg, nv, acc)
                vector.StoreOp(
                    _mulf(acc, fn.const(vf, 1.0 / groups)), mixed, [r, c]
                )
                scf.YieldOp([])
            tl = scf.ForOp(
                fn.idx(0),
                fn.idx(groups * tiles if inj else 0),
                fn.idx(1),
                [fn.const(vf, 0.0)] * (groups if inj else 0),
            )
            with ir.InsertionPoint(tl.body):
                col = _muli(tl.induction_variable, fn.idx(HC_VW))
                nv = _read(vf, nx, [r, col], f0)
                dots = (
                    [
                        _fma(
                            nv,
                            _read(vf, fn.args[2], [fn.idx(j), col], f0),
                            tl.inner_iter_args[j],
                        )
                        for j in range(groups)
                    ]
                    if inj
                    else []
                )
                scf.YieldOp(dots)
            if inj:
                for j in range(groups):
                    tot = _reduce(ty.f32, "add", tl.results[j], reassoc=True)
                    xs = _mulf(tot, fn.const(ty.f32, -1.0 / groups))
                    sg = _divf(
                        fn.const(ty.f32, 2.0),
                        _addf(fn.const(ty.f32, 1.0), math.ExpOp(xs).result),
                    )
                    memref.StoreOp(sg, injv, [r, fn.idx(j)])
            scf.ReduceOp([], 0)
        func.ReturnOp([mixed] + ([injv] if inj else []))


def hcpost_spec(m, groups, h, threads) -> dict:
    """buddy::hc_post (frontend hyper_connection.py)."""
    return {
        "name": f"k3_hcpost_m{m}_g{groups}_h{h}",
        "kind": "hcpost",
        "m": m,
        "groups": groups,
        "h": h,
        "threads": threads,
    }


def _hcpost_fn(ty, spec):
    """out[r, g h + c] = hyper[r, g h + c] + inject[r, g] y[r, c], the (row,
    column tile) pairs spread over the threads."""
    m, groups, h = spec["m"], spec["groups"], spec["h"]
    assert h % HC_VW == 0, spec
    tiles = h // HC_VW
    out = _memref([m, groups * h], ty.f32)
    fn = _Fn(spec["name"], [ty.mat, ty.mat, ty.mat], [out])
    hyper, y, inj = fn.args
    vf = _vec(HC_VW, ty.f32)
    f0 = fn.const(ty.f32, 0.0)
    with ir.InsertionPoint(fn.entry):
        o = _alloc(out)
        body, (it,) = _parallel(fn, [fn.idx(m * tiles)])
        with ir.InsertionPoint(body):
            r = _divui(it, fn.idx(tiles))
            c = _muli(arith.RemUIOp(it, fn.idx(tiles)).result, fn.idx(HC_VW))
            yv = _read(vf, y, [r, c], f0)
            for g in range(groups):
                col = _addi(c, fn.idx(g * h))
                s = _bcast(vf, memref.LoadOp(inj, [r, fn.idx(g)]).result)
                vector.StoreOp(
                    _fma(s, yv, _read(vf, hyper, [r, col], f0)), o, [r, col]
                )
            scf.ReduceOp([], 0)
        func.ReturnOp([o])


def hcpg_spec(m, groups, h, eps, threads) -> dict:
    """hc_post followed by the group RMSNorm of its result (k3_w4_rewrite
    fuse_hcpost_grms)."""
    return {
        "name": f"k3_hcpg_m{m}_g{groups}_h{h}_e{_eps_name(eps)}",
        "kind": "hcpg",
        "m": m,
        "groups": groups,
        "h": h,
        "eps": eps,
        "threads": threads,
    }


def _hcpg_fn(ty, spec):
    """out = hyper + inject[:, g] y on each group g (as _hcpost_fn), and
    normed = the group RMSNorm of out times w (as _grms_fn), the same
    arithmetic: one (row, group) per work item, out written and its squares
    summed in one pass, then normalized from the cache."""
    m, groups, h = spec["m"], spec["groups"], spec["h"]
    assert h % HC_VW == 0, spec
    out_t = _memref([m, groups * h], ty.f32)
    fn = _Fn(spec["name"], [ty.mat, ty.mat, ty.mat, ty.row], [out_t, out_t])
    hyper, y, inj, w = fn.args
    vf = _vec(HC_VW, ty.f32)
    f0 = fn.const(ty.f32, 0.0)
    nv = h // HC_VW
    with ir.InsertionPoint(fn.entry):
        out = _alloc(out_t)
        nrm = _alloc(out_t)
        body, (it,) = _parallel(fn, [fn.idx(m * groups)])
        with ir.InsertionPoint(body):
            r = _divui(it, fn.idx(groups))
            g = arith.RemUIOp(it, fn.idx(groups)).result
            c0 = _muli(g, fn.idx(h))
            sv = _bcast(vf, memref.LoadOp(inj, [r, g]).result)
            ss = scf.ForOp(
                fn.idx(0), fn.idx(nv), fn.idx(1), [fn.const(vf, 0.0)]
            )
            with ir.InsertionPoint(ss.body):
                i = _muli(ss.induction_variable, fn.idx(HC_VW))
                c = _addi(c0, i)
                hv = _fma(
                    sv, _read(vf, y, [r, i], f0), _read(vf, hyper, [r, c], f0)
                )
                vector.StoreOp(hv, out, [r, c])
                scf.YieldOp([_fma(hv, hv, ss.inner_iter_args[0])])
            total = _reduce(ty.f32, "add", ss.results[0], reassoc=True)
            rinv = math.RsqrtOp(
                _addf(
                    _divf(total, fn.const(ty.f32, float(h))),
                    fn.const(ty.f32, spec["eps"]),
                )
            ).result
            rv = _bcast(vf, rinv)
            nl = scf.ForOp(fn.idx(0), fn.idx(nv), fn.idx(1))
            with ir.InsertionPoint(nl.body):
                c = _addi(c0, _muli(nl.induction_variable, fn.idx(HC_VW)))
                xv = _mulf(vector.LoadOp(vf, out, [r, c]).result, rv)
                vector.StoreOp(_mulf(xv, _read(vf, w, [c], f0)), nrm, [r, c])
                scf.YieldOp([])
            scf.ReduceOp([], 0)
        func.ReturnOp([out, nrm])


def qknr_spec(m, hq, hkv, d, rot, eps, threads) -> dict:
    """buddy::qk_norm_rope (frontend cache_attention.py): m rows of hq
    query / gate heads and hkv key heads of d values, RoPE on the first rot
    dimensions of each head."""
    return {
        "name": f"k3_qknr_m{m}_hq{hq}_hkv{hkv}_d{d}_r{rot}_e{_eps_name(eps)}",
        "kind": "qknr",
        "m": m,
        "hq": hq,
        "hkv": hkv,
        "d": d,
        "rot": rot,
        "eps": eps,
        "threads": threads,
    }


def _qknr_fn(ty, spec):
    """q / sigmoid(gate) / k of buddy::qk_norm_rope, one (row, head) per
    work item: the head's RMSNorm (vectors of HC_VW), then rotate_half over
    its first rot values, read back in vectors of vr = min(HC_VW, rot / 2)
    values (the first rot / 2 pair with the next)."""
    m, hq, hkv, d = spec["m"], spec["hq"], spec["hkv"], spec["d"]
    rot = spec["rot"]
    vr = min(HC_VW, rot // 2)
    assert d % HC_VW == 0 and (rot // 2) % vr == 0 and rot <= d, spec
    nv, half = d // HC_VW, rot // 2 // vr
    vrf = _vec(vr, ty.f32)
    outs = [
        _memref([m, hq * d], ty.f32),
        _memref([m, hq * d], ty.f32),
        _memref([m, hkv * d], ty.f32),
    ]
    fn = _Fn(
        spec["name"], [ty.mat, ty.mat, ty.row, ty.row, ty.mat, ty.mat], outs
    )
    qg, kin, qn, kn, cs, sn = fn.args
    vf = _vec(HC_VW, ty.f32)
    f0 = fn.const(ty.f32, 0.0)
    with ir.InsertionPoint(fn.entry):
        q, gate, k = (_alloc(o) for o in outs)

        def head(r, src, c0, w, dst, d0):
            """Normalize and rotate the head at src[r, c0:] into dst[r, d0:]."""
            xs = [
                _read(vf, src, [r, _addi(c0, fn.idx(j * HC_VW))], f0)
                for j in range(nv)
            ]
            ss = _mulf(xs[0], xs[0])
            for x in xs[1:]:
                ss = _fma(x, x, ss)
            total = _reduce(ty.f32, "add", ss, reassoc=True)
            rinv = math.RsqrtOp(
                _addf(
                    _divf(total, fn.const(ty.f32, float(d))),
                    fn.const(ty.f32, spec["eps"]),
                )
            ).result
            rv = _bcast(vf, rinv)
            ys = [
                _mulf(_mulf(x, rv), _read(vf, w, [fn.idx(j * HC_VW)], f0))
                for j, x in enumerate(xs)
            ]
            for j, y in enumerate(ys):
                vector.StoreOp(y, dst, [r, _addi(d0, fn.idx(j * HC_VW))])
            xr = [
                vector.LoadOp(vrf, dst, [r, _addi(d0, fn.idx(j * vr))]).result
                for j in range(2 * half)
            ]
            for j in range(2 * half):
                other = xr[j + half] if j < half else xr[j - half]
                if j < half:
                    other = arith.NegFOp(other).result
                c = vector.LoadOp(vrf, cs, [r, fn.idx(j * vr)]).result
                s_ = vector.LoadOp(vrf, sn, [r, fn.idx(j * vr)]).result
                vector.StoreOp(
                    _fma(xr[j], c, _mulf(other, s_)),
                    dst,
                    [r, _addi(d0, fn.idx(j * vr))],
                )

        heads = hq + hkv
        body, (it,) = _parallel(fn, [fn.idx(m * heads)])
        with ir.InsertionPoint(body):
            r = _divui(it, fn.idx(heads))
            hh = arith.RemUIOp(it, fn.idx(heads)).result
            is_q = arith.CmpIOp(arith.CmpIPredicate.ult, hh, fn.idx(hq)).result
            branch = scf.IfOp(is_q, has_else=True)
            with ir.InsertionPoint(branch.then_block):
                c0 = _muli(hh, fn.idx(2 * d))
                d0 = _muli(hh, fn.idx(d))
                head(r, qg, c0, qn, q, d0)
                for j in range(nv):
                    g = _read(vf, qg, [r, _addi(c0, fn.idx(d + j * HC_VW))], f0)
                    vector.StoreOp(
                        _sigmoid(fn, ty, g, HC_VW),
                        gate,
                        [r, _addi(d0, fn.idx(j * HC_VW))],
                    )
                scf.YieldOp([])
            with ir.InsertionPoint(branch.else_block):
                d0 = _muli(_subi(hh, fn.idx(hq)), fn.idx(d))
                head(r, kin, d0, kn, k, d0)
                scf.YieldOp([])
            scf.ReduceOp([], 0)
        func.ReturnOp([q, gate, k])


def conv_spec(m, c, taps, dilation, span, threads, keep_state=False) -> dict:
    """buddy::causal_conv1d (frontend hyper_connection.py): m rows of c
    channels, `taps` taps `dilation` rows apart, a state of `span` rows."""
    assert span == (taps - 1) * dilation, (taps, dilation, span)
    spec = {
        "name": f"k3_conv_m{m}_c{c}_k{taps}_d{dilation}",
        "kind": "conv",
        "m": m,
        "c": c,
        "taps": taps,
        "dilation": dilation,
        "span": span,
        "threads": threads,
    }
    if keep_state:
        spec["name"] += "_keep"
        spec["keep_state"] = True
    return spec


CONV_VECS = 8  # vectors of HC_VW columns per convolution work item


def _conv_fn(ty, spec):
    """The causal depthwise convolution with silu of m rows x [m, c] after
    the state S [1, 1, span, c], the weight w [taps, c], updating S in
    place to the span inputs before row n_valid:

      args x, S, w, n_valid -> out [m, c], S

    The (row, chunk of CONV_VECS vectors of columns) pairs are spread over
    the threads, each reading its rows' inputs where they are (x, or S for
    the rows before x: rows, not columns, are contiguous); then the column
    chunks write the new S (after every read of the old one). Verification
    omits n_valid and the state update and returns only out."""
    m, c, taps, d, span = (
        spec[x] for x in ("m", "c", "taps", "dilation", "span")
    )
    assert c % HC_VW == 0, spec
    keep_state = spec.get("keep_state", False)
    out = _memref([m, c], ty.f32)
    sres = _memref([1, 1, span, c], ty.f32)
    args = [ty.mat, ty.cache, ty.mat]
    fn = _Fn(
        spec["name"],
        args if keep_state else [*args, ty.pos],
        [out] if keep_state else [out, sres],
    )
    x, st, w = fn.args[:3]
    vf = _vec(HC_VW, ty.f32)
    f0 = fn.const(ty.f32, 0.0)
    z = fn.idx(0)
    nvec = c // HC_VW
    cv = max(v for v in range(1, CONV_VECS + 1) if nvec % v == 0)
    chunks = nvec // cv

    def input_row(i, col):
        """Row i of [S; x] (i < span: S) at col."""
        in_state = arith.CmpIOp(arith.CmpIPredicate.ult, i, fn.idx(span)).result
        br = scf.IfOp(in_state, [vf], has_else=True)
        with ir.InsertionPoint(br.then_block):
            scf.YieldOp([_read(vf, st, [z, z, i, col], f0)])
        with ir.InsertionPoint(br.else_block):
            scf.YieldOp([_read(vf, x, [_subi(i, fn.idx(span)), col], f0)])
        return br.result

    with ir.InsertionPoint(fn.entry):
        o = _alloc(out)
        # n_valid clamped to [0, m]: the state never reads past the rows
        if not keep_state:
            nraw = memref.LoadOp(fn.args[3], [fn.idx(0)]).result
            nraw = arith.MaxSIOp(nraw, fn.const(ty.i64, 0)).result
            nraw = arith.MinSIOp(nraw, fn.const(ty.i64, m)).result
            nvalid = arith.IndexCastOp(ty.index, nraw).result
        body, (it,) = _parallel(fn, [fn.idx(m * chunks)])
        with ir.InsertionPoint(body):
            t = _divui(it, fn.idx(chunks))
            c0 = _muli(
                arith.RemUIOp(it, fn.idx(chunks)).result, fn.idx(cv * HC_VW)
            )
            for v in range(cv):
                col = _addi(c0, fn.idx(v * HC_VW))
                acc = fn.const(vf, 0.0)
                for j in range(taps):
                    wv = _read(vf, w, [fn.idx(j), col], f0)
                    acc = _fma(input_row(_addi(t, fn.idx(j * d)), col), wv, acc)
                vector.StoreOp(
                    _mulf(acc, _sigmoid(fn, ty, acc, HC_VW)), o, [t, col]
                )
            scf.ReduceOp([], 0)
        if keep_state:
            func.ReturnOp([o])
            return
        # the new state: rows n_valid .. n_valid + span - 1 of [S; x], read
        # (all of them) before any is written: S rows move down
        body, (ch,) = _parallel(fn, [fn.idx(chunks)])
        with ir.InsertionPoint(body):
            c0 = _muli(ch, fn.idx(cv * HC_VW))
            for v in range(cv):
                col = _addi(c0, fn.idx(v * HC_VW))
                rows = [
                    input_row(_addi(nvalid, fn.idx(s_)), col)
                    for s_ in range(span)
                ]
                for s_, fv in enumerate(rows):
                    _write(fv, st, [z, z, fn.idx(s_), col])
            scf.ReduceOp([], 0)
        func.ReturnOp([o, memref.CastOp(sres, st).result])


def build_kernels(specs, part: str = "main", emulate_ime=False) -> ir.Module:
    """The module of the kernels `specs` (k3_w4_rewrite) describe, in the
    active context; verified. part "main": the kernels, with the RVV tiles
    and declarations of the IME functions; part "ime": the IME tiles, their
    step and the matrix loops of the IME attention (compiled for the A100
    cores). With `emulate_ime`, the main module defines the IME tiles, their
    step and the attention's matrix loops without the IME instead, and a TCM
    that is absent (tests on a host)."""
    ty = _Types()
    module = ir.Module.create()
    ime_attn = any(s["kind"] == "attn" and s.get("ime") for s in specs)
    ime_mm = any(
        s["kind"] in ("plain", "multi", "glu") and s.get("ime") for s in specs
    )
    ime_moe = any(s["kind"] == "moe" and s.get("ime") for s in specs)
    with ir.InsertionPoint(module.body):
        if ime_mm:
            # runtime/spacemit/BuddySpacemitTcm.c
            if part == "ime":
                _declare(ty, SPACEMIT_TCM_HERE_FN, [ty.i64] * 2, [ty.i64])
            elif emulate_ime:
                _tcm_absent(ty, SPACEMIT_TCM_PAIR_FN, 3)
                _tcm_absent(ty, SPACEMIT_TCM_HERE_FN, 2)
                _ime_step_emulated(ty)
            else:
                _declare(ty, SPACEMIT_TCM_PAIR_FN, [ty.i64] * 3, [ty.i64])
        if part == "main" and any(s.get("prefill_logits") for s in specs):
            _prefill_logits_flag(ty)
        if ime_moe:
            if part == "ime":
                _moe_step_fn(ty)
            elif emulate_ime:
                _moe_step_fn(ty, emulate=True)
            else:
                _declare(ty, MOE_STEP_FN, [ty.i64] * 8)
        if part == "ime":
            if ime_mm:
                _ime_step_fn(ty)
            if ime_attn:
                _attn_mma_fns(ty)
        if part != "ime" and ime_attn:
            if emulate_ime:
                _attn_mma_fns(ty, emulate=True)
            else:
                for name in (ATTN_QK_FN, ATTN_PV_FN):
                    _declare(ty, name, [ty.i64] * 5)
        for s in specs:
            ime = bool(s.get("ime"))
            if part == "ime":
                if ime and s["kind"] in ("plain", "multi", "glu"):
                    _ime_tile_fn(ty, s)
            elif s["kind"] == "moe":
                _moe_fn(ty, s)
            elif s["kind"] == "gdr":
                _gdr_fn(ty, s)
            elif s["kind"] == "gdrc":
                _gdr_commit_fn(ty, s)
            elif s["kind"] == "narrow":
                _narrow_fn(ty, s)
            elif s["kind"] == "conv":
                _conv_fn(ty, s)
            elif s["kind"] == "grms":
                _grms_fn(ty, s)
            elif s["kind"] == "hcmix":
                _hcmix_fn(ty, s)
            elif s["kind"] == "hcpost":
                _hcpost_fn(ty, s)
            elif s["kind"] == "hcpg":
                _hcpg_fn(ty, s)
            elif s["kind"] == "qknr":
                _qknr_fn(ty, s)
            elif s["kind"] == "kv_update":
                _kv_update_fn(ty, s)
            elif s["kind"] == "attn":
                if s["m"] <= 4 and not ime:
                    _attn_decode_vir_fn(ty, s)
                elif ime:
                    _attn_prefill_ime_fn(ty, s)
                else:
                    _attn_prefill_fn(ty, s)
            else:
                _matmul_fn(ty, s)
                if ime and emulate_ime:
                    _ime_tile_fn(ty, s)
                elif ime:
                    _declare(ty, f"{s['name']}__tile", _tile_types(ty, s))
                elif 2 <= s["m"] <= 4 and _ksplit(s) > 1:
                    _ksplit_part_fn(ty, s)
                else:
                    _tile_fn(ty, s)
    if not module.operation.verify():
        raise RuntimeError("k3_w4: the generated kernels do not verify")
    return module


def gen_kernels(specs, part: str = "main", emulate_ime=False) -> str:
    """build_kernels() in a context of its own, as MLIR text."""
    with ir.Context(), ir.Location.unknown():
        return str(build_kernels(specs, part, emulate_ime))

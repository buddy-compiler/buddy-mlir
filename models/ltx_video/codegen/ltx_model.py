# ===- ltx_model.py - LTX-Video for the compiler --------------------------===//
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
# The LTX-Video transformer and VAE (2B, 0.9.6 distilled) and its T5 text
# encoder in the form the importer compiles: batch 1 without the batch
# dimension, activations in f32, channels last. Only the products with packed
# weights and the attention are custom ops, buddy::ltx_*, which the importer
# turns into calls of the kernels of ltx_kernels.py; here they are implemented
# in PyTorch on the same packed weights, so that the modules can be compared
# with the official model before they are compiled (tests/stage_test.py).
# Everything else is PyTorch that goes through the compiler.
#
# The sinusoidal timestep features and the rotary table are inputs: the
# runner computes them. The compiler orders the arguments by their first use
# and the results by their definition; the modules use the same orders (the
# importer checks this).
#
# ===----------------------------------------------------------------------===//

import math

import ltx_ime
import ltx_kernels
import numpy
import torch
from torch import nn

DIT = "model.diffusion_model."
DIM, HEADS, LAYERS = 2048, 32, 28
LATENT_CHANNELS = 128
VAE_WIDTHS = (1024, 512, 256, 128)
VAE_LAYERS = 5
PATCH = 4  # pixels of a VAE output patch
# The VAE encoder: residual blocks per width; the step to the next width halves
# (time, space).
ENCODER = (
    (128, 4, (False, True)),
    (256, 6, (True, False)),
    (512, 6, (True, True)),
    (1024, 2, (True, True)),
    (2048, 2, None),
)
# T5 v1.1 XXL
T5_DIM, T5_FF, T5_HEADS, T5_LAYERS = 4096, 10240, 64, 24
T5_BUCKETS, T5_MAX_DISTANCE = 32, 128


# The kernels the weights are packed for: ltx_kernels, or ltx_ime (select).
_target = ltx_kernels


def select(ime: bool):
    global _target
    _target = ltx_ime if ime else ltx_kernels


def _unpack(w: torch.Tensor) -> torch.Tensor:
    """The packed weights -> [K, N] (N padded)."""
    if _target is ltx_ime:
        p, steps, _ = w.shape
        m = w.contiguous().view(torch.float16).float()
        m = m.reshape(p, steps, 4, 8, 8).permute(1, 4, 0, 2, 3)
        return m.reshape(8 * steps, 32 * p) / ltx_ime.W_SCALE
    # panels [N / 128][K / 2][128] of bf16 pairs
    bits = w.view(torch.int32)
    hi = (bits & -65536).view(torch.float32)
    lo = (bits << 16).view(torch.float32)
    p, half, c = w.shape
    m = torch.stack((hi, lo), 2)  # [p][half][2][c]
    return m.permute(1, 2, 0, 3).reshape(2 * half, p * c)


def _op(name, signature_like):
    """Registers buddy::<name> whose result has the shape `signature_like`
    gives."""

    def wrap(fn):
        op = torch.library.custom_op(f"buddy::{name}", mutates_args=())(fn)
        op.register_fake(
            lambda *a: a[0].new_empty(signature_like(*a), dtype=torch.float32)
        )
        return op

    return wrap


@_op("ltx_linear", lambda x, w, b: (x.shape[0], b.shape[0]))
def linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return x @ _unpack(w) + b


@_op("ltx_conv3d", lambda x, w, b, n: (*x.shape[:3], n))
def conv3d(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, n: int
) -> torch.Tensor:
    c = x.shape[-1]
    k = _unpack(w)[:, :n].reshape(3, 3, 3, c, n).permute(4, 3, 0, 1, 2)
    x = torch.cat((x[:1], x, x[-1:])).permute(3, 0, 1, 2)[None]
    y = nn.functional.conv3d(x, k, b[:n], padding=(0, 1, 1))
    return y[0].permute(1, 2, 3, 0).contiguous()


def _attention(q, k, v, heads, bias=None):
    def split(t):
        return t.reshape(t.shape[0], heads, -1).transpose(0, 1)

    q, k, v = split(q), split(k), split(v)
    s = q @ k.transpose(1, 2) / math.sqrt(q.shape[-1])
    if bias is not None:
        s = s + bias
    y = torch.softmax(s, -1) @ v
    return y.transpose(0, 1).reshape(q.shape[1], -1)


@_op("ltx_attn", lambda q, k, v, heads: q.shape)
def attn(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int
) -> torch.Tensor:
    return _attention(q, k, v, heads)


@_op("ltx_attn_bias", lambda q, k, v, bias, heads: q.shape)
def attn_bias(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    heads: int,
) -> torch.Tensor:
    return _attention(q, k, v, heads, bias)


@_op("ltx_attn_pair", lambda q, k, v, bias, heads: q.shape)
def attn_pair(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    heads: int,
) -> torch.Tensor:
    """The bias is [heads, rows of q, rows of k]."""
    return _attention(q, k, v, heads, bias)


silu = nn.functional.silu


def gelu(x):
    return nn.functional.gelu(x, approximate="tanh")


def rope_order() -> numpy.ndarray:
    """The columns of q and k in the order `rope` takes them: in each head the
    first elements of the pairs it rotates, then the second ones. The attention
    does not depend on the order inside a head if q and k have the same."""
    at = numpy.arange(DIM).reshape(HEADS, -1, 2)
    return at.transpose(0, 2, 1).reshape(-1)


def rope(x, cos, sin):
    """x [M, DIM] in rope_order; cos and sin [M, DIM / 2]"""
    x = x.reshape(len(x), HEADS, 2, -1)
    a, b = x[:, :, 0], x[:, :, 1]
    cos, sin = cos.reshape(a.shape), sin.reshape(a.shape)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1).flatten(1)


def _inverse_rms(x, eps):
    return torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)


def norm(x, eps):
    return x * _inverse_rms(x, eps)


def norm_ada(x, scale, shift, cond, eps):
    """norm(x) (1 + scale) + shift; scale and shift are [2, d]: row 0 for the
    first `cond` rows of x (the conditioning tokens), row 1 for the others."""
    r = _inverse_rms(x, eps)
    return torch.cat(
        (
            x[:cond] * r[:cond] * (1 + scale[0]) + shift[0],
            x[cond:] * r[cond:] * (1 + scale[1]) + shift[1],
        )
    )


def near(x, k):
    """[H, W, C] -> [H W, k]: the 3 x 3 pixels around each, zero outside of
    the picture and beyond 9 C."""
    h, w, c = x.shape
    x = nn.functional.pad(x, (0, 0, 1, 1, 1, 1))
    parts = [x[i : i + h, j : j + w] for i in range(3) for j in range(3)]
    # flattened as a whole: a flat slice would be a copy
    parts.append(torch.zeros(h, w, k - 9 * c))
    return torch.cat(parts, 2).reshape(h * w, k)


def add_gated(x, h, g, cond):
    """x + h g, the rows of g as in norm_ada"""
    return torch.cat((x[:cond] + h[:cond] * g[0], x[cond:] + h[cond:] * g[1]))


# ---------------------------------------------------------------------------
# Inputs computed by the runner
# ---------------------------------------------------------------------------


def timestep_frequencies() -> torch.Tensor:
    return torch.exp(-math.log(10000) * torch.arange(128).float() / 128)


def vae_timestep_scale(sd) -> float:
    return sd["vae.decoder.timestep_scale_multiplier"].item()


def rotary_frequencies() -> torch.Tensor:
    return 10000.0 ** torch.linspace(0, 1, DIM // 6) * math.pi / 2


def timestep_features(t, scale) -> torch.Tensor:
    """The 256 sinusoidal features (cos, sin) of t * scale. The scale of the
    DiT is 1000, the VAE decoder has one of its own (vae_timestep_scale)."""
    t = torch.as_tensor(t, dtype=torch.float32).reshape(-1, 1) * scale
    f = timestep_frequencies()
    return torch.cat((torch.cos(t * f), torch.sin(t * f)), -1)


def rotary_table(frames, height, width, fps):
    """(cos, sin) [tokens, DIM / 2]: positions in seconds and pixels,
    relative to 20 s and 2048 pixels."""
    t, y, x = torch.meshgrid(
        torch.arange(frames),
        torch.arange(height),
        torch.arange(width),
        indexing="ij",
    )
    t = (t.flatten() * 8 + 1 - 8).clamp(min=0) * (1.0 / fps)
    pos = torch.stack(
        (t / 20, y.flatten() * 32 / 2048, x.flatten() * 32 / 2048), -1
    ).float()
    a = (
        (rotary_frequencies() * (pos[..., None] * 2 - 1))
        .transpose(-1, -2)
        .flatten(1)
    )
    pad = DIM % 6
    a = torch.cat((torch.zeros(len(a), pad // 2), a), -1)
    return a.cos(), a.sin()


# ---------------------------------------------------------------------------
# Modules
# ---------------------------------------------------------------------------


def _param(a) -> nn.Parameter:
    if isinstance(a, torch.Tensor):
        a = a.float().numpy()
    a = numpy.ascontiguousarray(a, dtype=numpy.float32)
    return nn.Parameter(torch.from_numpy(a.copy()), requires_grad=False)


class Linear(nn.Module):
    """The layer `name`, or one of the matrix [k, n] and the bias [n]."""

    def __init__(self, sd, name=None, matrix=None, bias=None):
        super().__init__()
        if name:
            matrix = sd[name + ".weight"].float().numpy().T
            bias = sd[name + ".bias"].float().numpy()
        elif _target is ltx_kernels:  # which take bf16 values only
            matrix = torch.from_numpy(numpy.ascontiguousarray(matrix))
            matrix = matrix.bfloat16().float().numpy()
        self.w = _param(_target.pack_matrix(matrix))
        self.b = _param(_target.pack_bias(bias))

    def forward(self, x):
        return linear(x, self.w, self.b)


class Conv3d(nn.Module):
    def __init__(self, sd, name):
        super().__init__()
        w = sd[name + ".conv.weight"].float().numpy()  # [n, c, 3, 3, 3]
        self.n = w.shape[0]
        w = w.transpose(2, 3, 4, 1, 0).reshape(-1, self.n)
        self.w = _param(_target.pack_matrix(w))
        self.b = _param(
            _target.pack_bias(sd[name + ".conv.bias"].float().numpy())
        )

    def forward(self, x):
        return conv3d(x, self.w, self.b, self.n)


class TimeEmbedder(nn.Module):
    def __init__(self, sd, name):
        super().__init__()
        self.linear_1 = Linear(sd, name + ".timestep_embedder.linear_1")
        self.linear_2 = Linear(sd, name + ".timestep_embedder.linear_2")

    def forward(self, features):
        return self.linear_2(silu(self.linear_1(features)))


class DitPrepare(nn.Module):
    """features [2, 256], text [S, 4096], latents [M, 128] -> embedded
    timesteps [2, DIM], context [S, DIM], hidden states [M, DIM], modulation
    [2, 6 * DIM]"""

    def __init__(self, sd):
        super().__init__()
        self.patchify = Linear(sd, DIT + "patchify_proj")
        self.time = TimeEmbedder(sd, DIT + "adaln_single.emb")
        self.ada = Linear(sd, DIT + "adaln_single.linear")
        self.text_1 = Linear(sd, DIT + "caption_projection.linear_1")
        self.text_2 = Linear(sd, DIT + "caption_projection.linear_2")

    def forward(self, features, text, latents):
        emb = self.time(features)
        ctx = self.text_2(gelu(self.text_1(text)))
        return emb, ctx, self.patchify(latents), self.ada(silu(emb))


class Attention(nn.Module):
    def __init__(self, sd, name, order=None):
        """order: the columns of q and k"""
        super().__init__()
        order = numpy.arange(DIM) if order is None else order

        def ordered(part):
            w = sd[f"{name}.to_{part}.weight"].float().numpy().T
            b = sd[f"{name}.to_{part}.bias"].float().numpy()
            scale = sd[f"{name}.{part}_norm.weight"].float().numpy()
            return Linear(None, matrix=w[:, order], bias=b[order]), _param(
                scale[order]
            )

        self.q, self.qn = ordered("q")
        self.k, self.kn = ordered("k")
        self.v = Linear(sd, name + ".to_v")
        self.o = Linear(sd, name + ".to_out.0")

    def qkv(self, x, ctx):
        q = norm(self.q(x), 1e-5) * self.qn
        k = norm(self.k(ctx), 1e-5) * self.kn
        return q, k, self.v(ctx)


class DitBlock(nn.Module):
    def __init__(self, sd, index, cond):
        super().__init__()
        p = f"{DIT}transformer_blocks.{index}."
        self.cond = cond
        self.table = _param(sd[p + "scale_shift_table"])
        self.attn1 = Attention(sd, p + "attn1", rope_order())
        self.attn2 = Attention(sd, p + "attn2")
        self.ff_1 = Linear(sd, p + "ff.net.0.proj")
        self.ff_2 = Linear(sd, p + "ff.net.2")

    def forward(self, ada, x, cos, sin, ctx, bias):
        n = self.cond
        m = ada.view(2, 6, DIM) + self.table
        shift1, scale1, gate1 = m[:, 0], m[:, 1], m[:, 2]
        shift2, scale2, gate2 = m[:, 3], m[:, 4], m[:, 5]
        h = norm_ada(x, scale1, shift1, n, 1e-6)
        q, k, v = self.attn1.qkv(h, h)
        h = attn(rope(q, cos, sin), rope(k, cos, sin), v, HEADS)
        x = add_gated(x, self.attn1.o(h), gate1, n)
        q, k, v = self.attn2.qkv(x, ctx)
        x = x + self.attn2.o(attn_bias(q, k, v, bias, HEADS))
        h = norm_ada(x, scale2, shift2, n, 1e-6)
        h = self.ff_2(gelu(self.ff_1(h)))
        return add_gated(x, h, gate2, n)


class DitFinal(nn.Module):
    """embedded timesteps, hidden states -> the velocity [M, 128]"""

    def __init__(self, sd, cond):
        super().__init__()
        self.cond = cond
        self.table = _param(sd[DIT + "scale_shift_table"])
        self.proj = Linear(sd, DIT + "proj_out")

    def forward(self, emb, x):
        shift = self.table[0:1] + emb
        scale = self.table[1:2] + emb
        x = x - x.mean(-1, keepdim=True)
        return self.proj(norm_ada(x, scale, shift, self.cond, 1e-6))


def pixel_shuffle(x):
    """[F, H, W, 8 C] -> [2 F - 1, 2 H, 2 W, C]"""
    f, h, w, c = x.shape
    x = x.reshape(f, h, w, c // 8, 2, 2, 2).permute(0, 4, 1, 5, 2, 6, 3)
    return x.reshape(2 * f, 2 * h, 2 * w, c // 8)[1:]


class ResBlock(nn.Module):
    def __init__(self, sd, name):
        super().__init__()
        self.table = _param(sd[name + ".scale_shift_table"])
        self.conv1 = Conv3d(sd, name + ".conv1")
        self.conv2 = Conv3d(sd, name + ".conv2")

    def forward(self, x, temb):
        m = self.table + temb
        h = norm(x, 1e-8) * (1 + m[1]) + m[0]
        h = self.conv1(silu(h))
        h = norm(h, 1e-8) * (1 + m[3]) + m[2]
        return x + self.conv2(silu(h))


class VaeDecoder(nn.Module):
    """normalized latents [F, H, W, 128], features [1, 256] of the decode
    timestep -> pixels [8 F - 7, 32 H, 32 W, 3], RGB in [-1, 1]"""

    def __init__(self, sd):
        super().__init__()
        d = "vae.decoder."
        self.mean = _param(sd["vae.per_channel_statistics.mean-of-means"])
        self.std = _param(sd["vae.per_channel_statistics.std-of-means"])
        self.conv_in = Conv3d(sd, d + "conv_in")
        self.times, self.blocks, self.ups = (nn.ModuleList() for _ in range(3))
        for i in range(len(VAE_WIDTHS)):
            p = f"{d}up_blocks.{2 * i}."
            self.times.append(TimeEmbedder(sd, p + "time_embedder"))
            self.blocks.extend(
                ResBlock(sd, f"{p}res_blocks.{j}") for j in range(VAE_LAYERS)
            )
            if i + 1 < len(VAE_WIDTHS):
                self.ups.append(Conv3d(sd, f"{d}up_blocks.{2 * i + 1}.conv"))
        self.last_time = TimeEmbedder(sd, d + "last_time_embedder")
        self.last_table = _param(sd[d + "last_scale_shift_table"])
        self.conv_out = Conv3d(sd, d + "conv_out")

    def forward(self, latents, features):
        x = self.conv_in(latents * self.std + self.mean)
        for i, c in enumerate(VAE_WIDTHS):
            temb = self.times[i](features).view(4, c)
            for j in range(VAE_LAYERS):
                x = self.blocks[i * VAE_LAYERS + j](x, temb)
            if i < len(self.ups):
                s = pixel_shuffle(x)
                x = pixel_shuffle(self.ups[i](x))
                x = x + torch.cat((s, s, s, s), -1)
        m = self.last_table + self.last_time(features).view(2, VAE_WIDTHS[-1])
        x = self.conv_out(silu(norm(x, 1e-8) * (1 + m[1]) + m[0]))
        f, h, w, _ = x.shape
        x = x.reshape(f, h, w, 3, PATCH, PATCH).permute(0, 1, 5, 2, 4, 3)
        return x.reshape(f, h * PATCH, w * PATCH, 3)


class FrameConv(nn.Module):
    """A causal 3 x 3 x 3 convolution on a video of one frame [H, W, C]. All
    the frames it sees are that frame, so the kernel is summed over the time,
    and the 3 x 3 convolution is a matrix product with the neighbourhoods.

    A sum of three bf16 weights is not a bf16 value in general. It is rounded
    to the type of the packed weights: with the weights of the checkpoint and
    a smooth test picture the result of the encoder changes by 4.9e-4 (relative L2) for the RVV kernels
    (bf16) and by 2.6e-5 for the matrix engine (fp16)."""

    def __init__(self, sd, name):
        super().__init__()
        w = sd[name + ".conv.weight"].float().numpy()  # [n, c, 3, 3, 3]
        self.n = w.shape[0]
        w = w.sum(2).transpose(2, 3, 1, 0).reshape(-1, self.n)
        n = -(-self.n // 128) * 128  # whole panels
        # The kernels take numbers of inputs that are multiples of 128.
        self.k = -(-len(w) // 128) * 128
        w = numpy.pad(w, ((0, self.k - len(w)), (0, n - self.n)))
        b = numpy.pad(sd[name + ".conv.bias"].float().numpy(), (0, n - self.n))
        self.product = Linear(None, matrix=w, bias=b)

    def product_of(self, x):
        """[H W, n rounded up to a multiple of 128]"""
        return self.product(near(x, self.k))

    def forward(self, x):
        h, w, _ = x.shape
        return self.product_of(x)[:, : self.n].reshape(h, w, self.n)


class FrameResBlock(nn.Module):
    def __init__(self, sd, name):
        super().__init__()
        self.conv1 = FrameConv(sd, name + ".conv1")
        self.conv2 = FrameConv(sd, name + ".conv2")

    def forward(self, x):
        h = self.conv1(silu(norm(x, 1e-8)))
        return x + self.conv2(silu(norm(h, 1e-8)))


def space_to_depth(x, time, space, out):
    """[H, W, C] -> [H / 2, W / 2, out]: the channels in the order (c, time,
    y, x), averaged in groups. Halving the time doubles the only frame."""
    h, w, c = x.shape
    s = 2 if space else 1
    x = x.reshape(h // s, s, w // s, s, c).permute(0, 2, 4, 1, 3)
    x = x.reshape(h // s, w // s, c, 1, s * s)
    if time:
        x = x.expand(-1, -1, -1, 2, -1)
    count = c * x.shape[3] * s * s
    x = x.reshape(h // s, w // s, out, count // out)
    return x.mean(-1) if count != out else x.reshape(h // s, w // s, out)


class VaeEncoder(nn.Module):
    """RGB in [-1, 1] [32 H, 32 W, 3] -> [H W, 256]: the 128 means of the
    latents of a video of this frame, not normalized, the logarithm of their
    common variance, and padding"""

    def __init__(self, sd):
        super().__init__()
        e = "vae.encoder."
        self.conv_in = FrameConv(sd, e + "conv_in")
        self.blocks, self.downs = nn.ModuleList(), nn.ModuleList()
        for i, (_, layers, down) in enumerate(ENCODER):
            p = f"{e}down_blocks.{2 * i}."
            self.blocks.extend(
                FrameResBlock(sd, f"{p}res_blocks.{j}") for j in range(layers)
            )
            if down:
                name = f"{e}down_blocks.{2 * i + 1}.conv"
                self.downs.append(FrameConv(sd, name))
        self.conv_out = FrameConv(sd, e + "conv_out")

    def forward(self, pixels):
        h, w, _ = pixels.shape
        h, w = h // PATCH, w // PATCH
        x = pixels.reshape(h, PATCH, w, PATCH, 3).permute(0, 2, 4, 3, 1)
        x = self.conv_in(x.reshape(h, w, 3 * PATCH * PATCH))
        at = 0
        for i, (_, layers, down) in enumerate(ENCODER):
            for block in self.blocks[at : at + layers]:
                x = block(x)
            at += layers
            if down:
                out = ENCODER[i + 1][0]
                x = space_to_depth(
                    self.downs[i](x), *down, out
                ) + space_to_depth(x, *down, out)
        # not a slice: the runner takes dense results only
        return self.conv_out.product_of(silu(norm(x, 1e-8)))


def t5_position_bias(table, size) -> torch.Tensor:
    """[buckets, heads] -> the bias [heads, size, size] of (query, key)."""
    at = torch.arange(size)
    distance = at[None] - at[:, None]
    half = T5_BUCKETS // 2
    exact = half // 2
    far = distance.abs()
    log = (
        exact
        + (
            torch.log(far.float() / exact)
            / math.log(T5_MAX_DISTANCE / exact)
            * (half - exact)
        ).long()
    )
    bucket = torch.where(far < exact, far, log.clamp(max=half - 1))
    bucket = bucket + (distance > 0) * half
    return table[bucket].permute(2, 0, 1)


class T5Block(nn.Module):
    """hidden states [S, 4096], bias [64, S, S] of the positions and the
    padding -> hidden states"""

    def __init__(self, sd, index):
        super().__init__()
        p = f"encoder.block.{index}.layer."

        def linear_of(name, factor=1.0):
            w = sd[p + name + ".weight"].float().numpy().T * factor
            return Linear(None, matrix=w, bias=numpy.zeros(w.shape[1], "f4"))

        def scale(name):
            return _param(sd[p + name + ".weight"])

        # T5 does not divide the scores by sqrt(64), the kernel does.
        self.q = linear_of("0.SelfAttention.q", 8.0)
        self.k = linear_of("0.SelfAttention.k")
        self.v = linear_of("0.SelfAttention.v")
        self.o = linear_of("0.SelfAttention.o")
        # The largest weights of wi_1 (16.25) do not fit fp16 with W_SCALE.
        self.gate = linear_of("1.DenseReluDense.wi_0")
        self.up = linear_of("1.DenseReluDense.wi_1", 0.5)
        self.down = linear_of("1.DenseReluDense.wo", 2.0)
        self.norm1 = scale("0.layer_norm")
        self.norm2 = scale("1.layer_norm")

    def forward(self, x, bias):
        h = norm(x, 1e-6) * self.norm1
        h = attn_pair(self.q(h), self.k(h), self.v(h), bias, T5_HEADS)
        x = x + self.o(h)
        h = norm(x, 1e-6) * self.norm2
        return x + self.down(gelu(self.gate(h)) * self.up(h))


class T5Final(nn.Module):
    def __init__(self, sd):
        super().__init__()
        self.scale = _param(sd["encoder.final_layer_norm.weight"])

    def forward(self, x):
        return norm(x, 1e-6) * self.scale

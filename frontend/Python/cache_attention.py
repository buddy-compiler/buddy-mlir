# ===- cache_attention.py ------------------------------------------------------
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
# Causal attention of T new rows against a KV cache, as one graph node.
#
# A model written for the buddy-codegen backends (tools/buddy-codegen,
# qwen4_moe.py) computes its q / k / v (normalized and rotated as the model
# needs) and calls buddy::cache_attention, which writes k / v into the
# caches at positions pos[i] = pos[0] + i and attends each row i over the
# cache positions 0 .. pos[i]:
#
#   q [T, Hq * D], k / v [T, Hkv * D], k_cache / v_cache [1, Hkv, L, D],
#   pos [T] (int64)
#   -> o [T, Hq * D], k_cache', v_cache'
#
# The heads of q are grouped over the KV heads (GQA: Hq / Hkv consecutive
# q heads per KV head) and scaled by `scale`. It is traced as one node
# (CacheAttentionOp), which a backend replaces with its attention kernel
# (k3_w4.py), so the model's attention does not need to match the pattern
# of an HF attention.
#
# ===---------------------------------------------------------------------------

import torch


@torch.library.custom_op("buddy::cache_attention", mutates_args=())
def cache_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    pos: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = q.shape[0]
    hkv, ctx, d = k_cache.shape[1:]
    hq = q.shape[1] // d
    k_cache = k_cache.index_copy(
        2, pos, k.view(tokens, hkv, d).transpose(0, 1)[None]
    )
    v_cache = v_cache.index_copy(
        2, pos, v.view(tokens, hkv, d).transpose(0, 1)[None]
    )
    rep = hq // hkv
    kk = k_cache[0].repeat_interleave(rep, dim=0)  # [Hq, L, D]
    vv = v_cache[0].repeat_interleave(rep, dim=0)
    qh = q.view(tokens, hq, d).transpose(0, 1)  # [Hq, T, D]
    scores = torch.matmul(qh.float(), kk.float().transpose(1, 2)) * scale
    cols = torch.arange(ctx, dtype=torch.int64)
    allowed = cols.view(1, -1) <= pos.view(-1, 1)  # [T, L]
    scores = scores.masked_fill(~allowed, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = (
        torch.matmul(probs, vv.float()).transpose(0, 1).reshape(tokens, hq * d)
    )
    return out.to(q.dtype), k_cache, v_cache


@cache_attention.register_fake
def _(q, k, v, k_cache, v_cache, pos, scale):
    return (
        q.new_empty(q.shape),
        k_cache.new_empty(k_cache.shape),
        v_cache.new_empty(v_cache.shape),
    )


@torch.library.custom_op("buddy::cache_update", mutates_args=())
def cache_update(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    position: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write projected [rows, heads * dim] K/V at the supplied positions."""
    _, heads, _, dim = k_cache.shape
    rows = key.shape[0]
    key = key.view(rows, heads, dim).transpose(0, 1).unsqueeze(0)
    value = value.view(rows, heads, dim).transpose(0, 1).unsqueeze(0)
    return (
        k_cache.index_copy(2, position, key),
        v_cache.index_copy(2, position, value),
    )


@cache_update.register_fake
def _(key, value, k_cache, v_cache, position):
    return k_cache.new_empty(k_cache.shape), v_cache.new_empty(v_cache.shape)


# The preparation of q / k of a gated attention with per-head RMSNorm and
# partial RoPE (Qwen3-Next, Qwen4-MoE), as one graph node:
#
#   qg [T, Hq * 2D]: per head its D query values then its D gate values
#   (the q projection of a gated attention), k [T, Hkv * D],
#   qn_w / kn_w [D]: the RMSNorm weights (as multiplied: 1 + w for a
#   Qwen3-Next norm), cos / sin [T, R]: the RoPE of the first R dimensions
#   of each head (rotate_half over them, cos / sin repeated over the two
#   halves as HF builds them)
#   -> q [T, Hq * D], sigmoid(gate) [T, Hq * D], k [T, Hkv * D]
#
# A backend computes it with one parallel kernel (k3_w4.py) instead of the
# chain of graph operations of the norms, the slices and the rotation.
@torch.library.custom_op("buddy::qk_norm_rope", mutates_args=())
def qk_norm_rope(
    qg: torch.Tensor,
    k: torch.Tensor,
    qn_w: torch.Tensor,
    kn_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = qg.shape[0]
    d = qn_w.shape[0]
    r = cos.shape[1]

    def norm_rope(x, w):  # x [T, H, D]
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.float()
        c, s = cos.float().unsqueeze(1), sin.float().unsqueeze(1)
        xr = x[..., :r]
        rot = torch.cat((-xr[..., r // 2 :], xr[..., : r // 2]), dim=-1)
        return torch.cat((xr * c + rot * s, x[..., r:]), -1)

    qg = qg.view(tokens, -1, 2 * d)
    q = norm_rope(qg[..., :d], qn_w).reshape(tokens, -1)
    gate = torch.sigmoid(qg[..., d:].float()).reshape(tokens, -1)
    kr = norm_rope(k.view(tokens, -1, d), kn_w).reshape(tokens, -1)
    return q.to(qg.dtype), gate.to(qg.dtype), kr.to(k.dtype)


@qk_norm_rope.register_fake
def _(qg, k, qn_w, kn_w, cos, sin, eps):
    half = qg.new_empty(qg.shape[0], qg.shape[1] // 2)
    return half, half.clone(), k.new_empty(k.shape)

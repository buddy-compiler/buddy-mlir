# ===- linear_attention.py -----------------------------------------------------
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
# The gated delta rule (Gated DeltaNet linear attention) as one graph node.
#
# For each value head h and token t, with the state S [Dk, Dv] of the head:
#
#   S   = exp(g[t, h]) * S
#   S  += k[t] (beta[t, h] * (v[t, h] - k[t]^T S))^T
#   o[t, h] = S^T q[t]
#
# where q and k are the L2-normalized query and key of the key head that
# serves h (h // (Hv / Hk)) and q is scaled by Dk^-1/2. Token by token, it is
# what transformers' torch_recurrent_gated_delta_rule computes, for one token
# (decode) or a chunk of tokens (prefill). A token with g = 0 and beta = 0
# leaves the state unchanged: the padding rows of a prefill chunk are passed
# that way.
#
#   q, k [T, Hk * Dk], v [T, Hv * Dv], g, beta [T, Hv],
#   state [1, Hv, Dk, Dv] (f32) -> o [T, Hv * Dv], state' [1, Hv, Dk, Dv]
#
# (the head counts and sizes follow from the shapes). The output of each
# head is then RMS-normalized and gated (Qwen3.5 / Qwen4's RMSNormGated with
# a sigmoid gate):
#
#   o[t, h] = rmsnorm(o[t, h], eps) * norm_w * sigmoid(z[t, h])
#
# with z [T, Hv * Dv] and norm_w [Dv].
#
# The custom op buddy::gated_delta_rule is traced as one node
# (GatedDeltaRuleOp), which a backend replaces with a kernel.
#
# The short causal depthwise convolution in front of it (over q, k and v,
# with its own state between calls) is one node too (CausalConv1dOp):
#
#   causal_conv1d(x [T, C], state [1, 1, S, C], w [K, C], n_valid [1],
#                 dilation)
#       -> (silu of the causal convolution of x [T, C], the new state: the
#           last S inputs up to row n_valid - 1, 0 <= n_valid <= T: the
#           rows of x from n_valid on are padding); state holds the S inputs
#           before x, S = (K - 1) * dilation, tap j weighs the input
#           j * dilation rows after the first.
#
# ===---------------------------------------------------------------------------

import torch
import torch.nn.functional as F


def gated_delta_rule_reference(
    q, k, v, g, beta, state, z=None, norm_w=None, eps=1e-6
):
    """The recurrence above, in f32, token by token; with z, the gated
    RMSNorm of each head's output."""
    _, hv, dk, dv = state.shape
    tokens = q.shape[0]
    hk = q.shape[1] // dk
    rep = hv // hk
    out = torch.empty(tokens, hv, dv, dtype=torch.float32)
    s = state[0].float().clone()
    qf = _l2norm(q.float().view(tokens, hk, dk)) * dk**-0.5
    kf = _l2norm(k.float().view(tokens, hk, dk))
    qf = qf.repeat_interleave(rep, dim=1)
    kf = kf.repeat_interleave(rep, dim=1)
    vf = v.float().view(tokens, hv, dv)
    for t in range(tokens):
        s = s * g[t].float().exp()[:, None, None]
        kv = torch.einsum("hk,hkv->hv", kf[t], s)
        delta = (vf[t] - kv) * beta[t].float()[:, None]
        s = s + kf[t][:, :, None] * delta[:, None, :]
        out[t] = torch.einsum("hk,hkv->hv", qf[t], s)
    if z is not None:
        out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + eps)
        out = (
            out * norm_w.float() * torch.sigmoid(z.float().view(tokens, hv, dv))
        )
    return out.view(tokens, hv * dv).to(v.dtype), s.unsqueeze(0)


def _l2norm(x, eps: float = 1e-6):
    # transformers' l2norm (aligned with the FLA library)
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


@torch.library.custom_op("buddy::gated_delta_rule", mutates_args=())
def gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    z: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return gated_delta_rule_reference(q, k, v, g, beta, state, z, norm_w, eps)


@gated_delta_rule.register_fake
def _(q, k, v, g, beta, state, z, norm_w, eps):
    return v.new_empty(v.shape), state.new_empty(state.shape)


@torch.library.custom_op("buddy::causal_conv1d", mutates_args=())
def causal_conv1d(
    x: torch.Tensor,
    state: torch.Tensor,
    w: torch.Tensor,
    n_valid: torch.Tensor,
    dilation: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = x.shape[0]
    taps, span = w.shape[0], state.shape[2]
    full = torch.cat((state[0, 0], x), dim=0)  # [S + T, C]
    out = full[0:tokens] * w[0]
    for j in range(1, taps):
        lo = j * dilation
        out = out + full[lo : lo + tokens] * w[j]
    keep = torch.arange(span, dtype=torch.int64) + n_valid
    new_state = torch.index_select(full, 0, keep).view(state.shape)
    return F.silu(out), new_state.contiguous()


@causal_conv1d.register_fake
def _(x, state, w, n_valid, dilation):
    return x.new_empty(x.shape), state.new_empty(state.shape)

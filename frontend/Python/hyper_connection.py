# ===- hyper_connection.py -----------------------------------------------------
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
# The elementwise parts of a hyper-connection residual (Qwen4-MoE's gated
# residual, G streams of H values per token) and of a causal depthwise
# convolution, each as one graph node, so that a backend computes each with
# one parallel kernel (graph/transform/k3_w4.py) instead of a chain of
# elementwise graph operations:
#
#   group_rms_norm(x [T, G*H], w [G*H], eps, groups)
#       -> y: each group of H values of x RMS-normalized, times w
#   hc_mix(up [T, G*H], normed [T, G*H], groups)
#       -> mixed [T, H] = mean over the groups of sigmoid(up) * normed
#   hc_mix_inject(up, normed, winj [G, G*H], groups)
#       -> (mixed, inject [T, G] = 2 sigmoid(normed winj^T / G))
#   hc_post(hyper [T, G*H], y [T, H], inject [T, G])
#       -> hyper + inject[:, g] * y on each group g
#   causal_conv1d(x [T, C], state [1, 1, S, C], w [K, C], n_valid [1],
#                 dilation)
#       -> (silu of the causal convolution of x [T, C], the new state: the
#           last S inputs up to row n_valid - 1); state holds the S inputs
#           before x, S = (K - 1) * dilation, tap j weighs the input
#           j * dilation rows after the first.
#
# ===---------------------------------------------------------------------------

import torch
import torch.nn.functional as F


@torch.library.custom_op("buddy::group_rms_norm", mutates_args=())
def group_rms_norm(
    x: torch.Tensor, w: torch.Tensor, eps: float, groups: int
) -> torch.Tensor:
    tokens, width = x.shape
    xg = x.float().view(tokens, groups, width // groups)
    y = xg * torch.rsqrt(xg.pow(2).mean(-1, keepdim=True) + eps)
    return (y.view(tokens, width) * w.float()).to(x.dtype)


@group_rms_norm.register_fake
def _(x, w, eps, groups):
    return x.new_empty(x.shape)


def _mix(up, normed, groups):
    tokens, width = up.shape
    mixed = torch.sigmoid(up.float()) * normed.float()
    return mixed.view(tokens, groups, width // groups).mean(1).to(up.dtype)


@torch.library.custom_op("buddy::hc_mix", mutates_args=())
def hc_mix(up: torch.Tensor, normed: torch.Tensor, groups: int) -> torch.Tensor:
    return _mix(up, normed, groups)


@hc_mix.register_fake
def _(up, normed, groups):
    return up.new_empty(up.shape[0], up.shape[1] // groups)


@torch.library.custom_op("buddy::hc_mix_inject", mutates_args=())
def hc_mix_inject(
    up: torch.Tensor, normed: torch.Tensor, winj: torch.Tensor, groups: int
) -> tuple[torch.Tensor, torch.Tensor]:
    inject = 2 * torch.sigmoid((normed.float() @ winj.float().t()) / groups)
    return _mix(up, normed, groups), inject.to(up.dtype)


@hc_mix_inject.register_fake
def _(up, normed, winj, groups):
    return (
        up.new_empty(up.shape[0], up.shape[1] // groups),
        up.new_empty(up.shape[0], groups),
    )


@torch.library.custom_op("buddy::hc_post", mutates_args=())
def hc_post(
    hyper: torch.Tensor, y: torch.Tensor, inject: torch.Tensor
) -> torch.Tensor:
    tokens, width = hyper.shape
    groups = inject.shape[1]
    out = hyper.view(tokens, groups, -1) + inject.unsqueeze(-1) * y.unsqueeze(1)
    return out.reshape(tokens, width)


@hc_post.register_fake
def _(hyper, y, inject):
    return hyper.new_empty(hyper.shape)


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

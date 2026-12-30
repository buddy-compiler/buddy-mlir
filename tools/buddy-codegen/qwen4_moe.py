# ===- qwen4_moe.py ------------------------------------------------------------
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
# The text decoder of Qwen4-MoE (Qwen/Qwen4-35B-A3B) as one traceable step.
#
# transformers' Qwen4MoeForCausalLM keeps its state in a DynamicCache that
# changes shape and selects tokens with data-dependent indices; it cannot be
# traced into a static graph. Qwen4Step computes the same logits with every
# piece of state an explicit input and output of fixed shape, for a chunk of
# T tokens (T = 1: decode):
#
#   step(input_ids [1, T], cache_position [T], ngram [1, T, E], n_valid [1],
#        *state) -> (logits [1, 1, V], *state')
#
# - ngram: the hashed n-gram embedding of each token, looked up by the
#   runtime (ngram_ids below): its table has 20B parameters, too large to be
#   a parameter of the graph, and the lookup is a gather of 16 rows.
# - n_valid: the number of valid tokens of the chunk (the last prefill chunk
#   is padded). Padding rows leave the linear-attention and convolution
#   states unchanged; their KV rows are written past the valid positions and
#   are overwritten later. The logits are those of row n_valid - 1.
# - state, in order (STATE_KINDS):
#     per full-attention layer: K, V    [1, Hkv, L, D]
#     per linear-attention layer: conv  [1, 1, Kc - 1, C], rec [1, Hv, Dk, Dv]
#     the PLE layer: ple_conv           [1, 1, (Kp - 1) * n, 4 H]
#   all f32 (the recurrent state must be f32).
#
# Qwen4Verify takes the same token, position, n-gram and state inputs for
# T candidate rows. It returns logits [1, T, V], hidden streams [T, 4 H],
# the full-attention caches and the intermediate inputs for committing
# the convolution and recurrent states.
#
# Qwen4MtpStep takes embeddings [T, H], target streams [T, 4 H], cache
# positions [T] and the draft K/V caches [1, Hkv, L, D]. It returns draft
# streams [T, 4 H], mixed hidden rows [T, H] for the LM head, and the
# updated caches. Qwen4MtpKv takes the same inputs and returns only the
# updated caches for the accepted rows.
#
# Sparse attention. The full-attention layers attend to the tokens their
# indexer selects, at most indexer_budget (2048) of them plus the tokens of
# the last incomplete group. With L <= indexer_budget every complete group is
# selected, so the selection is every position up to the query: Qwen4Step
# computes causal attention over the cache, the same result, and does not
# compute the indexer. qwen4_max_token_len_ok() checks the bound.
#
# ===---------------------------------------------------------------------------

import json
import math
from pathlib import Path

import numpy
import torch
import torch.nn.functional as F
from buddy.compiler.cache_attention import (
    cache_attention,
    cache_update,
    qk_norm_rope,
)
from buddy.compiler.hyper_connection import (
    group_rms_norm,
    hc_mix,
    hc_mix_inject,
    hc_post,
)
from buddy.compiler.linear_attention import causal_conv1d, gated_delta_rule
from buddy.compiler.moe import moe_experts_shared
from torch import nn

# The version of the parameters of Qwen4Step (their order, layout and the
# values derived from the checkpoint, such as the 1 + weight of the group
# RMSNorms). Bump it whenever they change: import_model.py records it in the
# weights manifest, so that a build does not reuse weights exported for
# another step (the file sizes do not change).
QWEN4_STEP_VERSION = 3

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────


def text_config_of(hf_config):
    return getattr(hf_config, "text_config", hf_config)


def qwen4_max_token_len_ok(tc, max_token_len: int) -> bool:
    return max_token_len <= tc.indexer_budget


def state_specs(tc, max_token_len: int) -> list[tuple[str, tuple]]:
    """(name, shape) of every state tensor, in the order of the step's
    arguments and results."""
    specs = []
    hc = tc.hc_count * tc.hidden_size
    conv_dim = (
        2 * tc.linear_num_key_heads * tc.linear_key_head_dim
        + tc.linear_num_value_heads * tc.linear_value_head_dim
    )
    for i, kind in enumerate(tc.layer_types):
        if kind != "linear_attention":
            kv = (1, tc.num_key_value_heads, max_token_len, tc.head_dim)
            specs.append((f"k{i}", kv))
            specs.append((f"v{i}", kv))
        else:
            specs.append(
                (f"conv{i}", (1, 1, tc.linear_conv_kernel_dim - 1, conv_dim))
            )
            specs.append(
                (
                    f"rec{i}",
                    (
                        1,
                        tc.linear_num_value_heads,
                        tc.linear_key_head_dim,
                        tc.linear_value_head_dim,
                    ),
                )
            )
        if i + 1 in tc.ple_layer_ids:
            span = (tc.ple_conv_kernel_size - 1) * tc.ngram_size
            specs.append((f"ple{i}", (1, 1, span, hc)))
    return specs


# ──────────────────────────────────────────────────────────────────────────────
# Hashed n-gram ids (the runtime computes the same in C++)
# ──────────────────────────────────────────────────────────────────────────────


def ngram_tables(model) -> dict:
    """The constants of the n-gram hash of the (single) PLE layer."""
    layers = [m for m in model.model.layers if m.ple is not None]
    if len(layers) != 1:
        raise ValueError(f"expected one PLE layer, found {len(layers)}")
    emb = layers[0].ple.ple_embedding
    return {
        "multipliers": [int(x) for x in emb.layer_multipliers.tolist()],
        "head_vocab_sizes": [int(x) for x in emb.head_vocab_sizes],
        "head_offsets": [int(x) for x in emb.head_offsets],
        "heads_per_ngram": emb.heads_per_ngram,
        "ngram_size": emb.ngram_size,
        "eos": int(emb.eos_token_id),
        "rows": int(emb.ngram_embedding.weight.shape[0]),
        "dim": int(emb.ngram_embedding.weight.shape[1]),
    }


def ngram_ids(tokens, tables: dict) -> numpy.ndarray:
    """The row ids [len(tokens), heads] of the n-gram table for each token of
    a sequence that starts after an end of text. The shift by s of token t is
    the token t - s, or eos if one of the tokens t - s .. t - 1 is eos (the
    n-grams do not cross a document boundary) or t < s."""
    mask = (1 << 64) - 1
    eos = tables["eos"]
    mult = tables["multipliers"]
    sizes = tables["head_vocab_sizes"]
    offsets = tables["head_offsets"]
    hpn = tables["heads_per_ngram"]
    n = tables["ngram_size"]
    out = numpy.zeros((len(tokens), (n - 1) * hpn), dtype=numpy.int64)

    def signed(x):
        return x - (1 << 64) if x >> 63 else x

    for t in range(len(tokens)):
        shifted = []
        for s in range(n):
            if s == 0:
                shifted.append(tokens[t])
                continue
            src = t - s
            ok = src >= 0 and all(tokens[j] != eos for j in range(src, t))
            shifted.append(tokens[src] if ok else eos)
        for gram in range(2, n + 1):
            mixed = (shifted[0] * mult[0]) & mask
            for p in range(1, gram):
                mixed ^= (shifted[p] * mult[p]) & mask
            mixed = signed(mixed)
            for h in range(hpn):
                head = (gram - 2) * hpn + h
                # torch.remainder: the sign of the divisor
                out[t, head] = mixed % sizes[head] + offsets[head]
    return out


def write_vocab(tokenizer_json: str, out_path: str, vocab_size: int) -> None:
    """vocab.txt for the runtime's byte-level BPE tokenizer
    (Text::tokenizeQwen4): line i is the token of id i, in the byte-level
    form of tokenizer.json (the added special tokens included); ids without
    a token get a placeholder no text can produce."""
    import json

    with open(tokenizer_json, encoding="utf-8") as f:
        tok = json.load(f)
    tokens = [None] * vocab_size
    for text, i in tok["model"]["vocab"].items():
        if i < vocab_size:
            tokens[i] = text
    for added in tok.get("added_tokens", []):
        if added["id"] < vocab_size:
            tokens[added["id"]] = added["content"]
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for i, t in enumerate(tokens):
            if t is None or "\n" in t or "\r" in t:
                t = f"<|buddy_unused_{i}|>"
            f.write(t + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# The step
# ──────────────────────────────────────────────────────────────────────────────


def _conv_taps(conv) -> torch.Tensor:
    """The weight [C, 1, taps] of a depthwise nn.Conv1d as [taps, C], as
    causal_conv1d takes it (time-major, so that the rows the taps read and
    the state are contiguous)."""
    return conv.weight.detach().view(conv.weight.shape[0], -1).t().contiguous()


class Qwen4Step(nn.Module):
    def __init__(self, model, max_token_len: int, *, return_hidden=False):
        super().__init__()
        self.model = model
        self.tc = model.config
        if not qwen4_max_token_len_ok(self.tc, max_token_len):
            raise ValueError(
                f"max_token_len {max_token_len} > indexer_budget "
                f"{self.tc.indexer_budget}: the sparse attention would "
                f"not attend to every position"
            )
        self.max_token_len = max_token_len
        self.return_hidden = return_hidden
        self.specs = state_specs(self.tc, max_token_len)
        tc = self.tc
        self.rotary_dim = int(
            tc.head_dim * tc.rope_parameters.get("partial_rotary_factor", 1.0)
        )
        theta = tc.rope_parameters["rope_theta"]
        inv = 1.0 / (
            theta
            ** (
                torch.arange(0, self.rotary_dim, 2, dtype=torch.float)
                / self.rotary_dim
            )
        )
        self.register_buffer("inv_freq", inv, persistent=False)

        # the convolution weights as [taps, C] (causal_conv1d) and the
        # weights of the group RMSNorms, which scale by 1 + weight
        def scale(norm):
            return (1.0 + norm.weight.detach().float()).contiguous()

        for i, layer in enumerate(model.model.layers):
            if layer.layer_type == "linear_attention":
                self.register_buffer(
                    f"conv_taps{i}", _conv_taps(layer.linear_attn.conv1d)
                )
            if layer.ple is not None:
                self.register_buffer(
                    f"ple_taps{i}", _conv_taps(layer.ple.conv1d)
                )
                for name in ("norm_key", "norm_query", "norm_conv"):
                    self.register_buffer(
                        f"ple_{name}{i}", scale(getattr(layer.ple, name))
                    )
            for name in ("attn_hyper_connection", "mlp_hyper_connection"):
                self.register_buffer(
                    f"{name}{i}", scale(getattr(layer, name).hc_norm)
                )
            if layer.layer_type != "linear_attention":
                attn = layer.self_attn
                self.register_buffer(f"q_norm{i}", scale(attn.q_norm))
                self.register_buffer(f"k_norm{i}", scale(attn.k_norm))
            # the shared expert's gate and up weights as one [2I, H]
            # (buddy::moe_experts_shared)
            se = layer.mlp.shared_expert
            self.register_buffer(
                f"shared_gate_up{i}",
                torch.cat(
                    (se.gate_proj.weight.detach(), se.up_proj.weight.detach())
                ),
            )
        self.register_buffer(
            "mixer_norm", scale(model.model.hyper_connection_mixer.hc_norm)
        )

    def _moe(self, i, mlp, x):
        """The MoE block (HF Qwen4MoeTextSparseMoeBlock) as one
        buddy::moe_experts_shared node: HF's routing, then the routed
        experts and the gated shared expert."""
        _, w, idx = mlp.gate(x)
        return moe_experts_shared(
            x,
            idx,
            w.to(x.dtype),
            mlp.experts.gate_up_proj,
            mlp.experts.down_proj,
            getattr(self, f"shared_gate_up{i}"),
            mlp.shared_expert.down_proj.weight,
            mlp.shared_expert_gate.weight,
        )

    def _hyper_in(self, hc, hidden, norm_w):
        """A hyper-connection residual (Qwen4MoeTextGatedResidual) before its
        block: the block's input mixed from the streams of `hidden`, and the
        weights of its output in each stream (None without them)."""
        groups = self.tc.hc_count
        normed = group_rms_norm(hidden, norm_w, hc.hc_norm.eps, groups)
        mix = F.silu(hc.input_mix_weight_down(normed) / groups)
        up = hc.input_mix_weight_up(mix)
        if hc.block_inject_weight is None:
            return hc_mix(up, normed, groups), None
        return hc_mix_inject(up, normed, hc.block_inject_weight.weight, groups)

    # Attention over the cache, causal by position.
    def _attention(self, i, attn, x, cos, sin, pos, k_cache, v_cache):
        d = self.tc.head_dim
        # q / k normalized per head and rotated over their first
        # rotary_dim values, and the sigmoid of the output gate: one node
        q, gate, k = qk_norm_rope(
            attn.q_proj(x),
            attn.k_proj(x),
            getattr(self, f"q_norm{i}"),
            getattr(self, f"k_norm{i}"),
            cos,
            sin,
            attn.q_norm.eps,
        )
        v = attn.v_proj(x)
        out, k_cache, v_cache = cache_attention(
            q,
            k,
            v,
            k_cache,
            v_cache,
            pos,
            d**-0.5,
        )
        out = out * gate
        return attn.o_proj(out), k_cache, v_cache

    def _linear_attention(
        self, i, la, x, conv_state, rec_state, valid, n_valid
    ):
        """Return the output and updated convolution and recurrent states.

        With no validity mask, verification instead returns the output,
        convolution input, convolution output, g and beta for later commit.
        """
        tokens = x.shape[0]
        hk, dk = la.num_k_heads, la.head_k_dim
        hv, dv = la.num_v_heads, la.head_v_dim
        conv_input = la.in_proj_qkv(x)  # [T, C]
        z = la.in_proj_z(x)
        b = la.in_proj_b(x)
        a = la.in_proj_a(x)
        mixed, conv_state = causal_conv1d(
            conv_input, conv_state, getattr(self, f"conv_taps{i}"), n_valid, 1
        )
        q, k, v = torch.split(mixed, [hk * dk, hk * dk, hv * dv], dim=-1)
        if valid is None:
            beta = torch.sigmoid(b)
        else:
            mask = valid.to(x.dtype).view(tokens, 1)
            beta = torch.sigmoid(b) * mask
        g = -la.A_log.float().exp() * F.softplus(a.float() + la.dt_bias)
        if valid is not None:
            g = g * mask
        o, rec_state = gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            rec_state,
            z.reshape(tokens, hv * dv),
            la.norm.weight,
            la.norm.variance_epsilon,
        )
        y = la.out_proj(o)
        if valid is None:
            return y, conv_input, mixed, g, beta
        return y, conv_state, rec_state

    def _ple(
        self, i, ple, hidden, ngram, state, n_valid, return_conv_input=False
    ):
        tc = self.tc
        h, hc = tc.hidden_size, tc.hc_count
        eps = ple.norm_key.eps

        def norm(x, name):
            return group_rms_norm(x, getattr(self, f"ple_{name}{i}"), eps, hc)

        key = norm(ple.key_proj(ngram), "norm_key").view(-1, hc, h)
        value = ple.value_proj(ngram)
        query = norm(hidden, "norm_query").view(-1, hc, h)
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(h)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
        conv_input = norm(gated, "norm_conv")
        conv, state = causal_conv1d(
            conv_input,
            state,
            getattr(self, f"ple_taps{i}"),
            n_valid,
            ple.conv1d.dilation[0],
        )
        return gated + conv, conv_input if return_conv_input else state

    def _inputs(self, input_ids, cache_position):
        x = self.model.model.embed_tokens(input_ids)[0]  # [T, H]
        freqs = cache_position.float().view(-1, 1) * self.inv_freq.view(1, -1)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(x.dtype), emb.sin().to(x.dtype)
        return x.repeat(1, self.tc.hc_count), cos, sin  # hidden [T, 4 H]

    def forward(self, input_ids, cache_position, ngram, n_valid, *state):
        model = self.model.model
        tokens = input_ids.shape[1]
        valid = torch.arange(tokens, dtype=torch.int64) < n_valid
        hidden, cos, sin = self._inputs(input_ids, cache_position)
        state = list(state)
        out_state = []
        s = 0
        for i, layer in enumerate(model.layers):
            if layer.layer_type != "linear_attention":
                k_cache, v_cache = state[s], state[s + 1]
                s += 2
            else:
                conv_state, rec_state = state[s], state[s + 1]
                s += 2
            if layer.ple is not None:
                ple_state = state[s]
                s += 1
                add, ple_state = self._ple(
                    i, layer.ple, hidden, ngram[0], ple_state, n_valid
                )
                hidden = hidden + add
            hyper = hidden
            mixed, inject = self._hyper_in(
                layer.attn_hyper_connection,
                hidden,
                getattr(self, f"attn_hyper_connection{i}"),
            )
            if layer.layer_type != "linear_attention":
                y, k_cache, v_cache = self._attention(
                    i,
                    layer.self_attn,
                    mixed,
                    cos,
                    sin,
                    cache_position,
                    k_cache,
                    v_cache,
                )
                out_state += [k_cache, v_cache]
            else:
                y, conv_state, rec_state = self._linear_attention(
                    i,
                    layer.linear_attn,
                    mixed,
                    conv_state,
                    rec_state,
                    valid,
                    n_valid,
                )
                out_state += [conv_state, rec_state]
            if layer.ple is not None:
                out_state.append(ple_state)
            hidden = hc_post(hyper, y, inject)
            hyper = hidden
            mixed, inject = self._hyper_in(
                layer.mlp_hyper_connection,
                hidden,
                getattr(self, f"mlp_hyper_connection{i}"),
            )
            y = self._moe(i, layer.mlp, mixed)
            hidden = hc_post(hyper, y, inject)
        last = torch.index_select(hidden, 0, n_valid - 1)
        last, _ = self._hyper_in(
            model.hyper_connection_mixer, last, self.mixer_norm
        )
        logits = self.model.lm_head(last).view(1, 1, -1)
        if self.return_hidden:
            return (logits, *out_state, hidden)
        return (logits, *out_state)

    def initial_state(self, dtype=torch.float32) -> list[torch.Tensor]:
        return [torch.zeros(shape, dtype=dtype) for _, shape in self.specs]


class Qwen4MtpWeights(nn.Module):
    """Checkpoint tensors for the single text MTP layer."""

    def __init__(self, config):
        super().__init__()
        from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen4

        index = next(
            i
            for i, kind in enumerate(config.layer_types)
            if kind != "linear_attention" and i + 1 not in config.ple_layer_ids
        )
        self.layers = nn.ModuleList(
            [qwen4.Qwen4MoeTextDecoderLayer(config, index)]
        )
        self.hyper_connection_mixer = qwen4.Qwen4MoeTextGatedResidual(
            config, use_combine=False
        )
        self.pre_fc_norm_hidden = qwen4.Qwen4MoeTextRMSNorm(
            config.hc_count * config.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_fc_norm_embedding = qwen4.Qwen4MoeTextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.fc_hidden = nn.Linear(
            config.hidden_size, config.hidden_size, bias=False
        )
        self.fc_embedding = nn.Linear(
            config.hidden_size, config.hidden_size, bias=False
        )


def load_mtp(model_path, config):
    """Load only the MTP tensors from the main checkpoint's safetensors."""
    from safetensors import safe_open

    path = Path(model_path)
    with torch.device("meta"):
        mtp = Qwen4MtpWeights(text_config_of(config))
    required = {f"mtp.{name}" for name in mtp.state_dict()}
    index = path / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text())["weight_map"]
    else:
        with safe_open(path / "model.safetensors", framework="pt") as shard:
            weight_map = dict.fromkeys(shard.keys(), "model.safetensors")
    if missing := required - weight_map.keys():
        raise ValueError(
            f"Qwen4 MTP checkpoint is missing: {', '.join(sorted(missing))}"
        )
    by_file = {}
    for name in sorted(required):
        by_file.setdefault(weight_map[name], []).append(name)
    weights = {}
    for filename, names in by_file.items():
        with safe_open(path / filename, framework="pt") as shard:
            for name in names:
                weights[name.removeprefix("mtp.")] = shard.get_tensor(
                    name
                ).float()
    mtp.load_state_dict(weights, assign=True)
    return mtp.eval()


class Qwen4MtpStep(nn.Module):
    """Draft from the target streams at t and the embedding of token t + 1."""

    _attention = Qwen4Step._attention
    _hyper_in = Qwen4Step._hyper_in
    _moe = Qwen4Step._moe

    def __init__(self, weights, config, max_token_len: int):
        super().__init__()
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            Qwen4MoeTextRotaryEmbedding,
        )

        self.weights = weights
        self.tc = config
        self.kv_shape = (
            1,
            config.num_key_value_heads,
            max_token_len,
            config.head_dim,
        )
        layer = weights.layers[0]

        def scale(norm):
            return (1.0 + norm.weight.detach().float()).contiguous()

        self.register_buffer(
            "inv_freq", Qwen4MoeTextRotaryEmbedding(config).inv_freq
        )
        self.register_buffer("q_norm0", scale(layer.self_attn.q_norm))
        self.register_buffer("k_norm0", scale(layer.self_attn.k_norm))
        self.register_buffer(
            "attn_norm", scale(layer.attn_hyper_connection.hc_norm)
        )
        self.register_buffer(
            "mlp_norm", scale(layer.mlp_hyper_connection.hc_norm)
        )
        self.register_buffer(
            "mixer_norm", scale(weights.hyper_connection_mixer.hc_norm)
        )
        self.register_buffer("embed_norm", scale(weights.pre_fc_norm_embedding))
        self.register_buffer("stream_norm", scale(weights.pre_fc_norm_hidden))
        shared = layer.mlp.shared_expert
        self.register_buffer(
            "shared_gate_up0",
            torch.cat(
                (
                    shared.gate_proj.weight.detach(),
                    shared.up_proj.weight.detach(),
                )
            ),
        )

    def initial_state(self):
        return torch.zeros(self.kv_shape), torch.zeros(self.kv_shape)

    def _inputs(self, embeds, streams, pos):
        weights = self.weights
        rows, width = embeds.shape
        groups, eps = self.tc.hc_count, self.tc.rms_norm_eps
        # Normalize over all streams together, then project each stream
        # independently with the same hidden-to-hidden weight.
        hidden = group_rms_norm(streams, self.stream_norm, eps, 1)
        hidden = hidden.view(rows * groups, width)
        if 1 < rows <= 3:
            # Each token has four streams. Reuse the four-row projection
            # used by the draft graph for each token of a short KV update.
            weight = weights.fc_hidden.weight.t()
            hidden = torch.cat(
                [
                    hidden[row * groups : (row + 1) * groups] @ weight
                    for row in range(rows)
                ]
            )
        else:
            hidden = weights.fc_hidden(hidden)
        embedding = group_rms_norm(embeds, self.embed_norm, eps, 1)
        embedding = weights.fc_embedding(embedding)
        hidden = (
            hidden.view(rows, groups, width) + embedding[:, None]
        ).flatten(1)
        freqs = pos.float().view(-1, 1) * self.inv_freq.view(1, -1)
        rotary = torch.cat((freqs, freqs), dim=-1)
        return hidden, rotary.cos(), rotary.sin()

    def forward(self, embeds, streams, cache_position, k_cache, v_cache):
        x, cos, sin = self._inputs(embeds, streams, cache_position)
        layer = self.weights.layers[0]
        mixed, inject = self._hyper_in(
            layer.attn_hyper_connection, x, self.attn_norm
        )
        y, k_cache, v_cache = self._attention(
            0,
            layer.self_attn,
            mixed,
            cos,
            sin,
            cache_position,
            k_cache,
            v_cache,
        )
        x = hc_post(x, y, inject)
        mixed, inject = self._hyper_in(
            layer.mlp_hyper_connection, x, self.mlp_norm
        )
        x = hc_post(x, self._moe(0, layer.mlp, mixed), inject)
        mixed, _ = self._hyper_in(
            self.weights.hyper_connection_mixer, x, self.mixer_norm
        )
        return x, mixed, k_cache, v_cache


class Qwen4MtpKv(nn.Module):
    """Update only the K/V cache from known target rows."""

    def __init__(self, step):
        super().__init__()
        self.step = step

    def forward(self, embeds, streams, cache_position, k_cache, v_cache):
        step = self.step
        layer = step.weights.layers[0]
        attn = layer.self_attn
        x, cos, sin = step._inputs(embeds, streams, cache_position)
        mixed, _ = step._hyper_in(
            layer.attn_hyper_connection, x, step.attn_norm
        )
        rows = embeds.shape[0]
        # The unused query is a constant. Use the same key normalization
        # and rotary implementation as the graph that drafts.
        _, _, key = qk_norm_rope(
            embeds.new_zeros((rows, 2 * attn.head_dim)),
            attn.k_proj(mixed),
            step.k_norm0,
            step.k_norm0,
            cos,
            sin,
            attn.k_norm.eps,
        )
        return cache_update(
            key, attn.v_proj(mixed), k_cache, v_cache, cache_position
        )


def verify_result_roles(specs):
    """Results of Qwen4Verify in the order returned by its forward method."""
    kv, commit = [], []
    for i, (name, _) in enumerate(specs):
        if name.startswith(("k", "v")):
            kv.append(i)
        elif name.startswith(("conv", "ple")):
            commit.append(f"conv_x:{i}")
        elif name.startswith("rec"):
            commit.extend(f"{role}:{i}" for role in ("conv_out", "g", "beta"))
    return [-1, "hidden", *kv, *commit]


class Qwen4Verify(nn.Module):
    """Run every candidate row, retaining the inputs for a later commit."""

    def __init__(self, step: Qwen4Step):
        super().__init__()
        self.step = step

    def forward(self, input_ids, cache_position, ngram, *state):
        step = self.step
        model = step.model.model
        hidden, cos, sin = step._inputs(input_ids, cache_position)
        zero = torch.zeros(1, dtype=torch.int64, device=input_ids.device)
        kv, commit = [], []
        s = 0
        for i, layer in enumerate(model.layers):
            attn_state = state[s : s + 2]
            s += 2
            if layer.ple is not None:
                add, ple_input = step._ple(
                    i,
                    layer.ple,
                    hidden,
                    ngram[0],
                    state[s],
                    zero,
                    return_conv_input=True,
                )
                s += 1
                hidden = hidden + add
            hyper = hidden
            mixed, inject = step._hyper_in(
                layer.attn_hyper_connection,
                hidden,
                getattr(step, f"attn_hyper_connection{i}"),
            )
            if layer.layer_type == "linear_attention":
                y, conv_input, conv_output, g, beta = step._linear_attention(
                    i, layer.linear_attn, mixed, *attn_state, None, zero
                )
                commit.extend((conv_input, conv_output, g, beta))
            else:
                y, k, v = step._attention(
                    i,
                    layer.self_attn,
                    mixed,
                    cos,
                    sin,
                    cache_position,
                    *attn_state,
                )
                kv.extend((k, v))
            if layer.ple is not None:
                commit.append(ple_input)
            hidden = hc_post(hyper, y, inject)
            hyper = hidden
            mixed, inject = step._hyper_in(
                layer.mlp_hyper_connection,
                hidden,
                getattr(step, f"mlp_hyper_connection{i}"),
            )
            y = step._moe(i, layer.mlp, mixed)
            hidden = hc_post(hyper, y, inject)
        mixed, _ = step._hyper_in(
            model.hyper_connection_mixer, hidden, step.mixer_norm
        )
        logits = step.model.lm_head(mixed).unsqueeze(0)
        return (logits, hidden, *kv, *commit)

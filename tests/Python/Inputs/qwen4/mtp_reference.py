"""PyTorch reference for the Qwen4 MTP layer."""

import torch
import torch.nn.functional as F
from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen4


def rope(x, positions, inv_freq):
    """x [batch, heads, rows, dim], positions [batch, rows]"""
    f = positions[:, None, :, None].float() * inv_freq
    cos, sin = torch.cat((f, f), -1).cos(), torch.cat((f, f), -1).sin()
    d = cos.shape[-1]
    r, rest = x[..., :d], x[..., d:]
    turned = torch.cat((-r[..., d // 2 :], r[..., : d // 2]), -1)
    return torch.cat((r * cos + turned * sin, rest), -1)


def attend(q, k, v, mask, groups):
    k, v = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
    return (
        F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        .transpose(1, 2)
        .flatten(2)
    )


def top(hidden, head, k):
    """The k largest logits of every row: ids, values"""
    parts = [(h @ head.T).topk(k, -1) for h in hidden.split(256)]
    return torch.cat([p.indices for p in parts]), torch.cat(
        [p.values for p in parts]
    )


class Mtp:
    def __init__(self, config, load):
        self.config = config
        index = config.layer_types.index("indexed_attention")
        assert index + 1 not in config.ple_layer_ids
        layer = qwen4.Qwen4MoeTextDecoderLayer(config, index).float().eval()
        layer.load_state_dict(
            {k: load("mtp.layers.0." + k) for k in layer.state_dict()}
        )
        self.layer, self.attn = layer, layer.self_attn
        self.mixer = qwen4.Qwen4MoeTextGatedResidual(
            config, use_combine=False
        ).float()
        self.mixer.load_state_dict(
            {
                k: load("mtp.hyper_connection_mixer." + k)
                for k in self.mixer.state_dict()
            }
        )
        self.norms, self.fcs = {}, {}
        for name, size in (
            ("embedding", config.hidden_size),
            ("hidden", config.hidden_size * config.hc_count),
        ):
            self.norms[name] = qwen4.Qwen4MoeTextRMSNorm(
                size, eps=config.rms_norm_eps
            )
            self.norms[name].load_state_dict(
                {"weight": load(f"mtp.pre_fc_norm_{name}.weight")}
            )
            self.fcs[name] = load(f"mtp.fc_{name}.weight")
        self.inv_freq = qwen4.Qwen4MoeTextRotaryEmbedding(config).inv_freq

    def step(self, streams, embeds, positions, past, visible):
        """One draft step of n rows. streams [n, 4 h], embeds [n, h]. past:
        [(keys, values)] of earlier steps; the first is shared by the rows,
        which see visible [n, tokens] of it. Without past, the rows are one
        sequence. Returns the streams, the mixed hidden and the own keys."""
        c, attn = self.config, self.attn
        n, h = embeds.shape
        x = F.linear(
            self.norms["hidden"](streams).view(n, c.hc_count, h),
            self.fcs["hidden"],
        )
        x = (
            x
            + F.linear(self.norms["embedding"](embeds), self.fcs["embedding"])[
                :, None
            ]
        ).view(1, n, -1)
        mixed, x, inject = self.layer.attn_hyper_connection(x)
        rows = mixed.view(n, 1, h)
        q, gate = (
            attn.q_proj(rows).view(n, 1, -1, 2 * attn.head_dim).chunk(2, -1)
        )
        k = attn.k_proj(rows).view(n, 1, -1, attn.head_dim)
        v = attn.v_proj(rows).view(n, 1, -1, attn.head_dim).transpose(1, 2)
        q = rope(
            attn.q_norm(q).transpose(1, 2), positions[:, None], self.inv_freq
        )
        k = rope(
            attn.k_norm(k).transpose(1, 2), positions[:, None], self.inv_freq
        )
        if not past:
            # [1, heads, n, dim], as one sequence
            own = (k.transpose(0, 2), v.transpose(0, 2))
            q = q.transpose(0, 2)
            y = attend(q, *own, visible, attn.num_key_value_groups).view(
                n, 1, -1
            )
        else:
            (k0, v0), *later = past
            keys = torch.cat(
                [k0.expand(n, -1, -1, -1), *(a for a, _ in later), k], 2
            )
            values = torch.cat(
                [v0.expand(n, -1, -1, -1), *(b for _, b in later), v], 2
            )
            mask = F.pad(visible, (0, len(later) + 1), value=True)[
                :, None, None
            ]
            y = attend(q, keys, values, mask, attn.num_key_value_groups)
            own = (k, v)
        y = attn.o_proj(y * torch.sigmoid(gate.reshape(n, 1, -1))).view(1, n, h)
        x = x + (y.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)
        mixed, x, inject = self.layer.mlp_hyper_connection(x)
        x = x + (
            self.layer.mlp(mixed).unsqueeze(-2) * inject.unsqueeze(-1)
        ).flatten(-2)
        return x[0], self.mixer(x)[0], own

    def drafts(self, ids, streams, embed, head, steps=3):
        """[n, steps]: row i drafts the tokens after ids[i + 1]."""
        n = len(ids) - 1
        assert n + steps <= self.config.indexer_budget  # the indexer keeps all
        positions = torch.arange(n)
        visible = torch.ones(n, n, dtype=torch.bool).tril()
        x, hidden, own = self.step(
            streams[:n].float(), embed[ids[1:]], positions, [], visible
        )
        past, out = [own], [top(hidden, head, 1)[0][:, 0]]
        for s in range(1, steps):
            x, hidden, own = self.step(
                x, embed[out[-1]], positions + s, past, visible
            )
            past.append(own)
            out.append(top(hidden, head, 1)[0][:, 0])
        return torch.stack(out, 1)

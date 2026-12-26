#!/usr/bin/env python3
# ===- import_smolvlm2.py - SmolVLM2-500M AOT importer --------------===//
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
"""Static vision, prefill and cached single-token decode for SmolVLM2."""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph import GraphDriver
from buddy.compiler.graph.transform import simply_fuse
from buddy.compiler.graph.transform.pack_decode_weights import (
    align_graph_parameters,
    pack_shared_matmul_weights,
)
from buddy.compiler.ops import tosa
from safetensors import safe_open
from torch import nn
from torch._inductor.decomposition import decompositions
from torch.nn import functional as F

sys.path.insert(
    0, str(Path(__file__).resolve().parents[3] / "tools" / "buddy-codegen")
)
from gen_config import derive_named_stage  # noqa: E402


def parameter(x):
    return nn.Parameter(x.contiguous(), requires_grad=False)


class Linear(nn.Module):
    """Store the RHS in the order consumed by a two-dimensional matmul."""

    def __init__(self, weights, name, bias=False):
        super().__init__()
        self.weight = parameter(weights.pop(name + ".weight").t())
        self.bias = parameter(weights.pop(name + ".bias")) if bias else None

    def forward(self, x):
        y = x @ self.weight
        return y if self.bias is None else y + self.bias


class Norm(nn.Module):
    def __init__(self, weights, name, eps, center):
        super().__init__()
        self.scale = parameter(weights.pop(name + ".weight"))
        self.bias = parameter(weights.pop(name + ".bias")) if center else None
        self.eps = eps

    def forward(self, x):
        h = x.float()
        if self.bias is not None:
            h = h - h.mean(-1, keepdim=True)
        h = h * torch.rsqrt((h * h).mean(-1, keepdim=True) + self.eps)
        h = h.to(x.dtype) * self.scale
        return h if self.bias is None else h + self.bias


def rotate(x, cos, sin):
    half = x.shape[-1] // 2
    swapped = torch.cat((-x[..., half:], x[..., :half]), -1)
    return x * cos + swapped * sin


class Block(nn.Module):
    def __init__(self, weights, prefix, config, vision):
        super().__init__()
        self.vision = vision
        self.heads = config["num_attention_heads"]
        self.dim = config["hidden_size"] // self.heads
        self.kv = config.get("num_key_value_heads", self.heads)
        eps = (
            config.get("layer_norm_eps", 1e-6)
            if vision
            else config["rms_norm_eps"]
        )
        self.pre = Norm(
            weights,
            prefix + ("layer_norm1" if vision else "input_layernorm"),
            eps,
            vision,
        )
        self.post = Norm(
            weights,
            prefix + ("layer_norm2" if vision else "post_attention_layernorm"),
            eps,
            vision,
        )

        def linear(name):
            return Linear(weights, prefix + name, vision)

        self.q = linear("self_attn.q_proj")
        self.k = linear("self_attn.k_proj")
        self.v = linear("self_attn.v_proj")
        self.proj = linear(
            "self_attn.out_proj" if vision else "self_attn.o_proj"
        )
        self.up = linear("mlp.fc1" if vision else "mlp.up_proj")
        self.down = linear("mlp.fc2" if vision else "mlp.down_proj")
        if not vision:
            self.gate = linear("mlp.gate_proj")

    def repeat_kv(self, x):
        h, n, d = x.shape
        groups = self.heads // h
        return (
            x.view(h, 1, n, d).expand(h, groups, n, d).reshape(self.heads, n, d)
        )

    def forward(self, x, cos=None, sin=None, mask=None, past=None):
        n, d = x.shape
        h = self.pre(x)
        q = self.q(h).view(n, self.heads, self.dim).transpose(0, 1)
        k = self.k(h).view(n, self.kv, self.dim).transpose(0, 1)
        v = self.v(h).view(n, self.kv, self.dim).transpose(0, 1)
        if not self.vision:
            q = rotate(q, cos, sin)
            k = rotate(k, cos, sin)
            # Cache post-RoPE keys in Q @ K^T order, with time contiguous.
            # Values stay position-major for contiguous row updates.
            key = k.transpose(1, 2).reshape(-1, n)
            value = v.transpose(0, 1).reshape(n, -1)
            if past is None:
                k = self.repeat_kv(k)
                v = self.repeat_kv(v)
            else:
                # Only the new column changes. Masked padding separates it
                # from the valid history in the fixed-capacity graph.
                kt = torch.cat((past[0], key), 1).view(self.kv, self.dim, -1)
                v = (
                    torch.cat((past[1], value), 0)
                    .view(-1, self.kv, self.dim)
                    .transpose(0, 1)
                )
                q = q.reshape(self.kv, self.heads // self.kv, self.dim)
        if past is None:
            kt = k.transpose(1, 2)
        scores = torch.bmm(q, kt) * (self.dim**-0.5)
        if mask is not None:
            scores = scores + mask
        probs = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        attn = torch.bmm(probs, v)
        if past is None:
            attn = attn.transpose(0, 1)
        attn = attn.reshape(n, d)
        x = x + self.proj(attn)
        h = self.post(x)
        if self.vision:
            hidden = F.gelu(self.up(h), approximate="tanh")
        else:
            hidden = F.silu(self.gate(h)) * self.up(h)
        x = x + self.down(hidden)
        return x if self.vision else (x, key, value)


class Vision(nn.Module):
    def __init__(self, weights, cfg):
        super().__init__()
        v = cfg["vision_config"]
        prefix = "model.vision_model."
        self.patch = v["patch_size"]
        self.side = v["image_size"] // self.patch
        self.scale = cfg["scale_factor"]
        emb = prefix + "embeddings."
        patch = emb + "patch_embedding"
        self.kernel = parameter(weights.pop(patch + ".weight").flatten(1).t())
        self.bias = parameter(weights.pop(patch + ".bias"))
        self.position = parameter(
            weights.pop(emb + "position_embedding.weight")
        )
        self.layers = nn.ModuleList(
            Block(weights, prefix + f"encoder.layers.{i}.", v, True)
            for i in range(v.get("num_hidden_layers", 12))
        )
        self.norm = Norm(
            weights,
            prefix + "post_layernorm",
            v.get("layer_norm_eps", 1e-6),
            True,
        )
        self.connector = Linear(
            weights, "model.connector.modality_projection.proj"
        )

    def forward(self, pixels):
        # One real tile, without padding. All patch positions are valid.
        s, p = self.side, self.patch
        patches = pixels.reshape(3, s, p, s, p).permute(1, 3, 0, 2, 4)
        x = (
            patches.reshape(s * s, 3 * p * p) @ self.kernel
            + self.bias
            + self.position
        )
        for block in self.layers:
            x = block(x)
        # Preserve row/column order within each pixel-shuffle block.
        r = self.scale
        h = self.norm(x).reshape(s // r, r, s // r, r, x.shape[-1])
        features = h.permute(0, 2, 1, 3, 4).reshape((s // r) ** 2, -1)
        return self.connector(features)


class Text(nn.Module):
    def __init__(self, weights, cfg, spec):
        super().__init__()
        t = cfg["text_config"]
        prefix = "model.text_model."
        self.embedding = parameter(weights.pop(prefix + "embed_tokens.weight"))
        self.layers = nn.ModuleList(
            Block(weights, prefix + f"layers.{i}.", t, False)
            for i in range(t["num_hidden_layers"])
        )
        self.norm = Norm(weights, prefix + "norm", t["rms_norm_eps"], False)
        self.lm_head = Linear(weights, "lm_head")
        seq = spec["max_seq_len"]
        dim = t["head_dim"]
        freq = 1.0 / (
            t["rope_theta"] ** (torch.arange(0, dim, 2).float() / dim)
        )
        angles = torch.outer(torch.arange(seq).float(), freq).repeat(1, 2)
        # Generate the small RoPE tables once, avoiding FP32 vector
        # transcendental approximations at FP16 rounding boundaries.
        angles = angles.double()
        self.cos = parameter(angles.cos().to(self.embedding.dtype))
        self.sin = parameter(angles.sin().to(self.embedding.dtype))
        self.mask = parameter(
            torch.full(
                (seq, seq),
                torch.finfo(self.embedding.dtype).min,
                dtype=self.embedding.dtype,
            ).triu(1)
        )

    def forward(self, ids, features, position):
        # The chat template places all image tokens after the five-token
        # prefix. Causality keeps padding on the right invisible to real tokens.
        h = F.embedding(ids, self.embedding).reshape(
            -1, self.embedding.shape[1]
        )
        x = torch.cat((h[:5], features, h[5:]), dim=0)
        cos, sin, mask = self.cos, self.sin, self.mask
        seq = x.shape[0]
        if seq < cos.shape[0]:
            # Both capacities index the same full-size weight tables.
            cos, sin, mask = cos[:seq], sin[:seq], mask[:seq, :seq]
        keys, values = [], []
        for block in self.layers:
            x, key, value = block(x, cos, sin, mask)
            keys.append(key)
            values.append(value)
        last = F.embedding(position.view(1, 1), x).reshape(1, -1)
        return self.lm_head(self.norm(last)), torch.cat(keys), torch.cat(values)


class Decode(nn.Module):
    def __init__(self, text):
        super().__init__()
        self.embedding = text.embedding
        self.cos, self.sin = text.cos, text.sin
        self.layers = text.layers
        self.norm, self.lm_head = text.norm, text.lm_head

    def forward(self, token, position, key_cache, value_cache, mask):
        x = F.embedding(token.view(1, 1), self.embedding).reshape(1, -1)
        cos = F.embedding(position.view(1, 1), self.cos).reshape(1, -1)
        sin = F.embedding(position.view(1, 1), self.sin).reshape(1, -1)
        seq = key_cache.shape[1]
        keys, values = [], []
        for i, block in enumerate(self.layers):
            width = block.kv * block.dim
            past = (
                key_cache[i * width : (i + 1) * width, : seq - 1],
                value_cache[i * seq : (i + 1) * seq - 1],
            )
            x, k, v = block(x, cos, sin, mask, past)
            keys.append(k)
            values.append(v)
        return self.lm_head(self.norm(x)), torch.cat(keys), torch.cat(values)


def load_stages(path, spec):
    cfg = json.loads((path / "config.json").read_text())
    proc = json.loads((path / "processor_config.json").read_text())
    t, v = cfg["text_config"], cfg["vision_config"]
    if (
        cfg["model_type"] != "smolvlm"
        or v["image_size"] != spec["image_size"]
        or cfg["image_token_id"] != 49190
        or t["num_attention_heads"] * t["head_dim"] != t["hidden_size"]
        or t["num_attention_heads"] % t["num_key_value_heads"] != 0
        or t.get("hidden_act", "silu") != "silu"
        or v.get("hidden_act", "gelu_pytorch_tanh") != "gelu_pytorch_tanh"
        or t["hidden_size"] != spec["hidden_size"]
        or t["vocab_size"] != spec["vocab_size"]
        or proc["image_seq_len"] != spec["num_image_tokens"]
        or (v["image_size"] // v["patch_size"] // cfg["scale_factor"]) ** 2
        != proc["image_seq_len"]
        or not proc["image_seq_len"] + 11
        <= spec["max_seq_len"]
        <= t["max_position_embeddings"]
    ):
        raise ValueError(
            "Incompatible single-image model, processor or sequence length"
        )
    dtype = {"f16": torch.float16, "f32": torch.float32}[spec["precision"]]
    with safe_open(path / "model.safetensors", framework="pt") as sf:
        weights = {name: sf.get_tensor(name).to(dtype) for name in sf.keys()}
    vision, text = Vision(weights, cfg), Text(weights, cfg, spec)
    if weights:
        raise ValueError(f"Unused checkpoint tensors: {list(weights)}")
    return vision.eval(), text.eval()


def trace(stage, module, example):
    compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=decompositions,
        func_name=stage,
    )
    graphs = compiler.importer(module, *example)
    if len(graphs) != 1:
        raise RuntimeError(f"{stage}: expected one graph, got {len(graphs)}")
    graph = graphs[0]
    params = compiler.imported_params[graph]
    if len(params) != len(list(module.parameters())):
        raise ValueError(
            f"{stage}: incomplete graph, captured {len(params)} tensors"
        )
    return graph, list(params)


def share_text_weights(
    text_graph,
    params,
    decode_graph,
    step_params,
    ime_shapes,
    layers,
    *,
    extra_pairs=(),
):
    shared = align_graph_parameters(
        text_graph, params, decode_graph, step_params
    )
    weights = {}
    if ime_shapes:
        weights = pack_shared_matmul_weights(
            (text_graph, params),
            (decode_graph, step_params),
            ime_shapes,
            extra_pairs=extra_pairs,
        )
        expected = 7 * layers + 1
        if len(weights) != expected:
            raise ValueError(f"Expected {expected} packed projections")
        print(f"Packed {len(weights)} shared IME projections", flush=True)

    return shared, [weights.get(param, param) for param in params]


def export(stage, graph, output):
    graph.fuse_ops([simply_fuse])
    name = stage + "_subgraph"
    graph.op_groups[name] = graph.op_groups.pop("subgraph0")
    graph.group_map_device[name] = graph.group_map_device.pop("subgraph0")
    driver = GraphDriver(graph)
    subgraph = driver.subgraphs[0]
    subgraph.lower_to_top_level_ir()
    (output / f"{name}.mlir").write_text(str(subgraph._imported_module))
    (output / f"{stage}_forward.mlir").write_text(
        str(driver.construct_main_graph(True))
    )


def write_weights(stream, params, dtype):
    elements = 0
    for param in params:
        if param.dtype != dtype:
            raise ValueError("Mixed parameter dtypes")
        param.detach().contiguous().numpy().tofile(stream)
        elements += param.numel()
    return elements


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    # Packing and lowering must agree on the same validated panel layout.
    shapes = derive_named_stage(spec, "decode")["shared_shapes"]
    output = args.output_dir
    output.mkdir(exist_ok=True, parents=True)
    torch._dynamo.config.suppress_errors = False
    vision, text = load_stages(Path(os.environ["SMOLVLM2_MODEL_PATH"]), spec)
    dtype = vision.kernel.dtype
    size, count = spec["image_size"], spec["num_image_tokens"]
    pixels = torch.zeros(1, 1, 3, size, size, dtype=dtype)
    features = torch.zeros(count, spec["hidden_size"], dtype=dtype)
    seq = spec["max_seq_len"]
    short = spec.get("short_seq_len")
    if short is not None and not count < short < seq:
        raise ValueError("Invalid short context capacity")
    layers = len(text.layers)
    width = text.layers[0].kv * text.layers[0].dim

    def trace_text(capacity, suffix):
        ids = torch.zeros(1, capacity - count, dtype=torch.long)
        position = torch.tensor([capacity - 2], dtype=torch.long)
        token = torch.zeros(1, dtype=torch.long)
        keys = torch.zeros(layers * width, capacity, dtype=dtype)
        values = torch.zeros(layers * capacity, width, dtype=dtype)
        mask = torch.zeros(1, capacity, dtype=dtype)
        return (
            trace("text" + suffix, text, (ids, features, position)),
            trace(
                "decode" + suffix,
                Decode(text).eval(),
                (token, position, keys, values, mask),
            ),
        )

    with (output / "arg0.data").open("wb") as stream:
        image_graph, image_params = trace("vision", vision, (pixels,))
        export("vision", image_graph, output)
        nv = write_weights(stream, image_params, dtype)
        (prefill, params), (step, step_params) = trace_text(seq, "")
        short_pair = trace_text(short, "_short") if short is not None else None
        step, shared = share_text_weights(
            prefill,
            params,
            step,
            step_params,
            shapes,
            layers,
            extra_pairs=[short_pair] if short_pair else [],
        )
        if short_pair:
            for name, stage in zip(
                ("text_short", "decode_short"), short_pair, strict=True
            ):
                export(
                    name,
                    align_graph_parameters(prefill, params, *stage),
                    output,
                )
        export("text", prefill, output)
        export("decode", step, output)
        nt = write_weights(stream, shared, dtype)
    abi = {
        "vision_elements": nv,
        "shared_text_elements": nt,
        "kv_layers": layers,
        "kv_width": width,
        "precision": spec["precision"],
    }
    if short is not None:
        abi["short_seq_len"] = short
    (output / "forward_abi.json").write_text(json.dumps(abi))


if __name__ == "__main__":
    main()

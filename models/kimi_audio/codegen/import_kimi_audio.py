#!/usr/bin/env python3
# ===- import_kimi_audio.py - Kimi-Audio-7B-Instruct AOT importer --------===//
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
# Clean, non-mutating AOT importer for moonshotai/Kimi-Audio-7B-Instruct.
#
# Supports two precisions with ZERO weight duplication between Prefill and
# Decode:
# - precision="f16": single shared arg0.data (19.47 GB FP16)
# - precision="w8a16": shared arg0.data (1.21 GB FP16 embed/norms/biases/scales)
#   + arg1.data (9.13 GB INT8 per-column quantized Linear weights) = 10.34 GB.
#
# ===----------------------------------------------------------------------===//

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph import GraphDriver
from buddy.compiler.graph.operation import *  # noqa: F403
from buddy.compiler.graph.transform import (
    gqa_attention_fusion,
    pack_quantized_matmul_weights,
    simply_fuse,
)
from buddy.compiler.ops import tosa
from safetensors import safe_open
from torch._inductor.decomposition import decompositions as inductor_decomp


class TransposedLinear(nn.Module):
    """FP16/F32 Linear layer storing weights pre-transposed as [K, N]."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight_t = nn.Parameter(torch.empty((in_features, out_features)))
        if bias:
            self.bias = nn.Parameter(torch.empty((out_features,)))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features)
        out = torch.matmul(x_2d, self.weight_t)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*orig_shape, self.out_features)


class W8A16Linear(nn.Module):
    """INT8 per-column weight + FP16 activation Linear layer.

    Matches Buddy's `-dequant-matmul-vectorization-decode` pattern:
      cast(i8 -> f16) -> mul(cast, scale[1, N]) -> matmul(x_2d, w_deq)
    so Decode fuses away the intermediate FP16 weight buffer and streams 1-byte
    INT8 weights directly, while Prefill lowers matmul to A100 FP16 IME GEMM.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight_i8 = nn.Parameter(
            torch.empty((in_features, out_features), dtype=torch.int8),
            requires_grad=False,
        )
        self.weight_scale = nn.Parameter(
            torch.empty((1, out_features), dtype=torch.float16),
            requires_grad=False,
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty((out_features,), dtype=torch.float16),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features)
        w_deq = self.weight_i8.to(x.dtype) * self.weight_scale
        out = torch.matmul(x_2d, w_deq)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*orig_shape, self.out_features)


def make_linear(in_f: int, out_f: int, bias: bool, precision: str) -> nn.Module:
    if precision == "w8a16":
        return W8A16Linear(in_f, out_f, bias=bias)
    return TransposedLinear(in_f, out_f, bias=bias)


class KimiRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((hidden_size,)))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.to(torch.float32)
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        normed = (xf * torch.rsqrt(var + self.eps)).to(orig_dtype)
        return normed * self.weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    bsz, nkv, slen, head_dim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(bsz, nkv, n_rep, slen, head_dim)
        .reshape(bsz, nkv * n_rep, slen, head_dim)
    )


class KimiAttention(nn.Module):
    def __init__(self, cfg: dict, precision: str):
        super().__init__()
        self.hidden_size = int(cfg["hidden_size"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = make_linear(
            self.hidden_size, self.num_heads * self.head_dim, True, precision
        )
        self.k_proj = make_linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, True, precision
        )
        self.v_proj = make_linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, True, precision
        )
        self.o_proj = make_linear(
            self.num_heads * self.head_dim, self.hidden_size, False, precision
        )

    def forward_prefill(self, hidden_states, cos, sin, attn_mask):
        bsz, seq_len, _ = hidden_states.shape
        q = (
            self.q_proj(hidden_states)
            .view(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(hidden_states)
            .view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(hidden_states)
            .view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        q = (q * cos) + (_rotate_half(q) * sin)
        k = (k * cos) + (_rotate_half(k) * sin)

        k_rep = _repeat_kv(k, self.num_kv_groups)
        v_rep = _repeat_kv(v, self.num_kv_groups)
        q_scaled = q * self.scale
        scores = torch.matmul(q_scaled, k_rep.transpose(2, 3)) + attn_mask
        probs = torch.softmax(scores.to(torch.float32), dim=-1).to(q.dtype)
        attn_out = (
            torch.matmul(probs, v_rep)
            .transpose(1, 2)
            .reshape(bsz, seq_len, self.hidden_size)
        )
        return self.o_proj(attn_out), k, v

    def forward_decode(
        self, hidden_states, cos, sin, past_k, past_v, attn_mask, position
    ):
        q = (
            self.q_proj(hidden_states)
            .view(1, 1, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(hidden_states)
            .view(1, 1, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(hidden_states)
            .view(1, 1, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        q = (q * cos) + (_rotate_half(q) * sin)
        k = (k * cos) + (_rotate_half(k) * sin)

        # As in the shared Decode pipeline, index updates lower to vector
        # writes into the caller-owned KV buffers via eliminate-memref-copy.
        full_k = torch.index_copy(past_k, 2, position, k)
        full_v = torch.index_copy(past_v, 2, position, v)
        k_rep = _repeat_kv(full_k, self.num_kv_groups)
        v_rep = _repeat_kv(full_v, self.num_kv_groups)

        q_scaled = q * self.scale
        scores = torch.matmul(q_scaled, k_rep.transpose(2, 3)) + attn_mask
        probs = torch.softmax(scores.to(torch.float32), dim=-1).to(q.dtype)
        attn_out = (
            torch.matmul(probs, v_rep)
            .transpose(1, 2)
            .reshape(1, 1, self.hidden_size)
        )
        return self.o_proj(attn_out)


class KimiMLP(nn.Module):
    def __init__(self, cfg: dict, precision: str):
        super().__init__()
        h = int(cfg["hidden_size"])
        inter = int(cfg["intermediate_size"])
        self.gate_proj = make_linear(h, inter, False, precision)
        self.up_proj = make_linear(h, inter, False, precision)
        self.down_proj = make_linear(inter, h, False, precision)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class KimiDecoderLayer(nn.Module):
    def __init__(self, cfg: dict, precision: str):
        super().__init__()
        h = int(cfg["hidden_size"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.input_layernorm = KimiRMSNorm(h, eps)
        self.self_attn = KimiAttention(cfg, precision)
        self.post_attention_layernorm = KimiRMSNorm(h, eps)
        self.mlp = KimiMLP(cfg, precision)

    def forward_prefill(self, x, cos, sin, attn_mask):
        attn_out, k, v = self.self_attn.forward_prefill(
            self.input_layernorm(x), cos, sin, attn_mask
        )
        x = x + attn_out
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, k, v

    def forward_decode(self, x, cos, sin, past_k, past_v, attn_mask, position):
        attn_out = self.self_attn.forward_decode(
            self.input_layernorm(x),
            cos,
            sin,
            past_k,
            past_v,
            attn_mask,
            position,
        )
        x = x + attn_out
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class KimiAudioCore(nn.Module):
    def __init__(self, cfg: dict, precision: str = "f16"):
        super().__init__()
        self.cfg = cfg
        self.precision = precision
        self.mimo_branch_idx = int(
            cfg.get("kimia_mimo_transformer_from_layer_index", 21)
        )
        self.num_main_layers = int(cfg["num_hidden_layers"])
        self.num_mimo_layers = int(cfg["kimia_mimo_layers"])
        h = int(cfg["hidden_size"])
        v = int(cfg["vocab_size"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))

        self.embed_tokens = nn.Embedding(v, h)
        self.layers = nn.ModuleList(
            [
                KimiDecoderLayer(cfg, precision)
                for _ in range(self.num_main_layers)
            ]
        )
        self.norm = KimiRMSNorm(h, eps)
        self.mimo_layers = nn.ModuleList(
            [
                KimiDecoderLayer(cfg, precision)
                for _ in range(self.num_mimo_layers)
            ]
        )
        self.mimo_norm = KimiRMSNorm(h, eps)
        self.lm_head = make_linear(h, v, False, precision)
        self.mimo_output = make_linear(h, v, False, precision)


class KimiPrefillWrapper(nn.Module):
    def __init__(self, core: KimiAudioCore):
        super().__init__()
        self.core = core

    def forward(self, input_ids, cos, sin, attn_mask):
        h = self.core.embed_tokens(input_ids)
        ks, vs = [], []
        mimo_h = None
        for idx, layer in enumerate(self.core.layers):
            h, k, v = layer.forward_prefill(h, cos, sin, attn_mask)
            ks.append(k)
            vs.append(v)
            if idx == self.core.mimo_branch_idx:
                mimo_h = h
        h = self.core.norm(h)
        for layer in self.core.mimo_layers:
            mimo_h, k, v = layer.forward_prefill(mimo_h, cos, sin, attn_mask)
            ks.append(k)
            vs.append(v)
        mimo_h = self.core.mimo_norm(mimo_h)

        text_logits = self.core.lm_head(h[:, -1:, :]).to(torch.float32)
        audio_logits = self.core.mimo_output(mimo_h[:, -1:, :]).to(
            torch.float32
        )
        return (
            text_logits,
            audio_logits,
            torch.cat(ks, dim=0),
            torch.cat(vs, dim=0),
        )


class KimiDecodeWrapper(nn.Module):
    def __init__(self, core: KimiAudioCore):
        super().__init__()
        self.core = core

    def forward(
        self, input_ids, cache_k, cache_v, cos, sin, attn_mask, position
    ):
        h = self.core.embed_tokens(input_ids)
        mimo_h = None
        for idx, layer in enumerate(self.core.layers):
            h = layer.forward_decode(
                h,
                cos,
                sin,
                cache_k[idx : idx + 1],
                cache_v[idx : idx + 1],
                attn_mask,
                position,
            )
            if idx == self.core.mimo_branch_idx:
                mimo_h = h
        h = self.core.norm(h)
        offset = self.core.num_main_layers
        for m_idx, layer in enumerate(self.core.mimo_layers):
            kv_idx = offset + m_idx
            mimo_h = layer.forward_decode(
                mimo_h,
                cos,
                sin,
                cache_k[kv_idx : kv_idx + 1],
                cache_v[kv_idx : kv_idx + 1],
                attn_mask,
                position,
            )
        mimo_h = self.core.mimo_norm(mimo_h)

        text_logits = self.core.lm_head(h).to(torch.float32)
        audio_logits = self.core.mimo_output(mimo_h).to(torch.float32)
        return text_logits, audio_logits


def load_kimi_weights(
    model_dir: str, core: KimiAudioCore, act_dtype: torch.dtype, precision: str
):
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(index_path, encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]

    open_files = {}
    sd = {}
    t0 = time.time()
    for name, filename in weight_map.items():
        if "vq_adaptor" in name or "rotary_emb.inv_freq" in name:
            continue
        if filename not in open_files:
            open_files[filename] = safe_open(
                os.path.join(model_dir, filename), framework="pt", device="cpu"
            )
        raw = open_files[filename].get_tensor(name)
        key = name[6:] if name.startswith("model.") else name
        if (
            key.endswith(".weight")
            and key != "embed_tokens.weight"
            and raw.ndim == 2
        ):
            base_key = key[: -len(".weight")]
            if precision == "w8a16":
                w_kn = raw.float().t().contiguous()
                scale = (
                    w_kn.abs().amax(dim=0, keepdim=True).clamp(min=1e-8) / 127.0
                )
                q = torch.round(w_kn / scale).clamp(-127, 127).to(torch.int8)
                sd[base_key + ".weight_i8"] = q
                sd[base_key + ".weight_scale"] = scale.to(act_dtype)
            else:
                sd[base_key + ".weight_t"] = raw.to(act_dtype).t().contiguous()
        else:
            sd[key] = raw.to(act_dtype)
    open_files.clear()
    missing, unexpected = core.load_state_dict(sd, strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    print(
        f"[import_kimi_audio] Loaded {len(sd)} tensors (precision={precision}) "
        f"in {time.time() - t0:.2f}s"
    )


def _row_major_strides(dims):
    strides = [1] * len(dims)
    for k in range(len(dims) - 2, -1, -1):
        strides[k] = strides[k + 1] * dims[k + 1]
    return strides


def _strided_type(dims_str, ty, off):
    if off == 0:
        return f"memref<{dims_str}x{ty}>"
    dims = [int(d) for d in dims_str.split("x")]
    st = ", ".join(str(s) for s in _row_major_strides(dims))
    return f"memref<{dims_str}x{ty}, strided<[{st}], offset: {off}>>"


def remap_decode_forward(
    dec_forward_ir: str,
    dec_params: list,
    prefill_dtypes: list,
    prefill_param_map: dict,
    prefill_totals: dict,
) -> str:
    dec_dtypes = sorted({p.dtype for p in dec_params}, key=str)
    mlir_type_names = {
        torch.float16: "f16",
        torch.float32: "f32",
        torch.int8: "i8",
    }
    dec_lines = dec_forward_ir.splitlines()

    for dec_arg_idx, dtype in enumerate(dec_dtypes):
        dtype_params = [p for p in dec_params if p.dtype == dtype]
        dec_total = sum(p.numel() for p in dtype_params)
        prefill_arg_idx = prefill_dtypes.index(dtype)
        prefill_total = prefill_totals[prefill_arg_idx]
        mlir_ty = mlir_type_names[dtype]

        offset_map = {}
        old_off = 0
        for param in dtype_params:
            key = (param.data_ptr(), param.numel())
            if key not in prefill_param_map:
                raise RuntimeError(
                    f"Decode param ({dtype}, numel={param.numel()}) not found in Prefill params"
                )
            p_arg, p_off = prefill_param_map[key]
            assert p_arg == prefill_arg_idx
            offset_map[(old_off, param.numel())] = p_off
            old_off += param.numel()

        ssa_remap = {}
        new_lines = []
        subview_pat = re.compile(
            rf"^(\s*)(%\S+)\s*=\s*memref\.subview\s+%arg{dec_arg_idx}\[(\d+)\]\s+\[(\d+)\]\s+\[1\]\s*:\s*memref<{dec_total}x{mlir_ty}>\s+to\s+(.+)$"
        )
        expand_pat = re.compile(
            rf"^(\s*)(%\S+)\s*=\s*memref\.expand_shape\s+(%\S+)\s+(\[.+?\]\s+output_shape\s+\[.+?\])\s*:\s*(memref<.+?>)\s+into\s+memref<([\dx]+)x{mlir_ty}(?:,\s*strided<\[[^\]]+\],\s*offset:\s*\d+>)?>\s*$"
        )
        cast_pat = re.compile(
            r"^(\s*)(%\S+)\s*=\s*memref\.cast\s+(%\S+)\s*:\s*(memref<.+?>)\s+to\s+(.+)$"
        )

        for line in dec_lines:
            if f"%arg{dec_arg_idx}: memref<{dec_total}x{mlir_ty}>" in line:
                line = line.replace(
                    f"%arg{dec_arg_idx}: memref<{dec_total}x{mlir_ty}>",
                    f"%arg{dec_arg_idx}: memref<{prefill_total}x{mlir_ty}>",
                )
                new_lines.append(line)
                continue
            m = subview_pat.match(line)
            if m:
                indent, res, o_str, s_str, _ = m.groups()
                o_val, s_val = int(o_str), int(s_str)
                if (o_val, s_val) not in offset_map:
                    raise RuntimeError(
                        f"Unmapped decode subview offset={o_val} size={s_val} on %arg{dec_arg_idx}"
                    )
                new_o = offset_map[(o_val, s_val)]
                new_ty = _strided_type(str(s_val), mlir_ty, new_o)
                ssa_remap[res] = (new_o, new_ty)
                new_lines.append(
                    f"{indent}{res} = memref.subview %arg{dec_arg_idx}[{new_o}] [{s_val}] [1] "
                    f": memref<{prefill_total}x{mlir_ty}> to {new_ty}"
                )
                continue
            m = expand_pat.match(line)
            if m and m.group(3) in ssa_remap:
                indent, res, src_ssa, middle, _, out_dims = m.groups()
                new_o, src_ty = ssa_remap[src_ssa]
                out_ty = _strided_type(out_dims, mlir_ty, new_o)
                ssa_remap[res] = (new_o, out_ty)
                new_lines.append(
                    f"{indent}{res} = memref.expand_shape {src_ssa} {middle} "
                    f": {src_ty} into {out_ty}"
                )
                continue
            m = cast_pat.match(line)
            if m and m.group(3) in ssa_remap:
                indent, res, src_ssa, _, dst_ty = m.groups()
                _, src_ty = ssa_remap[src_ssa]
                new_lines.append(
                    f"{indent}{res} = memref.cast {src_ssa} : {src_ty} to {dst_ty}"
                )
                continue
            new_lines.append(line)
        dec_lines = new_lines

    return "\n".join(dec_lines) + "\n"


def main():
    parser = argparse.ArgumentParser(
        description="Kimi-Audio-7B-Instruct AOT importer"
    )
    parser.add_argument("--spec", required=True, help="Variant spec JSON")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument(
        "--reuse-existing-weights",
        action="store_true",
        help="Retrace graphs using the existing plain exported weight buffers",
    )
    args = parser.parse_args()

    with open(args.spec, encoding="utf-8") as f:
        spec = json.load(f)

    model_dir = (
        os.environ.get("KIMI_AUDIO_MODEL_PATH")
        or os.environ.get("BUDDY_LOCAL_MODEL_PATH")
        or spec.get("hf_model_path")
    )
    if not model_dir or not os.path.isdir(model_dir):
        raise SystemExit(
            f"[import_kimi_audio] ERROR: local model dir not found: {model_dir!r}"
        )

    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)

    precision = spec.get("precision", "f16")
    act_dtype = (
        torch.float16 if precision in ("f16", "w8a16") else torch.float32
    )
    max_seq_len = int(spec.get("max_seq_len", 64))
    max_cache_len = int(spec.get("max_cache_len", 128))
    kv_cache_enabled = bool(spec.get("kv_cache", True))
    num_kv_layers = int(cfg["num_hidden_layers"]) + int(
        cfg["kimia_mimo_layers"]
    )
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["hidden_size"]) // int(cfg["num_attention_heads"])

    os.makedirs(args.output_dir, exist_ok=True)
    print(
        f"[import_kimi_audio] model={model_dir} precision={precision} "
        f"max_seq_len={max_seq_len} max_cache_len={max_cache_len} "
        f"kv_cache={kv_cache_enabled}"
    )

    if args.reuse_existing_weights:
        paths = [Path(args.output_dir) / "arg0.data"]
        if precision == "w8a16":
            paths.append(Path(args.output_dir) / "arg1.data")
        if not any(path.exists() for path in paths):
            args.reuse_existing_weights = False
        elif not all(path.is_file() for path in paths):
            raise RuntimeError(
                "Incomplete exported weights; refusing partial reuse"
            )

    core = KimiAudioCore(cfg, precision=precision).eval()
    # Cast only float parameters to act_dtype (keep int8 weights intact).
    for p in core.parameters():
        if p.is_floating_point():
            p.data = p.data.to(act_dtype)
    if not args.reuse_existing_weights:
        load_kimi_weights(model_dir, core, act_dtype, precision)

    # 1. Trace Prefill graph
    print("[import_kimi_audio] Tracing Prefill graph...")
    t0 = time.time()
    prefill_compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=inductor_decomp,
        func_name="forward",
    )
    prefill_wrapper = KimiPrefillWrapper(core).eval()
    p_input_ids = torch.zeros((1, max_seq_len), dtype=torch.int64)
    p_cos = torch.ones((1, 1, max_seq_len, head_dim), dtype=act_dtype)
    p_sin = torch.zeros((1, 1, max_seq_len, head_dim), dtype=act_dtype)
    p_mask = torch.zeros((1, 1, max_seq_len, max_seq_len), dtype=act_dtype)

    with torch.no_grad():
        graphs = prefill_compiler.importer(
            prefill_wrapper, p_input_ids, p_cos, p_sin, p_mask
        )
    assert len(graphs) == 1, f"Expected 1 prefill graph, got {len(graphs)}"
    graph = graphs[0]
    params = prefill_compiler.imported_params[graph]
    n_elems = sum(p.numel() for p in params)
    print(
        f"[import_kimi_audio] Prefill traced ({time.time() - t0:.2f}s): "
        f"{len(params)} tensors, {n_elems:,} elems"
    )

    # 2. Trace Decode graph (sharing arg0.data / arg1.data)
    if kv_cache_enabled:
        print("[import_kimi_audio] Tracing Decode (KV-cache) graph...")
        t1 = time.time()
        decode_compiler = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=inductor_decomp,
            func_name="forward_decode_inplace",
        )
        decode_wrapper = KimiDecodeWrapper(core).eval()
        d_position = torch.zeros((1,), dtype=torch.int64)
        d_input_ids = torch.zeros((1, 1), dtype=torch.int64)
        d_cos = torch.ones((1, 1, 1, head_dim), dtype=act_dtype)
        d_sin = torch.zeros((1, 1, 1, head_dim), dtype=act_dtype)
        d_cache_k = torch.zeros(
            (num_kv_layers, num_kv_heads, max_cache_len, head_dim),
            dtype=act_dtype,
        )
        d_cache_v = torch.zeros(
            (num_kv_layers, num_kv_heads, max_cache_len, head_dim),
            dtype=act_dtype,
        )
        d_mask = torch.zeros((1, 1, 1, max_cache_len), dtype=act_dtype)

        with torch.no_grad():
            dec_graphs = decode_compiler.importer(
                decode_wrapper,
                d_input_ids,
                d_cache_k,
                d_cache_v,
                d_cos,
                d_sin,
                d_mask,
                d_position,
            )
        assert len(dec_graphs) == 1, (
            f"Expected 1 decode graph, got {len(dec_graphs)}"
        )
        dec_graph = dec_graphs[0]
        dec_params = decode_compiler.imported_params[dec_graph]
        print(
            f"[import_kimi_audio] Decode traced ({time.time() - t1:.2f}s): "
            f"{len(dec_params)} tensors, {sum(p.numel() for p in dec_params):,} elems"
        )

    graphs_to_export = [graph] + ([dec_graph] if kv_cache_enabled else [])
    plain_params = list(params)
    weight_description = [
        {
            "name": node.name,
            "shape": list(param.shape),
            "dtype": str(param.dtype),
        }
        for node, param in zip(graph.params, plain_params)
    ]
    metadata_path = Path(args.output_dir) / "weights-layout.json"
    metadata = {
        "version": 1,
        "precision": precision,
        "parameters": weight_description,
    }
    if args.reuse_existing_weights:
        # Legacy exports have no metadata. Explicit reuse permits the one-time
        # migration; subsequent reuse also verifies the ordered parameter map.
        if (
            metadata_path.exists()
            and json.loads(metadata_path.read_text()) != metadata
        ):
            raise RuntimeError(
                "Existing weight parameter map does not match the traced model"
            )
        replacements = {}
        for index, dtype in enumerate(
            sorted({p.dtype for p in plain_params}, key=str)
        ):
            bucket = [p for p in plain_params if p.dtype == dtype]
            path = Path(args.output_dir) / f"arg{index}.data"
            count = sum(p.numel() for p in bucket)
            if (
                not path.is_file()
                or path.stat().st_size != count * bucket[0].element_size()
            ):
                raise RuntimeError(
                    f"Existing weight buffer has the wrong size: {path}"
                )
            data = torch.from_file(
                str(path), shared=False, size=count, dtype=dtype
            )
            offset = 0
            for param in bucket:
                key = (param.data_ptr(), param.numel())
                replacements[key] = data[offset : offset + param.numel()].view(
                    param.shape
                )
                offset += param.numel()
        for imported_graph in graphs_to_export:
            imported_graph._params_ref[:] = [
                replacements[(p.data_ptr(), p.numel())]
                for p in imported_graph._params_ref
            ]
        params = graph._params_ref
        plain_params = list(params)
        print(
            "[import_kimi_audio] Reused existing exported weights; no checkpoint loading or requantization"
        )

    panel = int(spec.get("weight_pack_panel", 0))
    if panel:
        if precision != "w8a16" or not kv_cache_enabled:
            raise ValueError("Shared packed weights require W8A16 with decode")
        packed_indices = pack_quantized_matmul_weights(graphs_to_export, panel)
        print(
            f"[import_kimi_audio] Packed {len(packed_indices[0])} shared INT8 matrices"
        )
    params = graph._params_ref
    dtypes = sorted({p.dtype for p in params}, key=str)
    prefill_param_map, prefill_totals = {}, {}
    for index, dtype in enumerate(dtypes):
        offset = 0
        for param in params:
            if param.dtype != dtype:
                continue
            prefill_param_map.setdefault(
                (param.data_ptr(), param.numel()), (index, offset)
            )
            offset += param.numel()
        expected = int(
            spec["params_i8_size"]
            if dtype == torch.int8
            else spec["params_size"]
        )
        if offset != expected:
            raise RuntimeError(
                f"arg{index} has {offset} elements, expected {expected}"
            )
        prefill_totals[index] = offset
        # Preserve the plain export as an import cache. Packing is performed by
        # the shared graph transform, and both graphs consume its one payload.
        if not args.reuse_existing_weights:
            path = Path(args.output_dir) / f"arg{index}.data"
            temporary = path.with_suffix(".data.tmp")
            with temporary.open("wb") as stream:
                for param in plain_params:
                    if param.dtype == dtype:
                        stream.write(
                            param.detach().contiguous().numpy().tobytes()
                        )
            temporary.replace(path)
        if panel and dtype == torch.int8:
            path = Path(args.output_dir) / "packed" / f"arg{index}.data"
            path.parent.mkdir(exist_ok=True)
            temporary = path.with_suffix(".data.tmp")
            with temporary.open("wb") as stream:
                for param in params:
                    if param.dtype == dtype:
                        stream.write(
                            param.detach().contiguous().numpy().tobytes()
                        )
            temporary.replace(path)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    graph.fuse_ops([simply_fuse])
    driver = GraphDriver(graph)
    driver.subgraphs[0].lower_to_top_level_ir()
    (Path(args.output_dir) / "subgraph0.mlir").write_text(
        str(driver.subgraphs[0]._imported_module)
    )
    (Path(args.output_dir) / "forward.mlir").write_text(
        str(driver.construct_main_graph(True))
    )
    if kv_cache_enabled:
        patterns = [simply_fuse]
        if spec.get("decode_gqa", False):
            patterns.append(gqa_attention_fusion)
        dec_graph.fuse_ops(patterns)
        if spec.get("decode_gqa", False):
            fused = sum(
                isinstance(node, GQAAttentionFusedOp) for node in dec_graph.body
            )
            if fused != num_kv_layers:
                raise RuntimeError(
                    f"Expected {num_kv_layers} fused decode attention layers, got {fused}"
                )
            print(f"[import_kimi_audio] Fused {fused} decode GQA regions")
        dec_driver = GraphDriver(dec_graph)
        dec_driver.subgraphs[0].lower_to_top_level_ir()
        dec_subgraph_ir = str(dec_driver.subgraphs[0]._imported_module).replace(
            "@subgraph0", "@subgraph_decode"
        )
        dec_forward_ir = remap_decode_forward(
            str(dec_driver.construct_main_graph(True)).replace(
                "@subgraph0", "@subgraph_decode"
            ),
            dec_graph._params_ref,
            dtypes,
            prefill_param_map,
            prefill_totals,
        )
        (Path(args.output_dir) / "decode_subgraph0.mlir").write_text(
            dec_subgraph_ir
        )
        (Path(args.output_dir) / "decode_forward.mlir").write_text(
            dec_forward_ir
        )

    print("[import_kimi_audio] Import complete.")


if __name__ == "__main__":
    main()

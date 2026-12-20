#!/usr/bin/env python3
# ===- import_colbertv2.py - ColBERTv2 AOT importer -----------------------------===//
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

import argparse
import hashlib
import json
import math
import os
import string
import tempfile
import unicodedata
from pathlib import Path

import buddy_mlir.ir as ir
import torch
import torch.nn.functional as F
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph import GraphDriver
from buddy.compiler.graph.transform import (
    pack_prefill_matmul_weights,
    simply_fuse,
)
from buddy.compiler.ops import tosa
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import nn
from torch._inductor.decomposition import decompositions
from transformers import BertConfig, BertModel


def export_tokenizer(source, dest):
    """Resolve BERT normalization at build time for the dependency-free runner."""
    tokenizer = Tokenizer.from_file(str(source))
    config = json.loads(tokenizer.to_str())
    model = config["model"]
    if (
        model["type"] != "WordPiece"
        or model["continuing_subword_prefix"] != "##"
        or config["normalizer"]["type"] != "BertNormalizer"
        or config["pre_tokenizer"]["type"] != "BertPreTokenizer"
    ):
        raise ValueError("Expected a BERT WordPiece tokenizer")
    normalize = tokenizer.normalizer.normalize_str
    # BertNormalizer handles accents, case, controls and spacing around CJK.
    # Add the BertPreTokenizer's whitespace and punctuation boundaries.
    table = {}
    for i in range(0x110000):
        if 0xD800 <= i <= 0xDFFF:
            continue
        c = chr(i)
        out = ""
        for ch in normalize(c):
            if ch.isspace():
                out += " "
            elif ch in string.punctuation or unicodedata.category(
                ch
            ).startswith("P"):
                out += f" {ch} "
            else:
                out += ch
        if out != c:
            table[c] = out
    dest.write_text(
        json.dumps(
            {
                "vocab": model["vocab"],
                "normalization": table,
                "limit": model["max_input_chars_per_word"],
                "special": [
                    t["content"] for t in config["added_tokens"] if t["special"]
                ],
            },
            ensure_ascii=False,
        )
    )


def load_encoder(root, spec):
    config = BertConfig.from_pretrained(root)
    metadata = json.loads((root / "artifact.metadata").read_text())
    if (
        config.architectures != ["HF_ColBERT"]
        or config.hidden_size != spec["hidden_size"]
        or config.num_hidden_layers != spec["num_hidden_layers"]
        or config.num_attention_heads != spec["num_attention_heads"]
        or config.vocab_size != spec["vocab_size"]
        or metadata["dim"] != spec["dim"]
        or metadata["query_maxlen"] != spec["query_maxlen"]
        or metadata["doc_maxlen"] != spec["doc_maxlen"]
        or not metadata["mask_punctuation"]
        or metadata["attend_to_mask_tokens"]
        or metadata["similarity"] != "cosine"
    ):
        raise ValueError(
            "Incompatible ColBERTv2 checkpoint or retrieval settings"
        )
    bert = BertModel(config, add_pooling_layer=False)
    head = nn.Linear(config.hidden_size, spec["dim"], bias=False)
    state = load_file(root / "model.safetensors")
    head.load_state_dict({"weight": state.pop("linear.weight")})
    # BertModel creates position IDs itself. ColBERT never consumes the pooler.
    for key in (
        "bert.embeddings.position_ids",
        "bert.pooler.dense.weight",
        "bert.pooler.dense.bias",
    ):
        state.pop(key, None)
    bert.load_state_dict({k.removeprefix("bert."): v for k, v in state.items()})
    return (
        Encoder(bert, head)
        .eval()
        .to({"f32": torch.float32, "f16": torch.float16}[spec["variant"]])
    )


def write_weights(path, layout, params, packed, packed_uses):
    # Hash the ordered, typed parameter layout and the exact exported bytes.
    metadata = path.with_suffix(".layout.json")

    def digest(data):
        return hashlib.sha256(data).hexdigest()

    signature = {
        "layout": layout,
        "sha256": [digest(memoryview(p.detach().numpy())) for p in params],
    }
    if packed:
        signature["ime_n32k8"] = sorted(packed)
        signature["prepacked_gemm_count"] = packed_uses
    if (
        path.exists()
        and metadata.exists()
        and json.loads(metadata.read_text()) == signature
    ):
        with path.open("rb") as f:
            if all(
                digest(f.read(p.nbytes)) == sha
                for p, sha in zip(params, signature["sha256"])
            ) and not f.read(1):
                return
        raise ValueError(
            "Cached weights are corrupt. Remove arg0.data and rebuild."
        )
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / path.name
        with tmp.open("wb") as f:
            for p in params:
                p.detach().numpy().tofile(f)
        os.replace(tmp, path)
        metadata.write_text(json.dumps(signature))


class Projection(nn.Module):
    """Store each linear transform as a contiguous [K,N] matrix."""

    def __init__(self, layer):
        super().__init__()
        self.weight = nn.Parameter(
            layer.weight.detach().t().contiguous(), requires_grad=False
        )
        self.bias = layer.bias

    def forward(self, x):
        y = torch.matmul(x.reshape(-1, x.shape[-1]), self.weight)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*x.shape[:-1], self.weight.shape[1])


class Encoder(nn.Module):
    def __init__(self, bert, projection):
        super().__init__()
        self.row_alignment = 1
        self.embeddings = bert.embeddings
        self.layers = bert.encoder.layer
        self.heads = bert.config.num_attention_heads
        self.width = bert.config.hidden_size // self.heads
        self.project = projection
        for module in list(self.modules()):
            for name, child in list(module.named_children()):
                if isinstance(child, nn.Linear):
                    setattr(module, name, Projection(child))

    @staticmethod
    def norm(x, layer):
        return F.layer_norm(
            x.float(),
            layer.normalized_shape,
            layer.weight.float(),
            layer.bias.float(),
            layer.eps,
        ).to(x.dtype)

    def forward(self, ids, bias, valid):
        # IME consumes full eight-row tiles. Mask internal rows as keys
        # in every layer and discard them before token normalization.
        length = ids.shape[1]
        if self.row_alignment > 1 and length % self.row_alignment:
            extra = -length % self.row_alignment
            ids = torch.cat((ids, ids[:, :extra]), dim=1)
            bias = torch.cat((bias, bias[:, :, :, :extra] - 10000.0), dim=3)
        e = self.embeddings
        x = e.word_embeddings(ids)
        x = x + e.token_type_embeddings.weight[:1]
        x = self.norm(
            x + e.position_embeddings.weight[: ids.shape[1]], e.LayerNorm
        )

        def split(t):
            return t.reshape(1, ids.shape[1], self.heads, self.width).transpose(
                1, 2
            )

        for layer in self.layers:
            attn = layer.attention
            q = split(attn.self.query(x))
            k = split(attn.self.key(x))
            v = split(attn.self.value(x))
            logits = (q * (1 / math.sqrt(self.width))) @ k.transpose(-2, -1)
            probs = torch.softmax(logits.float() + bias, dim=-1).to(v.dtype)
            context = (probs @ v).transpose(1, 2).reshape(1, ids.shape[1], -1)
            x = self.norm(attn.output.dense(context) + x, attn.output.LayerNorm)
            h = F.gelu(layer.intermediate.dense(x))
            x = self.norm(layer.output.dense(h) + x, layer.output.LayerNorm)
        z = self.project(x)[:, :length, :].float()
        return (
            z * torch.rsqrt((z * z).sum(dim=-1, keepdim=True) + 1e-24) * valid
        )


class MaxSim(nn.Module):
    def forward(self, q, d, penalty):
        similarity = q @ d.transpose(-2, -1)
        return (similarity + penalty).amax(dim=2).sum(dim=1)


def mark_packed_arguments(subgraph, names):
    """Bind packed panels by input name, independent of blob order."""
    module = subgraph._imported_module
    with module.context:
        (func,) = module.body.operations
        try:
            existing = func.attributes["arg_attrs"]
        except KeyError:
            existing = None
        attrs = []
        for index, node in enumerate(subgraph.inputs):
            arg = (
                {item.name: item.attr for item in existing[index]}
                if existing is not None
                else {}
            )
            if node.name in names:
                arg["buddy.ime_n32k8"] = ir.UnitAttr.get()
            attrs.append(ir.DictAttr.get(arg))
        func.attributes["arg_attrs"] = ir.ArrayAttr.get(attrs)
        module.operation.verify()


@torch.no_grad()
def export(spec, root, dest):
    dest.mkdir(parents=True, exist_ok=True)
    model = load_encoder(root, spec)
    if spec.get("ime"):
        model.row_alignment = 8
    names = {p.data_ptr(): name for name, p in model.named_parameters()}
    prepack = spec.get("prepack_ime_weights", False)
    if type(prepack) is not bool or (
        prepack and (not spec["ime"] or spec["variant"] != "f16")
    ):
        raise ValueError("Offline packing requires FP16 IME")
    projections = {
        name + ".weight"
        for name, layer in model.named_modules()
        if isinstance(layer, Projection)
    }
    q, d, dim = spec["query_maxlen"], spec["doc_maxlen"], spec["dim"]

    def examples(n):
        return (
            torch.zeros(1, n, dtype=torch.long),
            torch.zeros(1, 1, 1, n),
            torch.ones(1, n, 1),
        )

    graphs = [
        ("query", model, examples(q)),
        ("document", model, examples(d)),
        (
            "maxsim",
            MaxSim(),
            (
                torch.zeros(1, q, dim),
                torch.zeros(1, d, dim),
                torch.zeros(1, 1, d),
            ),
        ),
    ]
    modules = [[], []]
    layout = None
    packed_uses = 0
    for name, wrapper, args in graphs:
        torch._dynamo.reset()
        compiler = DynamoCompiler(
            func_name=name,
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        (graph,) = compiler.importer(wrapper, *args)
        params = compiler.imported_params[graph]
        packed_names = set()
        if wrapper is model:
            if sum(p.numel() for p in params) != spec["params_size"] or not all(
                p.is_contiguous() and p.dtype == next(model.parameters()).dtype
                for p in params
            ):
                raise ValueError("Unexpected parameter count, layout or type")
            signature = [
                [names[p.data_ptr()], list(p.shape), str(p.dtype)]
                for p in params
            ]
            indices = set()
            if prepack:
                widths = dict.fromkeys(spec["ime_prefill_shapes"], 32)
                indices = set(pack_prefill_matmul_weights(graph, widths))
                if {signature[i][0] for i in indices} != projections:
                    raise ValueError("Every projection must use an IME panel")
                packed_names = {graph.params[i].name for i in indices}
                params = graph._params_ref
            packed_uses += len(indices)
            if layout is None:
                layout = signature
                weights = params
                packed = indices
            elif layout != signature or indices != packed:
                raise ValueError("Query and document weight order differs")
        elif params:
            raise ValueError("MaxSim must not require weights")
        graph.fuse_ops([simply_fuse])
        kernel = name + "_kernel"
        graph.op_groups[kernel] = graph.op_groups.pop("subgraph0")
        graph.group_map_device[kernel] = graph.group_map_device.pop("subgraph0")
        driver = GraphDriver(graph)
        (subgraph,) = driver.subgraphs
        subgraph.lower_to_top_level_ir()
        if packed_names:
            mark_packed_arguments(subgraph, packed_names)
        modules[0].append(driver.construct_main_graph(True))
        modules[1].append(subgraph._imported_module)
        print(f"Imported {name}", flush=True)
    # Combine complete generated functions in the standard single_forward
    # modules. All three entry points use the shared compilation pipeline.
    for filename, parts in zip(("forward.mlir", "subgraph0.mlir"), modules):
        with ir.Context() as ctx:
            combined = ir.Module.parse(str(parts[0]), context=ctx)
            for part in parts[1:]:
                source = ir.Module.parse(str(part), context=ctx)
                for op in list(source.body.operations):
                    combined.body.append(op.operation.detach_from_parent())
            combined.operation.verify()
            (dest / filename).write_text(str(combined))
    write_weights(dest / "arg0.data", layout, weights, packed, packed_uses)
    export_tokenizer(root / "tokenizer.json", dest / "colbert_tokenizer.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    export(
        json.loads(args.spec.read_text()),
        Path(os.environ["BUDDY_LOCAL_MODEL_PATH"]),
        args.output_dir,
    )

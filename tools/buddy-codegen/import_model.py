#!/usr/bin/env python3
# ruff: noqa: E402, F403, E501
# ===- import_model.py - Unified model import (PyTorch → MLIR + weights) --===//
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
# Unified replacement for former per-variant scripts, e.g.:
#   - examples/BuddyDeepSeekR1/import_deepseek_r1_w8a16.py
#   - examples/BuddyDeepSeekR1/import_deepseek_r1_w8a32.py
#   - etc.
#
# All variant-specific behaviour is driven by the full config JSON.
#
# Usage:
#   python import_model.py --config deepseek_r1_f32.json --output-dir ./build
#   python import_model.py --config deepseek_r1_w8a16.json --output-dir ./build
#
# ===----------------------------------------------------------------------===//

import argparse
import contextlib
import importlib
import importlib.util
import json
import os
import re
import sys
import time
import types
from contextlib import contextmanager

# Resolve the sibling by filename: this module is also loaded through importlib
# without buddy-codegen on sys.path. Avoid unrelated global gen_config modules.
_gen_config_spec = importlib.util.spec_from_file_location(
    "_buddy_codegen_gen_config",
    os.path.join(os.path.dirname(__file__), "gen_config.py"),
)
assert _gen_config_spec is not None and _gen_config_spec.loader is not None
_gen_config = importlib.util.module_from_spec(_gen_config_spec)
_gen_config_spec.loader.exec_module(_gen_config)
resolve_model_path = _gen_config.resolve_model_path

# buddy.compiler.* is synced to build/python_packages by target python-package-buddy
# (needs -DBUDDY_MLIR_ENABLE_PYTHON_PACKAGES=ON). CMake also sets PYTHONPATH; this
# helps when running import_model.py manually.
_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
_BUDDY_PY_PKG = os.path.join(_REPO_ROOT, "build", "python_packages")
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if _BUDDY_PY_PKG not in sys.path:
    sys.path.insert(0, _BUDDY_PY_PKG)

if "tomli" not in sys.modules:
    tomli_stub = types.ModuleType("tomli")

    def _tomli_unavailable(*_args, **_kwargs):
        raise RuntimeError("tomli is required only when loading trace configs")

    tomli_stub.load = _tomli_unavailable
    tomli_stub.loads = _tomli_unavailable
    sys.modules["tomli"] = tomli_stub

import numpy
import torch
from torch._inductor.decomposition import decompositions as inductor_decomp
from transformers import AutoModelForCausalLM, StaticCache

try:
    from buddy.compiler.frontend import DynamoCompiler
    from buddy.compiler.graph import (
        GraphDriver,
        PartitionedGraphDriver,
        TemplatePartitionedGraphDriver,
        build_transformer_partition_plan,
    )
    from buddy.compiler.graph.operation import *
    from buddy.compiler.graph.transform import (
        apply_classic_fusion,
        eliminate_matmul_transpose_reshape,
        eliminate_transpose,
        flash_attention_prefill,
        gqa_attention_fusion,
        pack_decode_matmul_weights,
        simply_fuse,
    )
    from buddy.compiler.graph.type import DeviceType
    from buddy.compiler.hf_compat import cache_positions_as_1d
    from buddy.compiler.ops import tosa
except ImportError as err:
    print(
        "import_model: cannot import buddy.compiler (needed for DynamoCompiler).\n"
        "  Re-configure with: -DBUDDY_MLIR_ENABLE_PYTHON_PACKAGES=ON\n"
        "  Then build sync target: cmake --build <build> --target python-package-buddy\n"
        f"  Expected tree: {_BUDDY_PY_PKG}/buddy/compiler/\n",
        file=sys.stderr,
    )
    raise err


# ──────────────────────────────────────────────────────────────────────────────
# Timing
# ──────────────────────────────────────────────────────────────────────────────


@contextmanager
def timed_import_step(name: str):
    started = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - started
        print(f"[import][time] {name}: {elapsed:.2f}s", file=sys.stderr)


# ──────────────────────────────────────────────────────────────────────────────
# Model loading
# ──────────────────────────────────────────────────────────────────────────────


def load_model(config: dict):
    """Load model with appropriate precision."""
    model_path = resolve_model_path(config)
    activation = config["precision"]["activation_type"]

    if config.get("architecture") == "Qwen3MoeForCausalLM":
        model = load_qwen3_moe(model_path, activation)
    elif config.get("architecture") == "Qwen4MoeForCausalLM":
        model = load_qwen4_moe(model_path, activation)
    elif activation == "f16":
        model = AutoModelForCausalLM.from_pretrained(model_path).eval().half()
    elif activation == "bf16":
        model = (
            AutoModelForCausalLM.from_pretrained(model_path).eval().bfloat16()
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.float32
        ).eval()

    # Give the output projection its own layout without changing embedding
    # lookups when the checkpoint shares the two parameter objects.
    if config.get("separate_output_embedding", False):
        output = model.get_output_embeddings()
        embedding = model.get_input_embeddings()
        if output.weight is embedding.weight:
            output.weight = torch.nn.Parameter(
                output.weight.detach().clone(), requires_grad=False
            )
            model.config.tie_word_embeddings = False

    model.config.use_cache = False
    print(
        f"[import] Model loaded: {model_path} ({activation}, weights "
        f"{str(next(model.parameters()).dtype).replace('torch.', '')})",
        file=sys.stderr,
    )
    return model


def load_qwen3_moe(model_path: str, activation: str):
    """A Qwen3-MoE causal LM whose experts are traced as one node each
    (buddy.compiler.moe). From a Qwen3-VL-MoE checkpoint, its text decoder
    (gen_config.text_decoder_config): the checkpoint is loaded as the
    vision-language model, which converts its expert layout, and the text
    decoder's parameters are moved, not copied, into a Qwen3MoeForCausalLM
    (model.language_model.* -> model.*)."""
    from buddy.compiler.moe import use_buddy_moe_experts
    from gen_config import text_decoder_config
    from transformers import (
        AutoConfig,
        Qwen3MoeConfig,
        Qwen3MoeForCausalLM,
        Qwen3VLMoeForConditionalGeneration,
    )
    from transformers.models.qwen3_moe.modeling_qwen3_moe import (
        Qwen3MoeRotaryEmbedding,
    )

    dtype = {"f16": torch.float16, "bf16": torch.bfloat16}.get(
        activation, torch.float32
    )
    hf = AutoConfig.from_pretrained(model_path).to_dict()
    text = text_decoder_config(hf)
    if text is hf:
        model = Qwen3MoeForCausalLM.from_pretrained(model_path, dtype=dtype)
    else:
        vl = Qwen3VLMoeForConditionalGeneration.from_pretrained(
            model_path, dtype=dtype
        )
        config = Qwen3MoeConfig(**text)
        with torch.device("meta"):
            model = Qwen3MoeForCausalLM(config)
        state = {
            "model." + k: v
            for k, v in vl.model.language_model.state_dict().items()
        }
        state["lm_head.weight"] = vl.lm_head.weight
        model.load_state_dict(state, strict=True, assign=True)
        # the non-persistent RoPE buffers, still on the meta device
        model.model.rotary_emb = Qwen3MoeRotaryEmbedding(config=config)
        del vl
    model = model.to(dtype).eval()
    use_buddy_moe_experts(model)
    return model


def load_qwen4_moe(model_path: str, activation: str):
    """The text decoder of a Qwen4-MoE checkpoint (Qwen/Qwen4-35B-A3B) as a
    Qwen4MoeForCausalLM, without its vision encoder and MTP layer, whose
    experts are traced as one node each (buddy.compiler.moe). The decoder is
    traced through qwen4_moe.Qwen4Step (compile_qwen4_graphs).

    An f32 build of a bf16 checkpoint keeps the weights in bf16 (half the
    memory: 113 GB instead of 225 GB for Qwen4-35B-A3B): the graphs are
    traced as f32 (compile_qwen4_graphs) and every weight becomes f32 when
    it is quantized or exported, exactly."""
    from buddy.compiler.moe import use_buddy_moe_experts
    from transformers import Qwen4MoeForCausalLM

    dtype = {"f16": torch.float16, "bf16": torch.bfloat16}.get(
        activation, torch.float32
    )
    if dtype == torch.float32 and _checkpoint_dtype(model_path) == "bfloat16":
        dtype = torch.bfloat16
    model = Qwen4MoeForCausalLM.from_pretrained(model_path, dtype=dtype)
    model = model.eval()
    use_buddy_moe_experts(model)
    return model


def _checkpoint_dtype(model_path: str):
    """The dtype config.json gives the weights of a checkpoint (that of its
    text model, if any), or None."""
    path = os.path.join(model_path, "config.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        hf = json.load(f)
    text = hf.get("text_config", {})
    return text.get("dtype", hf.get("dtype", hf.get("torch_dtype")))


def release_qwen4_ngram(model):
    """Frees the n-gram table of the PLE layer once it is exported
    (export_qwen4_ngram): the graphs do not read it (the session looks its
    rows up), and qwen4_moe.ngram_tables only needs its shape."""
    layer = next(m for m in model.model.layers if m.ple is not None)
    emb = layer.ple.ple_embedding.ngram_embedding
    emb.weight = torch.nn.Parameter(
        torch.empty(emb.weight.shape, dtype=emb.weight.dtype, device="meta"),
        requires_grad=False,
    )


def compile_qwen4_graphs(model, config: dict):
    """forward_prefill (prefill_chunk tokens) and forward_decode (one token)
    of a Qwen4-MoE text decoder: qwen4_moe.Qwen4Step traced with the inputs
    (input_ids, cache_position, ngram, n_valid, *state); both return
    (logits, *state). Also return the verification graph when configured."""
    import qwen4_moe

    max_token_len = config["shape"]["max_token_len"]
    chunk = int(config["prefill_chunk"])
    if not 0 < chunk <= max_token_len:
        raise ValueError(
            f"prefill_chunk ({chunk}) must be in 1 .. max_token_len "
            f"({max_token_len})"
        )
    step = qwen4_moe.Qwen4Step(
        model, max_token_len, return_hidden=bool(config.get("mtp"))
    ).eval()
    shared_parameters = {}
    if step.return_hidden:
        shared_parameters = {
            model.model.embed_tokens.weight.data_ptr(): "embedding",
            model.lm_head.weight.data_ptr(): "lm_head",
        }
    ngram_dim = model.config.ple_embed_dim
    graphs, params = {}, None
    traces = [("forward_prefill", step, chunk), ("forward_decode", step, 1)]
    verify_rows = config.get("verify_rows")
    if verify_rows is not None:
        verifier = qwen4_moe.Qwen4Verify(step).eval()
        traces.append(("forward_verify", verifier, verify_rows))
    # Traced on uninitialized f32 tensors in place of the weights: the
    # graphs are those of an f32 model whatever the dtype of the weights
    # (bf16 as in the checkpoint: load_qwen4_moe), and the trace takes no
    # memory for them (it only reads them: pages never written are not
    # allocated). The graphs' parameters are then the real tensors again.
    with torch.no_grad(), _f32_placeholders(step) as real:
        reference_params = None
        for name, module, tokens in traces:
            compiler = DynamoCompiler(
                primary_registry=tosa.ops_registry,
                aot_autograd_decomposition=inductor_decomp,
                func_name=name,
            )
            inputs = (
                torch.zeros((1, tokens), dtype=torch.int64),
                torch.arange(tokens, dtype=torch.int64),
                torch.zeros((1, tokens, ngram_dim), dtype=torch.float32),
            )
            if name != "forward_verify":
                inputs += (torch.tensor([tokens], dtype=torch.int64),)
            graphs[name] = compiler.importer(
                module, *inputs, *step.initial_state()
            )
            assert len(graphs[name]) == 1
            graph = graphs[name][0]
            if verify_rows is not None and params is not None:
                # Compare the traced objects before detach(), which returns
                # a new tensor object even when it shares the same storage.
                if len(reference_params) != len(graph._params_ref):
                    raise RuntimeError(f"qwen4: {name} parameter count differs")
                aligned = zip(reference_params, graph._params_ref)
                for i, (reference, actual) in enumerate(aligned):
                    if reference is not actual:
                        raise RuntimeError(
                            f"qwen4: {name} parameter {i} differs from prefill"
                        )
                graph._params_ref = list(params)
            else:
                if verify_rows is not None:
                    reference_params = tuple(graph._params_ref)
                graph._params_ref = [
                    _real_tensor(real, t) for t in graph._params_ref
                ]
            compiler.imported_params[graph] = graph._params_ref
            graph._qwen4_input_roles = [
                _qwen4_input_role(src)
                for src in compiler.imported_input_sources[graph]
            ]
            if params is None:
                params = compiler.imported_params[graph]
                if shared_parameters:
                    graph._qwen4_shared_parameters = {
                        shared_parameters[t.data_ptr()]: p.name
                        for p, t in zip(graph.params, params, strict=True)
                        if t.data_ptr() in shared_parameters
                    }
            if name == "forward_verify":
                graph._qwen4_output_roles = qwen4_moe.verify_result_roles(
                    step.specs
                )
            elif step.return_hidden:
                graph._qwen4_output_roles = [
                    -1,
                    *range(len(step.specs)),
                    "hidden",
                ]
    print(
        f"[import] Qwen4 graphs imported (prefill chunk {chunk}): "
        f"{len(params)} parameters",
        file=sys.stderr,
    )
    graph_verify = (
        graphs["forward_verify"][0] if verify_rows is not None else None
    )
    return (
        graphs["forward_prefill"],
        graphs["forward_decode"],
        params,
        graph_verify,
    )


@contextlib.contextmanager
def _f32_placeholders(module):
    """The floating parameters and buffers of `module` as uninitialized f32
    tensors inside the block; yields {id(placeholder): real tensor}. The
    real tensors are back afterwards."""
    real, memo, swapped = {}, {}, []
    for mod in module.modules():
        for kind in ("_parameters", "_buffers"):
            table = getattr(mod, kind)
            for key, t in table.items():
                if t is None:
                    continue
                if not t.is_floating_point() or t.device.type == "meta":
                    continue  # (meta: released, release_qwen4_ngram)
                if id(t) not in memo:
                    m = torch.empty(t.shape, dtype=torch.float32)
                    if kind == "_parameters":
                        m = torch.nn.Parameter(m, requires_grad=False)
                    memo[id(t)] = m
                    real[id(m)] = t
                swapped.append((table, key, t))
                table[key] = memo[id(t)]
    try:
        yield real
    finally:
        for table, key, t in swapped:
            table[key] = t


def _real_tensor(real: dict, t):
    """The real tensor of a graph parameter traced on a placeholder."""
    if t.is_floating_point() and id(t) not in real:
        raise RuntimeError(
            f"qwen4: a graph parameter {tuple(t.shape)} is not a parameter "
            f"or buffer of the model"
        )
    return real[id(t)].detach() if id(t) in real else t


def compile_qwen4_mtp(config, text_config, weights):
    """Trace the draft and two KV-only graphs with stable parameter names."""
    from qwen4_moe import Qwen4MtpKv, Qwen4MtpStep

    max_len = config["shape"]["max_token_len"]
    step = Qwen4MtpStep(weights, text_config, max_len).eval()
    kv = Qwen4MtpKv(step).eval()
    width = text_config.hidden_size
    names = {
        id(tensor): f"mtp_param_{i}"
        for i, tensor in enumerate([*step.parameters(), *step.buffers()])
    }
    role_pattern = re.compile(
        r"l_(embeds|streams|cache_position|k_cache|v_cache)_"
    )
    traces = (
        ("mtp_prefill", kv, config["prefill_chunk"]),
        ("mtp_kv", kv, config["verify_rows"] - 1),
        ("mtp_draft", step, 1),
    )
    graphs = {}
    with torch.no_grad(), _f32_placeholders(step) as real:
        for name, module, rows in traces:
            compiler = DynamoCompiler(
                primary_registry=tosa.ops_registry,
                aot_autograd_decomposition=inductor_decomp,
                func_name=f"forward_{name}",
            )
            (graph,) = compiler.importer(
                module,
                torch.zeros(rows, width),
                torch.zeros(rows, text_config.hc_count * width),
                torch.arange(rows),
                *step.initial_state(),
            )
            for node, placeholder in zip(
                graph.params, graph._params_ref, strict=True
            ):
                new_name = names[id(real[id(placeholder)])]
                old_name = node.name
                for child in set(node._children):
                    graph.node_table[child].replace_input(old_name, new_name)
                graph.node_table.pop(old_name)
                node.name = new_name
                graph.node_table[new_name] = node
            graph._params_ref = [
                _real_tensor(real, t) for t in graph._params_ref
            ]
            graph._qwen4_input_roles = [
                role_pattern.fullmatch(source)[1]
                for source in compiler.imported_input_sources[graph]
            ]
            graph._qwen4_output_roles = (
                ["streams", "mixed", "k_cache", "v_cache"]
                if module is step
                else ["k_cache", "v_cache"]
            )
            graphs[name] = graph
    return graphs


def _qwen4_input_role(source: str):
    """The argument of Qwen4Step a graph input is, from the name of its
    Dynamo placeholder: l_input_ids_ -> "input_ids", l_state_7_ -> 7 (the
    state's index)."""
    m = re.fullmatch(r"l_state_(\d+)_", source)
    if m:
        return int(m.group(1))
    m = re.fullmatch(r"l_(input_ids|cache_position|ngram|n_valid)_", source)
    if m:
        return m.group(1)
    raise RuntimeError(f"qwen4: unexpected graph input {source}")


def qwen4_abi(graph) -> dict:
    """The arguments and results of a Qwen4 forward function as the
    exported MLIR has them (after the parameters): "inputs" the roles of
    the graph inputs (compile_qwen4_graphs), "results" the step's results
    in the order of the function's results: -1 the logits, k >= 0 state k.
    A function of one subgraph returns the graph's outputs in the order of
    the operations that compute them, not in the step's order. Call after
    apply_fusion."""
    output = next(n for n in graph.body if isinstance(n, OutputOp))
    outs = [str(a) for a in output.args]
    if len(graph.op_groups) != 1:
        raise RuntimeError("qwen4: expected one subgraph")
    (ops,) = graph.op_groups.values()
    order = []
    for op in ops:
        if op.name in outs and op.name not in order:
            order.append(op.name)
    if sorted(order) != sorted(outs):
        raise RuntimeError("qwen4: graph outputs not computed in the graph")
    roles = getattr(graph, "_qwen4_output_roles", range(-1, len(outs) - 1))
    result_roles = dict(zip(outs, roles, strict=True))
    return {
        "inputs": graph._qwen4_input_roles,
        "results": [result_roles[n] for n in order],
    }


def check_qwen4_abi(path: str, func_name: str, abi: dict, shapes: dict):
    """Check the exported function's signature against `abi`: its
    arguments after the two parameter buffers and its results have the
    shapes of their roles (`shapes`: role -> shape)."""
    with open(path) as f:
        text = f.read()
    m = re.search(rf"func\.func @{func_name}\((.*?)\) -> \((.*?)\)", text)
    if not m:
        raise RuntimeError(f"qwen4: no signature of {func_name} in {path}")

    def dims(types):
        return [
            [int(d) for d in t.split("x")[:-1]]
            for t in re.findall(r"memref<([0-9x]+[a-z0-9]+)>", types)
        ]

    args, results = dims(m.group(1))[2:], dims(m.group(2))
    want_args = [list(shapes[r]) for r in abi["inputs"]]
    want_results = [list(shapes[r]) for r in abi["results"]]
    if args != want_args or results != want_results:
        raise RuntimeError(
            f"qwen4: {func_name} signature does not match its ABI:\n"
            f"  args {args}\n  want {want_args}\n"
            f"  results {results}\n  want {want_results}"
        )


def write_qwen4_abi(
    graph_prefill,
    graph_decode,
    model,
    config,
    output_dir,
    *,
    graph_verify=None,
    mtp_abi=None,
):
    """qwen4_abi.json: the arguments and results of forward_prefill and
    forward_decode (qwen4_abi), checked against the exported MLIR, the
    states and the n-gram hash, for the session (models/qwen4_moe)."""
    import qwen4_moe

    tc = model.config
    max_token_len = config["shape"]["max_token_len"]
    specs = qwen4_moe.state_specs(tc, max_token_len)
    suffix = f"-{config['variant']}"
    abi = {"states": [{"name": n, "shape": list(s)} for n, s in specs]}
    graphs = [
        ("forward_prefill", graph_prefill, config["prefill_chunk"]),
        ("forward_decode", graph_decode, 1),
    ]
    if graph_verify is not None:
        graphs.append(("forward_verify", graph_verify, config["verify_rows"]))
    for func_name, graph, tokens in graphs:
        fabi = qwen4_abi(graph)
        shapes = {
            "input_ids": [1, tokens],
            "cache_position": [tokens],
            "ngram": [1, tokens, tc.ple_embed_dim],
            "n_valid": [1],
            -1: [1, 1, tc.vocab_size],
            **{k: s for k, (_, s) in enumerate(specs)},
        }
        if config.get("mtp"):
            shapes["hidden"] = [tokens, tc.hc_count * tc.hidden_size]
        if func_name == "forward_verify":
            commit = {"gdr": {}, "conv": {}}
            hidden = tc.hc_count * tc.hidden_size
            shapes[-1] = [1, tokens, tc.vocab_size]
            shapes["hidden"] = [tokens, hidden]
            hk, hv = tc.linear_num_key_heads, tc.linear_num_value_heads
            dk, dv = tc.linear_key_head_dim, tc.linear_value_head_dim
            from buddy.compiler.graph.transform.k3_w4 import gdr_commit_spec

            kernel = gdr_commit_spec(
                tokens, hk, hv, dk, dv, config["compilation"]["num_threads"]
            )["name"]
            for i, (name, state_shape) in enumerate(specs):
                if name.startswith(("conv", "ple")):
                    commit["conv"][i] = {"span": state_shape[2]}
                    shapes[f"conv_x:{i}"] = [tokens, state_shape[3]]
                elif name.startswith("rec"):
                    commit["gdr"][i] = {
                        "hk": hk,
                        "hv": hv,
                        "dk": dk,
                        "dv": dv,
                        "kernel": kernel,
                    }
                    shapes[f"conv_out:{i}"] = [tokens, 2 * hk * dk + hv * dv]
                    shapes[f"g:{i}"] = shapes[f"beta:{i}"] = [tokens, hv]
        check_qwen4_abi(
            os.path.join(output_dir, f"{func_name}{suffix}.mlir"),
            func_name,
            fabi,
            shapes,
        )
        abi[func_name] = fabi
        if func_name == "forward_verify":
            abi["commit"] = commit
    if mtp_abi is not None:
        abi["mtp"] = mtp_abi
    path = os.path.join(output_dir, "qwen4_abi.json")
    with open(path, "w") as f:
        json.dump(abi, f, indent=1)
    print("[import] Written: qwen4_abi.json", file=sys.stderr)


def export_qwen4_ngram(
    model, config: dict, output_dir: str, reuse: bool = False
):
    """The n-gram table file and its description (qwen4_ngram.json). With
    `reuse` (as the weights: --reuse-existing-weights), a table written
    from the same checkpoint files with the same description is kept."""
    import qwen4_moe

    file_name = config.get("qwen4", {}).get("ngram_file", "ngram-q8.data")
    desc_path = os.path.join(output_dir, "qwen4_ngram.json")
    data_path = os.path.join(output_dir, file_name)
    stamp_path = os.path.join(output_dir, ".qwen4_ngram_source.json")
    tables = qwen4_moe.ngram_tables(model)
    stamp = {
        "table": {**tables, "file": file_name},
        "source": _qwen4_ngram_source(config),
    }
    size = tables["rows"] * (tables["dim"] + 4)
    if reuse and _qwen4_ngram_reusable(stamp, stamp_path, desc_path, data_path):
        if os.path.getsize(data_path) == size:
            print("[import] Reusing the n-gram table.", file=sys.stderr)
            return
    # no stamp while the table is written: an interrupted import leaves
    # nothing to reuse
    if os.path.exists(stamp_path):
        os.remove(stamp_path)
    desc = export_qwen4_ngram_table(model, output_dir, file_name)
    with open(desc_path, "w") as f:
        json.dump(desc, f, indent=1)
    with open(stamp_path, "w") as f:
        json.dump(stamp, f, indent=1)
    print("[import] Written: qwen4_ngram.json", file=sys.stderr)


def _qwen4_ngram_source(config: dict) -> dict:
    """The checkpoint the n-gram table comes from: its path and its files
    with n-gram weights (checkpoint_files)."""
    model_path = resolve_model_path(config)
    return {
        "model_path": model_path,
        "files": checkpoint_files(model_path, "ngram_embedding"),
    }


def _qwen4_ngram_reusable(stamp, stamp_path, desc_path, data_path) -> bool:
    if not all(map(os.path.exists, (stamp_path, desc_path, data_path))):
        return False
    try:
        with open(stamp_path) as f:
            old = json.load(f)
        with open(desc_path) as f:
            desc = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    return old == stamp and desc == stamp["table"]


def write_qwen4_vocab(config: dict, output_dir: str) -> None:
    """vocab.txt of the runtime tokenizer (Text::tokenizeQwen4) from the
    model's tokenizer.json (Qwen4 ships it in tokenizer-compat/)."""
    import qwen4_moe

    path = resolve_model_path(config)
    names = ("tokenizer-compat/tokenizer.json", "tokenizer.json")
    if not os.path.isdir(path):
        from huggingface_hub import snapshot_download

        path = snapshot_download(path, allow_patterns=list(names))
    found = [os.path.join(path, n) for n in names]
    found = [f for f in found if os.path.isfile(f)]
    if not found:
        raise RuntimeError(f"qwen4: no tokenizer.json in {path}")
    qwen4_moe.write_vocab(
        found[0],
        os.path.join(output_dir, "vocab.txt"),
        config["shape"]["vocab_size"],
    )
    print("[import] Written: vocab.txt", file=sys.stderr)


def export_qwen4_ngram_table(model, output_dir: str, file_name: str) -> dict:
    """The hashed n-gram embedding table of the PLE layer, which the runtime
    looks up (qwen4_moe.ngram_ids), as int8 rows with one f32 scale per row
    (absmax / 127): [rows, dim] int8, then [rows] f32. Written in slices;
    returns the table's description (qwen4_moe.ngram_tables)."""
    import qwen4_moe

    tables = qwen4_moe.ngram_tables(model)
    layer = next(m for m in model.model.layers if m.ple is not None)
    weight = layer.ple.ple_embedding.ngram_embedding.weight.detach()
    rows, dim = weight.shape
    path = os.path.join(output_dir, file_name)
    scales = numpy.empty(rows, dtype=numpy.float32)
    step = 1 << 20
    with open(path, "wb") as f:
        for lo in range(0, rows, step):
            block = weight[lo : lo + step].float()
            amax = block.abs().amax(dim=1).clamp_min(1e-30)
            scale = amax / 127.0
            qb = torch.round(block / scale[:, None]).clamp(-127, 127)
            f.write(qb.to(torch.int8).numpy().tobytes())
            scales[lo : lo + step] = scale.numpy()
        f.write(scales.tobytes())
    print(
        f"[import] Written: {file_name} ({rows} x {dim} int8 n-gram rows)",
        file=sys.stderr,
    )
    return {**tables, "file": file_name}


# ──────────────────────────────────────────────────────────────────────────────
# Graph import via DynamoCompiler
# ──────────────────────────────────────────────────────────────────────────────


def compile_graphs(model, config: dict):
    """Run DynamoCompiler to produce prefill and decode graphs."""
    max_token_len = config["shape"]["max_token_len"]

    prefill_compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=inductor_decomp,
        func_name="forward_prefill",
    )
    decode_compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=inductor_decomp,
        func_name="forward_decode",
    )

    with torch.no_grad():
        data_prefill = {
            "input_ids": torch.zeros((1, max_token_len), dtype=torch.int64)
        }
        data_decode = {"input_ids": torch.zeros((1, 1), dtype=torch.int64)}
        cache_position = decode_trace_position(max_token_len)

        graphs_prefill = prefill_compiler.importer(
            model,
            input_ids=data_prefill["input_ids"],
            use_cache=True,
            cache_implementation="static",
        )

        past_kv_decode = _warmed_static_cache(model, max_token_len)

        graphs_decode = decode_compiler.importer(
            model,
            input_ids=data_decode["input_ids"],
            use_cache=True,
            cache_position=cache_position,
            past_key_values=past_kv_decode,
            cache_implementation="static",
        )

    assert len(graphs_prefill) == 1
    assert len(graphs_decode) == 1

    params = prefill_compiler.imported_params[graphs_prefill[0]]
    print(
        f"[import] Graphs imported: {len(params)} parameters", file=sys.stderr
    )
    return graphs_prefill, graphs_decode, params


def decode_trace_position(max_token_len: int) -> torch.Tensor:
    """The cache position forward_decode is traced at: 1, right after the
    one-token call that allocates the StaticCache before the trace, so that
    it is in range for any cache of 2 positions or more (0 for a cache of
    one). The position is an input of the traced graph, which does not
    depend on its value; tracing at a position past the cache did not
    always fail, but ran the model on indices out of range."""
    return torch.tensor([min(1, max_token_len - 1)], dtype=torch.int64)


def _warmed_static_cache(model, max_token_len: int):
    """A StaticCache whose layers are allocated: StaticCache allocates them on
    the first update, and a cache passed to a trace must already hold its
    tensors so that they become graph inputs. Allocated by a one-token call
    at position 0, which also advances the cache by one token."""
    cache = StaticCache(config=model.config, max_cache_len=max_token_len)
    model(
        input_ids=torch.zeros((1, 1), dtype=torch.int64),
        past_key_values=cache,
        use_cache=True,
        cache_implementation="static",
    )
    return cache_positions_as_1d(cache)


def compile_chunk_graphs(model, config: dict):
    """Like compile_graphs, for chunked prefill (config["prefill_chunk"]):
    forward_prefill is traced like forward_decode, with prefill_chunk tokens
    and their start position in and the KV cache in and out, so that the
    session prefills a prompt chunk by chunk (docs/ChunkedPrefill.md). Both
    graphs have the decode ABI and differ in the number of tokens only;
    forward_prefill returns the logits of the chunk's last row only
    (logits_to_keep=1), the only row the session uses.

    Each trace gets its own cache: tracing runs the model and advances the
    cache it is given. forward_prefill is traced on an empty cache (allocated,
    then reset) at positions 0 .. prefill_chunk - 1, which are in range for
    any prefill_chunk <= max_token_len. forward_decode is traced as in
    compile_graphs, at decode_trace_position()."""
    max_token_len = config["shape"]["max_token_len"]
    chunk = int(config["prefill_chunk"])
    if not 0 < chunk <= max_token_len:
        raise ValueError(
            f"prefill_chunk ({chunk}) must be in 1 .. max_token_len "
            f"({max_token_len})"
        )

    prefill_compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=inductor_decomp,
        func_name="forward_prefill",
    )
    decode_compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=inductor_decomp,
        func_name="forward_decode",
    )

    with torch.no_grad():
        past_kv_prefill = _warmed_static_cache(model, max_token_len)
        past_kv_prefill.reset()  # logically empty: no tokens, zero K/V
        graphs_prefill = prefill_compiler.importer(
            model,
            input_ids=torch.zeros((1, chunk), dtype=torch.int64),
            use_cache=True,
            cache_position=torch.arange(chunk, dtype=torch.int64),
            past_key_values=past_kv_prefill,
            cache_implementation="static",
            # the session uses the logits of the chunk's last row only
            logits_to_keep=1,
        )

        past_kv_decode = _warmed_static_cache(model, max_token_len)
        graphs_decode = decode_compiler.importer(
            model,
            input_ids=torch.zeros((1, 1), dtype=torch.int64),
            use_cache=True,
            cache_position=decode_trace_position(max_token_len),
            past_key_values=past_kv_decode,
            cache_implementation="static",
        )

    assert len(graphs_prefill) == 1
    assert len(graphs_decode) == 1

    params = prefill_compiler.imported_params[graphs_prefill[0]]
    print(
        f"[import] Graphs imported (prefill chunk {chunk}): "
        f"{len(params)} parameters",
        file=sys.stderr,
    )
    return graphs_prefill, graphs_decode, params


def is_tiered_kv_cache(config: dict) -> bool:
    return bool(config.get("tiered_kv_cache", {}).get("enabled", False))


def tiered_cache_sizes(config: dict) -> list[int]:
    sizes = config.get("tiered_kv_cache", {}).get("cache_sizes", [])
    return [int(x) for x in sizes]


def apply_attention_options(
    graph, config: dict, phase: str, cache_size: int | None = None
):
    """Apply tuning after fusion on every ordinary or tiered graph."""
    if phase == "prefill":
        attention_width = (
            config.get("compilation", {})
            .get("prefill", {})
            .get("attention_vector_size", 0)
        )
        if attention_width:
            for node in graph.body:
                if isinstance(node, FlashAttentionForCpuPrefillOp):
                    node.kwargs["vector_width"] = attention_width
        return
    decode_options = config.get("compilation", {}).get("decode", {})
    splits = decode_options.get("kv_splits", 0)
    if splits and cache_size is not None and cache_size % (splits * 16):
        raise ValueError(
            f"Decode cache length {cache_size} is incompatible with {splits} KV splits"
        )
    for node in graph.body:
        if isinstance(node, GQAAttentionFusedOp):
            if decode_options.get("attention_vector_size"):
                node.kwargs["vector_width"] = decode_options[
                    "attention_vector_size"
                ]
            if decode_options.get("kv_splits"):
                node.kwargs["kv_splits"] = decode_options["kv_splits"]


def compile_and_export_tiered_graphs(
    model,
    config: dict,
    output_dir: str,
    export_layer_partitioned: bool = False,
    export_template_partitioned: bool = False,
):
    """Generate one prefill/decode pair for every configured KV cache size."""
    export_partitioned = export_layer_partitioned or export_template_partitioned
    cache_sizes = tiered_cache_sizes(config)
    if not cache_sizes:
        raise ValueError("tiered_kv_cache.enabled requires cache_sizes")

    if config["variant"] != "f32":
        raise ValueError("tiered KV cache import currently supports f32 only")

    pattern_prefill_with_flash = [
        simply_fuse,
        apply_classic_fusion,
        flash_attention_prefill,
    ]
    pattern_prefill_no_flash = [
        simply_fuse,
        apply_classic_fusion,
    ]
    pattern_decode = [simply_fuse, apply_classic_fusion, gqa_attention_fusion]

    params = None
    mlir_output_dir = output_dir
    partition_manifest = {
        "tiered": True,
        "prefill": {},
        "decode": {},
        "decode_partitioned": export_partitioned,
    }
    if export_template_partitioned:
        partition_manifest["template_materialization"] = True
    if export_partitioned:
        mlir_output_dir = os.path.join(output_dir, "layer_partitioned")
        os.makedirs(mlir_output_dir, exist_ok=True)
        for filename in os.listdir(mlir_output_dir):
            if (
                filename.endswith(".mlir")
                or filename == "partition_manifest.json"
            ):
                os.remove(os.path.join(mlir_output_dir, filename))

    for prefill_size in cache_sizes:
        print(
            f"[import] Tiered prefill graph: seq_len={prefill_size}",
            file=sys.stderr,
        )
        torch._dynamo.reset()

        compiler = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=inductor_decomp,
            func_name=f"forward_prefill_{prefill_size}",
        )

        with torch.no_grad():
            input_ids = torch.zeros((1, prefill_size), dtype=torch.int64)
            graphs = compiler.importer(
                model,
                input_ids=input_ids,
                use_cache=True,
                cache_implementation="static",
            )
            if params is None:
                params = compiler.imported_params[graphs[0]]

        assert len(graphs) == 1
        graph = graphs[0]
        graph.perform([eliminate_transpose, eliminate_matmul_transpose_reshape])
        if prefill_size >= 64:
            graph.fuse_ops(pattern_prefill_with_flash)
        else:
            graph.fuse_ops(pattern_prefill_no_flash)
        apply_attention_options(graph, config, "prefill")

        name = (
            f"subgraph0_prefill_{prefill_size}_"
            if export_partitioned
            else f"subgraph0_prefill_{prefill_size}"
        )
        graph.op_groups[name] = graph.op_groups.pop("subgraph0")
        graph.group_map_device[name] = DeviceType.CPU

        files = {}
        if export_template_partitioned:
            plan = build_transformer_partition_plan(graph)
            driver = TemplatePartitionedGraphDriver(graph, plan)
            subgraphs = driver.build_template_subgraphs()
            for subgraph in subgraphs:
                subgraph.lower_to_top_level_ir()
            for unit, subgraph in zip(plan.templates, subgraphs, strict=True):
                files[f"{driver.template_symbol(unit.template_id)}.mlir"] = (
                    subgraph._imported_module
                )
            files[f"forward_prefill_{prefill_size}.mlir"] = (
                driver.construct_template_combined_main_graph(
                    True,
                    output_remap=_prefill_output_remap(graph),
                )
            )
            partition_manifest["prefill"][str(prefill_size)] = {
                "subgraphs": len(subgraphs),
                "regions": len(plan.partition_sequence),
                "templates": len(plan.templates),
                "forward": f"forward_prefill_{prefill_size}.mlir",
            }
        elif export_layer_partitioned:
            driver = PartitionedGraphDriver(
                graph, layer_split_strategy(config, "prefill")
            )
            for subgraph in driver.subgraphs:
                subgraph.lower_to_top_level_ir()
            for i, subgraph in enumerate(driver.subgraphs):
                files[f"subgraph0_prefill_{prefill_size}_{i}.mlir"] = (
                    subgraph._imported_module
                )
            files[f"forward_prefill_{prefill_size}.mlir"] = (
                driver.construct_combined_main_graph(
                    True, _prefill_output_remap(graph)
                )
            )
            partition_manifest["prefill"][str(prefill_size)] = {
                "subgraphs": len(driver.subgraphs),
                "forward": f"forward_prefill_{prefill_size}.mlir",
            }
        else:
            driver = GraphDriver(graph)
            driver.subgraphs[0].lower_to_top_level_ir()
            files = {
                f"subgraph0_prefill_{prefill_size}.mlir": driver.subgraphs[
                    0
                ]._imported_module,
                f"forward_prefill_{prefill_size}.mlir": driver.construct_main_graph(
                    True
                ),
            }
        for filename, content in files.items():
            with open(os.path.join(mlir_output_dir, filename), "w") as f:
                print(content, file=f)
            prefix = "layer_partitioned/" if export_partitioned else ""
            print(f"[import] Written: {prefix}{filename}", file=sys.stderr)

    if params is None:
        raise RuntimeError("tiered prefill import produced no parameters")

    data_decode = {"input_ids": torch.zeros((1, 1), dtype=torch.int64)}
    for cache_size in cache_sizes:
        print(
            f"[import] Tiered decode graph: cache_len={cache_size}",
            file=sys.stderr,
        )
        torch._dynamo.reset()

        compiler = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=inductor_decomp,
            func_name=f"forward_decode_{cache_size}",
        )

        with torch.no_grad():
            past_kv = _warmed_static_cache(model, cache_size)
            cache_position = decode_trace_position(cache_size)

            graphs = compiler.importer(
                model,
                input_ids=data_decode["input_ids"],
                use_cache=True,
                cache_position=cache_position,
                past_key_values=past_kv,
                cache_implementation="static",
            )

        assert len(graphs) == 1
        graph = graphs[0]
        graph.perform([eliminate_transpose, eliminate_matmul_transpose_reshape])
        graph.fuse_ops(pattern_decode)
        apply_attention_options(graph, config, "decode", cache_size)

        name = (
            f"subgraph0_decode_{cache_size}_"
            if export_partitioned
            else f"subgraph0_decode_{cache_size}"
        )
        graph.op_groups[name] = graph.op_groups.pop("subgraph0")
        graph.group_map_device[name] = DeviceType.CPU

        files = {}
        if export_template_partitioned:
            plan = build_transformer_partition_plan(graph)
            driver = TemplatePartitionedGraphDriver(graph, plan)
            subgraphs = driver.build_template_subgraphs()
            for subgraph in subgraphs:
                subgraph.lower_to_top_level_ir()
            for unit, subgraph in zip(plan.templates, subgraphs, strict=True):
                files[f"{driver.template_symbol(unit.template_id)}.mlir"] = (
                    subgraph._imported_module
                )
            files[f"forward_decode_{cache_size}.mlir"] = (
                driver.construct_template_combined_main_graph(True)
            )
            partition_manifest["decode"][str(cache_size)] = {
                "subgraphs": len(subgraphs),
                "regions": len(plan.partition_sequence),
                "templates": len(plan.templates),
                "forward": f"forward_decode_{cache_size}.mlir",
            }
        elif export_layer_partitioned:
            driver = PartitionedGraphDriver(
                graph, layer_split_strategy(config, "decode")
            )
            for subgraph in driver.subgraphs:
                subgraph.lower_to_top_level_ir()
            for i, subgraph in enumerate(driver.subgraphs):
                files[f"subgraph0_decode_{cache_size}_{i}.mlir"] = (
                    subgraph._imported_module
                )
            files[f"forward_decode_{cache_size}.mlir"] = (
                driver.construct_combined_main_graph(True)
            )
            partition_manifest["decode"][str(cache_size)] = {
                "subgraphs": len(driver.subgraphs),
                "forward": f"forward_decode_{cache_size}.mlir",
            }
        else:
            driver = GraphDriver(graph)
            driver.subgraphs[0].lower_to_top_level_ir()
            files = {
                f"subgraph0_decode_{cache_size}.mlir": driver.subgraphs[
                    0
                ]._imported_module,
                f"forward_decode_{cache_size}.mlir": driver.construct_main_graph(
                    True
                ),
            }
            partition_manifest["decode"][str(cache_size)] = {
                "subgraphs": 1,
                "forward": f"forward_decode_{cache_size}.mlir",
            }
        for filename, content in files.items():
            with open(os.path.join(mlir_output_dir, filename), "w") as f:
                print(content, file=f)
            prefix = "layer_partitioned/" if export_partitioned else ""
            print(f"[import] Written: {prefix}{filename}", file=sys.stderr)

    if export_partitioned:
        with open(
            os.path.join(mlir_output_dir, "partition_manifest.json"), "w"
        ) as f:
            json.dump(partition_manifest, f, indent=2)
            f.write("\n")
        prefill_total = sum(
            item["subgraphs"] for item in partition_manifest["prefill"].values()
        )
        decode_total = sum(
            item["subgraphs"] for item in partition_manifest["decode"].values()
        )
        print(
            "[import] Tiered partitioned export complete: "
            f"{prefill_total} prefill + {decode_total} decode subgraphs",
            file=sys.stderr,
        )

    return params


# ──────────────────────────────────────────────────────────────────────────────
# Graph transforms (shared across all variants)
# ──────────────────────────────────────────────────────────────────────────────


def pack_decode_weights(graph_decode, decode_pack: dict) -> None:
    """Panel-pack every matmul weight in the decode graph (see the
    pack_decode_matmul_weights transform).

    Must run before write_weights(), which is what turns the (now packed)
    decode parameter list into arg0-decode.data. Prefill's parameters are
    untouched: the two graphs were traced separately and own separate parameter
    lists, and the transform rebinds entries in decode's rather than mutating
    the tensors -- which are still shared objects -- in place.
    """
    packed = pack_decode_matmul_weights(
        graph_decode,
        vecsize=decode_pack["vector_size"],
        ime_shapes=decode_pack.get("ime_shapes"),
        ime_widths=decode_pack.get("ime_widths"),
    )
    print(
        f"[import] packed {len(packed)} decode matmul weights into panel "
        f"layout (vector_size={decode_pack['vector_size']}); prefill's weights "
        "stay plain.",
        file=sys.stderr,
    )


def apply_pre_transforms(graph_prefill, graph_decode, graph_verify=None):
    """Eliminate transposes and fused matmul reshapes."""
    graph_prefill.perform(
        [eliminate_transpose, eliminate_matmul_transpose_reshape]
    )
    graph_decode.perform(
        [eliminate_transpose, eliminate_matmul_transpose_reshape]
    )
    if graph_verify is not None:
        graph_verify.perform(
            [eliminate_transpose, eliminate_matmul_transpose_reshape]
        )


def apply_fusion(
    graph_prefill, graph_decode, chunked_prefill=False, *, graph_verify=None
):
    """Apply fusion patterns and rename subgraphs."""
    pattern_prefill = [
        simply_fuse,
        apply_classic_fusion,
        flash_attention_prefill,
    ]
    if chunked_prefill:
        # The chunk attends to the KV cache, like decode; flash attention
        # covers the full-prompt prefill graph.
        pattern_prefill = [simply_fuse, apply_classic_fusion]
    pattern_decode = [simply_fuse, apply_classic_fusion, gqa_attention_fusion]

    graph_prefill.fuse_ops(pattern_prefill)
    graph_decode.fuse_ops(pattern_decode)

    graph_prefill.op_groups["subgraph0_prefill"] = graph_prefill.op_groups.pop(
        "subgraph0"
    )
    graph_prefill.group_map_device["subgraph0_prefill"] = DeviceType.CPU

    graph_decode.op_groups["subgraph0_decode"] = graph_decode.op_groups.pop(
        "subgraph0"
    )
    graph_decode.group_map_device["subgraph0_decode"] = DeviceType.CPU
    if graph_verify is not None:
        graph_verify.fuse_ops(pattern_decode)
        graph_verify.op_groups["subgraph0_verify"] = graph_verify.op_groups.pop(
            "subgraph0"
        )
        graph_verify.group_map_device["subgraph0_verify"] = DeviceType.CPU


def create_drivers(graph_prefill, graph_decode, graph_verify=None):
    """Create GraphDrivers and lower to top-level IR."""
    driver_prefill = GraphDriver(graph_prefill)
    driver_prefill.subgraphs[0].lower_to_top_level_ir()

    driver_decode = GraphDriver(graph_decode)
    driver_decode.subgraphs[0].lower_to_top_level_ir()

    driver_verify = None
    if graph_verify is not None:
        driver_verify = GraphDriver(graph_verify)
        driver_verify.subgraphs[0].lower_to_top_level_ir()
    return driver_prefill, driver_decode, driver_verify


def layer_split_strategy(config: dict, kind: str):
    """Load the model-specific layer split strategy."""
    model_family = config.get("model_family")
    if not model_family:
        raise ValueError("layer partitioning requires config.model_family")

    module_name = f"models.{model_family}.codegen.partition_strategy"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as err:
        if err.name and (
            err.name == module_name or module_name.startswith(err.name + ".")
        ):
            raise ValueError(
                f"layer partitioning is not supported for {model_family}: "
                f"missing {module_name}"
            ) from err
        raise

    try:
        strategy_factory = module.layer_split_strategy
    except AttributeError as err:
        raise ValueError(
            f"{module_name} must define layer_split_strategy(kind)"
        ) from err
    return strategy_factory(kind)


def _prefill_output_remap(graph_prefill) -> list[int]:
    """Return the established Layer Partition prefill KV output order."""
    output_count = len(graph_prefill.body[-1].args)
    remap = list(range(output_count))
    if output_count >= 3 and (output_count - 1) % 2 == 0:
        kv_count = output_count - 1
        remap = [i ^ 1 if i < kv_count else i for i in range(output_count)]
    return remap


def export_layer_partitioned_mlir(
    graph_prefill,
    graph_decode,
    config: dict,
    output_dir: str,
    export_debug_wrappers: bool = False,
) -> dict[str, int]:
    """Export per-layer subgraph/main MLIR files for compile-time experiments."""
    driver_prefill = PartitionedGraphDriver(
        graph_prefill, layer_split_strategy(config, "prefill")
    )
    for subgraph in driver_prefill.subgraphs:
        subgraph.lower_to_top_level_ir()
    driver_prefill.construct_main_graph(True)

    driver_decode = PartitionedGraphDriver(
        graph_decode, layer_split_strategy(config, "decode")
    )
    for subgraph in driver_decode.subgraphs:
        subgraph.lower_to_top_level_ir()
    driver_decode.construct_main_graph(True)

    partition_dir = os.path.join(output_dir, "layer_partitioned")
    os.makedirs(partition_dir, exist_ok=True)

    for i, module in enumerate(driver_prefill.subgraphs):
        name = f"subgraph0_prefill{i}.mlir"
        with open(os.path.join(partition_dir, name), "w") as f:
            print(module._imported_module, file=f)
        print(f"[import] Written: layer_partitioned/{name}", file=sys.stderr)
    if export_debug_wrappers:
        for i, module in enumerate(driver_prefill.modules):
            name = f"forward_prefill{i}.mlir"
            with open(os.path.join(partition_dir, name), "w") as f:
                print(module, file=f)
            print(
                f"[import] Written: layer_partitioned/{name}", file=sys.stderr
            )
    prefill_output_remap = _prefill_output_remap(graph_prefill)
    combined_prefill = driver_prefill.construct_combined_main_graph(
        True, prefill_output_remap
    )
    with open(os.path.join(partition_dir, "forward_prefill.mlir"), "w") as f:
        print(combined_prefill, file=f)
    print(
        "[import] Written: layer_partitioned/forward_prefill.mlir",
        file=sys.stderr,
    )

    for i, module in enumerate(driver_decode.subgraphs):
        name = f"subgraph0_decode{i}.mlir"
        with open(os.path.join(partition_dir, name), "w") as f:
            print(module._imported_module, file=f)
        print(f"[import] Written: layer_partitioned/{name}", file=sys.stderr)
    if export_debug_wrappers:
        for i, module in enumerate(driver_decode.modules):
            name = f"forward_decode{i}.mlir"
            with open(os.path.join(partition_dir, name), "w") as f:
                print(module, file=f)
            print(
                f"[import] Written: layer_partitioned/{name}", file=sys.stderr
            )
    combined_decode = driver_decode.construct_combined_main_graph(True)
    with open(os.path.join(partition_dir, "forward_decode.mlir"), "w") as f:
        print(combined_decode, file=f)
    print(
        "[import] Written: layer_partitioned/forward_decode.mlir",
        file=sys.stderr,
    )

    manifest = {
        "prefill_subgraphs": len(driver_prefill.subgraphs),
        "prefill_main_graphs": (
            len(driver_prefill.modules) if export_debug_wrappers else 0
        ),
        "decode_subgraphs": len(driver_decode.subgraphs),
        "decode_regions": len(driver_decode.subgraphs),
        "decode_templates": len(driver_decode.subgraphs),
        "decode_main_graphs": (
            len(driver_decode.modules) if export_debug_wrappers else 0
        ),
        "debug_wrappers": export_debug_wrappers,
    }
    with open(os.path.join(partition_dir, "partition_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(
        "[import] Layer partitioned export complete: "
        f"{manifest['prefill_subgraphs']} prefill + "
        f"{manifest['decode_subgraphs']} decode subgraphs",
        file=sys.stderr,
    )
    return manifest


def export_template_partitioned_mlir(
    graph_prefill, graph_decode, output_dir: str
) -> dict[str, int | bool]:
    """Export unique prefill/decode templates and complete static wrappers."""
    prefill_plan = build_transformer_partition_plan(graph_prefill)
    prefill_driver = TemplatePartitionedGraphDriver(graph_prefill, prefill_plan)
    prefill_subgraphs = prefill_driver.build_template_subgraphs()
    if len(prefill_plan.templates) != len(prefill_subgraphs):
        raise ValueError(
            "prefill template count does not match template subgraph count"
        )
    for subgraph in prefill_subgraphs:
        subgraph.lower_to_top_level_ir()

    decode_plan = build_transformer_partition_plan(graph_decode)
    decode_driver = TemplatePartitionedGraphDriver(graph_decode, decode_plan)
    decode_subgraphs = decode_driver.build_template_subgraphs()
    if len(decode_plan.templates) != len(decode_subgraphs):
        raise ValueError(
            "decode template count does not match template subgraph count"
        )
    for subgraph in decode_subgraphs:
        subgraph.lower_to_top_level_ir()

    partition_dir = os.path.join(output_dir, "layer_partitioned")
    os.makedirs(partition_dir, exist_ok=True)
    for filename in os.listdir(partition_dir):
        if filename in ("forward_prefill.mlir", "forward_decode.mlir") or (
            re.fullmatch(r"subgraph0_(?:prefill|decode)\d+\.mlir", filename)
        ):
            os.remove(os.path.join(partition_dir, filename))

    for unit, subgraph in zip(
        prefill_plan.templates, prefill_subgraphs, strict=True
    ):
        name = f"subgraph0_prefill{unit.template_id}.mlir"
        with open(os.path.join(partition_dir, name), "w") as f:
            print(subgraph._imported_module, file=f)
        print(f"[import] Written: layer_partitioned/{name}", file=sys.stderr)

    combined_prefill = prefill_driver.construct_template_combined_main_graph(
        True, output_remap=_prefill_output_remap(graph_prefill)
    )
    with open(os.path.join(partition_dir, "forward_prefill.mlir"), "w") as f:
        print(combined_prefill, file=f)
    print(
        "[import] Written: layer_partitioned/forward_prefill.mlir",
        file=sys.stderr,
    )

    for unit, subgraph in zip(
        decode_plan.templates, decode_subgraphs, strict=True
    ):
        name = f"subgraph0_decode{unit.template_id}.mlir"
        with open(os.path.join(partition_dir, name), "w") as f:
            print(subgraph._imported_module, file=f)
        print(f"[import] Written: layer_partitioned/{name}", file=sys.stderr)

    combined_decode = decode_driver.construct_template_combined_main_graph(True)
    with open(os.path.join(partition_dir, "forward_decode.mlir"), "w") as f:
        print(combined_decode, file=f)
    print(
        "[import] Written: layer_partitioned/forward_decode.mlir",
        file=sys.stderr,
    )

    manifest = {
        "prefill_regions": len(prefill_plan.partition_sequence),
        "prefill_templates": len(prefill_plan.templates),
        "prefill_subgraphs": len(prefill_subgraphs),
        "prefill_main_graphs": 0,
        "decode_regions": len(decode_plan.partition_sequence),
        "decode_templates": len(decode_plan.templates),
        "decode_subgraphs": len(decode_subgraphs),
        "decode_main_graphs": 0,
        "debug_wrappers": False,
        "template_materialization": True,
    }
    with open(os.path.join(partition_dir, "partition_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(
        "[import] Template export complete: "
        f"{manifest['prefill_regions']} prefill Regions / "
        f"{manifest['prefill_templates']} templates; "
        f"{manifest['decode_regions']} Regions, "
        f"{manifest['decode_templates']} templates",
        file=sys.stderr,
    )
    return manifest


# ──────────────────────────────────────────────────────────────────────────────
# Quantization (variant-specific)
# ──────────────────────────────────────────────────────────────────────────────


def _align_verify_parameter_names(reference, graph):
    """Use the shared parameter names even though verify omits n_valid.

    Dynamo numbers parameters and inputs together. The parameter objects
    already matched by identity during tracing; this aligns the names used
    to find the shared IME weight copies.
    """
    renames = {
        actual.name: canonical.name
        for canonical, actual in zip(
            reference.params, graph.params, strict=True
        )
        if actual.name != canonical.name
    }

    def rename(old, new):
        if new in graph.node_table:
            raise RuntimeError(f"qwen4: verify name collision for {new}")
        node = graph.node_table.pop(old)
        for child in set(node._children):
            graph.node_table[child].replace_input(old, new)
        node.name = new
        graph.node_table[new] = node

    inputs = {node.name for node in graph.inputs}
    for name in set(renames.values()) & inputs:
        rename(name, f"verify_input_{name}")
    for name in renames:
        rename(name, f"verify_param_{name}")
    for old, new in renames.items():
        rename(f"verify_param_{old}", new)


def align_mtp_parameters(graphs):
    """Keep identical packed argument slots even in graphs that only use K/V."""
    parameters = {}
    for name in ("mtp_draft", "mtp_prefill", "mtp_kv"):
        graph = graphs[name]
        for node, tensor in zip(graph.params, graph._params_ref, strict=True):
            if node.name not in parameters:
                parameters[node.name] = (node.tensor_meta.copy(), tensor)
                continue
            meta, previous = parameters[node.name]
            if node.tensor_meta != meta or not torch.equal(tensor, previous):
                raise RuntimeError(
                    f"Qwen4 MTP: layout mismatch for {node.name} in {name}"
                )
    for graph in graphs.values():
        old = {node.name: node for node in graph.params}
        inputs = [node.name for node in graph.inputs]
        ordered = []
        for name, (meta, _) in parameters.items():
            node = old.get(name)
            if node is None:
                node = PlaceholderOp()
                node.name = name
                node._tensor_meta = meta.copy()
                graph.node_table[name] = node
            ordered.append(node)
        graph.body[:] = [
            *ordered,
            *(node for node in graph.body if node.name not in old),
        ]
        indices = {node.name: i for i, node in enumerate(graph.body)}
        graph._inputs = [indices[name] for name in inputs]
        graph._fake_params = list(range(len(ordered)))
        graph._params_ref = [tensor for _, tensor in parameters.values()]


def apply_mtp_w4(graphs, config, width):
    """Pack the three MTP graphs into a shared layout and add the LM head kernel."""
    from buddy.compiler.graph.transform.k3_w4 import k3_w4_rewrite, kernel_spec

    threads = config["compilation"]["num_threads"]
    rows = {
        "mtp_prefill": config["prefill_chunk"],
        "mtp_kv": config["verify_rows"] - 1,
        "mtp_draft": 1,
    }
    packed = {"moe_ime": True}
    ime_weights = set()
    kernels = {}
    for name, graph in graphs.items():
        graph.perform([eliminate_transpose, eliminate_matmul_transpose_reshape])
        pos = graph._qwen4_input_roles.index("cache_position")
        specs = k3_w4_rewrite(
            graph,
            rows[name],
            graph.inputs[pos].name,
            threads,
            use_ime=name == "mtp_prefill",
            ime_weights=ime_weights,
            cache=packed,
            moe_ime=True,
            router_bf16=True,
            few=name == "mtp_kv" and rows[name] > 1,
            mtp=True,
        )
        kernels.update((spec["name"], spec) for spec in specs)
    align_mtp_parameters(graphs)
    head = kernel_spec("plain", 1, width, [config["mtp_vocab"]], False, threads)
    kernels[head["name"]] = head
    return kernels, head["name"]


def apply_k3_w4(
    graph_prefill,
    graph_decode,
    config: dict,
    output_dir: str,
    *,
    graph_verify=None,
    emulate_ime=False,
    mtp_kernels=None,
):
    """w4g32: every Linear layer and the attention of both graphs become calls
    to the int4 kernels of graph/transform/k3_w4.py, which are written to
    k3_kernels-w4g32.mlir (compile_pipeline.py pipeline "kernels"); with
    "prefill_ime", the prefill tiles on the matrix engine to
    k3_kernels_ime-w4g32.mlir (pipeline "kernels_ime").

    Prefill (prefill_chunk rows) and decode (one row) get the same parameter
    rewrite: they share the weights. Prefill goes first: with "prefill_ime"
    it records the weights its matrix-engine tiles read in a second, IME
    layout, and decode gets the same copies; with "moe_ime" too, the MoE
    blocks of both graphs run on the matrix engine, on their experts in the
    IME layout."""
    from buddy.compiler.graph.transform.k3_w4 import (
        gdr_commit_spec,
        gen_kernels,
        k3_w4_rewrite,
    )

    threads = config["compilation"]["num_threads"]
    if config.get("kernels") == "a210":
        return apply_a210_w4(graph_prefill, graph_decode, config, output_dir)
    use_ime = bool(config.get("prefill_ime"))
    ime_weights = set()
    # the MoE weights, packed once for both graphs
    packed = {}
    specs = {}
    graphs = [
        (graph_prefill, config["prefill_chunk"], use_ime, False),
        (graph_decode, 1, False, False),
    ]
    if graph_verify is not None:
        _align_verify_parameter_names(graph_prefill, graph_verify)
        graphs.append((graph_verify, config["verify_rows"], False, True))
    for graph, rows, ime, few in graphs:
        # inputs: the token ids, then the start position
        pos = graph._qwen4_input_roles.index("cache_position") if few else 1
        for spec in k3_w4_rewrite(
            graph,
            rows,
            graph.inputs[pos].name,
            threads,
            ime,
            ime_weights,
            packed,
            moe_ime=bool(config.get("moe_ime")),
            router_bf16=bool(config.get("router_bf16")),
            merge_pairs=bool(config.get("merge_pairs")),
            few=few,
        ):
            specs[spec["name"]] = spec
            if few and spec["kind"] == "gdr" and spec.get("keep_state"):
                commit = gdr_commit_spec(
                    rows,
                    spec["hk"],
                    spec["hv"],
                    spec["dk"],
                    spec["dv"],
                    threads,
                )
                specs[commit["name"]] = commit

    def shapes(graph):
        return [
            (tuple(p.tensor_meta["shape"]), p.tensor_meta["dtype"])
            for p in graph.params
        ]

    if shapes(graph_prefill) != shapes(graph_decode):
        raise RuntimeError("w4g32: prefill and decode parameters differ")
    if graph_verify is not None:
        fingerprints = [
            list(zip((p.name for p in graph.params), shapes(graph)))
            for graph, _, _, _ in graphs
        ]
        if (
            fingerprints[0] != fingerprints[1]
            or fingerprints[0] != fingerprints[2]
        ):
            raise RuntimeError(
                "w4g32: prefill, decode and verify parameters differ"
            )
    if mtp_kernels:
        for name, spec in mtp_kernels.items():
            if name in specs and specs[name] != spec:
                raise RuntimeError(
                    f"Qwen4 MTP: kernel specification differs for {name}"
                )
            specs[name] = spec
    for part, name in (("main", "k3_kernels"), ("ime", "k3_kernels_ime")):
        if part == "ime" and (not (use_ime or mtp_kernels) or emulate_ime):
            continue
        path = os.path.join(output_dir, f"{name}-w4g32.mlir")
        with open(path, "w") as f:
            f.write(gen_kernels(specs.values(), part, emulate_ime=emulate_ime))
        print(f"[import] Written: {os.path.basename(path)}", file=sys.stderr)


def apply_a210_w4(graph_prefill, graph_decode, config: dict, output_dir: str):
    """w4g32 with "kernels": "a210": the rewrite of apply_k3_w4 with the
    kernels of graph/transform/a210_w4.py (RVV, VLEN 128, the work of each
    kernel split by "thread_weights", the prefill tiles of each thread
    those of its core in "thread_cores"), written to
    a210_kernels-w4g32.mlir (compile_pipeline.py pipeline "kernels")."""
    from buddy.compiler.graph.transform.a210_w4 import (
        a210_w4_rewrite,
        gen_kernels,
    )

    threads = config["compilation"]["num_threads"]
    weights = config.get("thread_weights")
    cores = config.get("thread_cores")
    specs = {}
    for graph, rows in (
        (graph_prefill, config["prefill_chunk"]),
        (graph_decode, 1),
    ):
        # inputs: the token ids, then the start position
        for spec in a210_w4_rewrite(
            graph, rows, graph.inputs[1].name, threads, weights, cores
        ):
            specs[spec["name"]] = spec

    def shapes(graph):
        return [
            (tuple(p.tensor_meta["shape"]), p.tensor_meta["dtype"])
            for p in graph.params
        ]

    if shapes(graph_prefill) != shapes(graph_decode):
        raise RuntimeError("w4g32: prefill and decode parameters differ")
    path = os.path.join(output_dir, "a210_kernels-w4g32.mlir")
    with open(path, "w") as f:
        f.write(gen_kernels(specs.values()))
    print(f"[import] Written: {os.path.basename(path)}", file=sys.stderr)


def extract_k3_weights(graph, config: dict) -> dict[str, numpy.ndarray]:
    """w4g32: the f32 parameters and the packed int4 weights, each in
    parameter order, as the forward functions take them."""
    from buddy.compiler.graph.type import TensorDType

    f32, i8 = [], []
    for node, ref in zip(graph.params, graph._params_ref):
        ref = ref.detach()
        if ref.dtype == torch.bfloat16:
            ref = ref.float()  # bf16 weights (load_qwen4_moe): exact
        data = ref.contiguous().numpy().reshape(-1)
        if node.tensor_meta["dtype"] == TensorDType.Int8:
            i8.append(data.astype(numpy.int8, copy=False))
        else:
            f32.append(data.astype(numpy.float32, copy=False))
    buckets = {
        "f32_params": numpy.concatenate(f32),
        "i8_params": numpy.concatenate(i8),
    }
    # gen_config.w4g32_param_counts sized the session's buffers.
    for w in config["weights"]:
        actual = len(buckets[w["tag"]])
        if actual != w["num_elements"]:
            raise RuntimeError(
                f"w4g32: {w['tag']} has {actual} elements, gen_config "
                f"expected {w['num_elements']}"
            )
    return buckets


def apply_quantization(graph_prefill, graph_decode, variant: str):
    """Apply quantization transforms based on the variant name."""
    if variant in ("w8a32", "w8a16"):
        from buddy.compiler.graph.transform.quantization import (
            weight_only_channel_wise,
        )

        weight_only_channel_wise(graph_prefill)
        weight_only_channel_wise(graph_decode)
    elif variant == "w8a8":
        from buddy.compiler.graph.transform.quantization import (
            w8a8_channel_wise,
        )

        w8a8_channel_wise(graph_prefill)
        w8a8_channel_wise(graph_decode)
    elif variant == "w4a16":
        from buddy.compiler.graph.transform.quantization import (
            weight_only_int4_f16_channel_wise,
        )

        weight_only_int4_f16_channel_wise(graph_prefill)
        weight_only_int4_f16_channel_wise(graph_decode)
    else:
        raise ValueError(f"Unknown quantization variant: {variant}")

    print(f"[import] Quantization applied: {variant}", file=sys.stderr)


# ──────────────────────────────────────────────────────────────────────────────
# Weight extraction
# ──────────────────────────────────────────────────────────────────────────────


def extract_plain_weights(
    params: list, config: dict
) -> dict[str, numpy.ndarray]:
    """Extract weights for non-quantized variants (f32/f16/bf16)."""
    activation = config["precision"]["activation_type"]

    if activation == "bf16":
        all_param = numpy.concatenate(
            [p.detach().float().numpy().reshape([-1]) for p in params]
        )
        all_param_bf16 = numpy.frombuffer(
            all_param.astype(numpy.float32).tobytes(), dtype=numpy.uint16
        )[1::2]
        return {"params": all_param_bf16}
    elif activation == "f16":
        all_param = numpy.concatenate(
            [p.detach().numpy().reshape([-1]) for p in params]
        )
        return {"params": all_param}
    else:
        all_param = numpy.concatenate(
            [p.detach().numpy().reshape([-1]) for p in params]
        )
        return {"params": all_param}


def plain_weight_dtype(config: dict):
    activation = config["precision"]["activation_type"]
    if activation == "bf16":
        return numpy.uint16
    if activation == "f16":
        return numpy.float16
    return numpy.float32


def export_plain_weights_direct(
    params: list, config: dict, output_dir: str, file_key: str = "file"
) -> dict:
    """Write non-quantized weights directly without a giant concatenate.

    Only handles the primary "params" bucket. `file_key` selects which of its
    file names to write: "file" for the plain weights, "decode_file" for the
    panel-packed copy that decode is handed when decode_pack is on. Both hold the
    same parameters at the same offsets -- packing only permutes the bytes
    inside each matmul weight -- so the same writer serves for both.
    """
    weight = next((w for w in config["weights"] if w["tag"] == "params"), None)
    if weight is None:
        raise ValueError("plain direct weight export expects a params bucket")

    dtype = plain_weight_dtype(config)
    total_elements = sum(p.numel() for p in params)
    if file_key == "file" and int(weight["num_elements"]) != total_elements:
        print(
            f"[import] Updated {weight['tag']}: "
            f"{weight['num_elements']} → {total_elements}",
            file=sys.stderr,
        )
        weight["num_elements"] = total_elements
    if int(weight["num_elements"]) != total_elements:
        raise ValueError(
            f"{weight[file_key]} has {total_elements} elements but "
            f"{weight['file']} has {weight['num_elements']}; packing must not "
            "change the parameter layout."
        )

    path = os.path.join(output_dir, weight[file_key])
    mm = numpy.memmap(path, dtype=dtype, mode="w+", shape=(total_elements,))
    offset = 0
    activation = config["precision"]["activation_type"]
    for p in params:
        count = p.numel()
        tensor = p.detach()
        if activation == "bf16":
            param_f32 = tensor.float().numpy().reshape([-1])
            part = numpy.frombuffer(
                param_f32.astype(numpy.float32).tobytes(), dtype=numpy.uint16
            )[1::2]
            mm[offset : offset + count] = part
        elif activation == "f16":
            mm[offset : offset + count] = tensor.numpy().reshape([-1])
        else:
            mm[offset : offset + count] = tensor.numpy().reshape([-1])
        offset += count
    mm.flush()
    del mm

    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(
        f"[import] Written: {weight[file_key]} ({size_mb:.1f} MB, "
        f"{total_elements:,} elements)",
        file=sys.stderr,
    )
    return {"params": total_elements}


def extract_quantized_weights(
    graph_prefill, original_params: list, config: dict
) -> dict[str, numpy.ndarray]:
    """Extract weights for quantized variants, splitting by dtype bucket."""
    from buddy.compiler.graph.type import TensorDType

    variant = config["variant"]
    activation = config["precision"]["activation_type"]
    num_original = len(original_params)
    # W4A16: int4 range [-8, 7], scales use amax/7; weights packed 2 nibbles/byte (see
    # examples/BuddyDeepSeekR1/import_deepseek_r1_w4a16.py). W8A*: int8 [-128,127].
    is_w4a16 = variant == "w4a16"
    quant_max = 7.0 if is_w4a16 else 127.0

    float_tag = "f16_params" if activation == "f16" else "f32_params"
    int_tag = "i4_params" if variant == "w4a16" else "i8_params"

    float_parts = []
    int_parts = []

    def pack_int4_nibbles(flat: numpy.ndarray) -> numpy.ndarray:
        """Pack int4 values (stored as int8 in [-8,7]) two per byte."""
        assert flat.shape[0] % 2 == 0, f"odd int4 element count {flat.shape[0]}"
        low = flat[0::2].astype(numpy.uint8) & 0x0F
        high = (flat[1::2].astype(numpy.uint8) & 0x0F) << 4
        return (low | high).astype(numpy.int8)

    for i, param_node in enumerate(graph_prefill.params):
        if i < num_original:
            tensor = original_params[i]
            if param_node.tensor_meta.get("dtype") == TensorDType.Int8:
                scaler_name = "scaler_" + param_node.name
                scaler_node = graph_prefill.node_table.get(scaler_name)
                assert scaler_node is not None, (
                    f"Missing scaler for {param_node.name}"
                )

                scaler_shape = list(scaler_node.tensor_meta["shape"])
                quant_axis = next(
                    j for j, s in enumerate(scaler_shape) if s != 1
                )
                reduce_dims = [
                    d for d in range(tensor.dim()) if d != quant_axis
                ]
                if not reduce_dims:
                    reduce_dims = [0]

                amax = tensor.abs().amax(dim=reduce_dims, keepdim=True)
                scale = (amax / quant_max).clamp(min=1e-10)
                if is_w4a16:
                    weight_q = torch.clamp(
                        torch.round(tensor / scale), -8, 7
                    ).to(torch.int8)
                    flat = weight_q.detach().numpy().reshape([-1])
                    int_parts.append(pack_int4_nibbles(flat))
                else:
                    weight_i8 = torch.clamp(
                        torch.round(tensor / scale), -128, 127
                    ).to(torch.int8)
                    int_parts.append(weight_i8.detach().numpy().reshape([-1]))
            else:
                if activation == "f16":
                    float_parts.append(
                        tensor.detach().half().numpy().reshape([-1])
                    )
                else:
                    float_parts.append(tensor.detach().numpy().reshape([-1]))
        else:
            assert param_node.name.startswith("scaler_"), (
                f"Expected scaler param, got {param_node.name}"
            )
            weight_name = param_node.name[len("scaler_") :]
            weight_idx = next(
                j
                for j, p in enumerate(graph_prefill.params[:num_original])
                if p.name == weight_name
            )
            tensor = original_params[weight_idx]
            scaler_shape = list(param_node.tensor_meta["shape"])
            quant_axis = next(j for j, s in enumerate(scaler_shape) if s != 1)
            reduce_dims = [d for d in range(tensor.dim()) if d != quant_axis]
            if not reduce_dims:
                reduce_dims = [0]

            amax = tensor.abs().amax(dim=reduce_dims, keepdim=True)
            scale = (amax / quant_max).clamp(min=1e-10)

            if activation == "f16":
                float_parts.append(scale.half().detach().numpy().reshape([-1]))
            else:
                float_parts.append(scale.detach().numpy().reshape([-1]))

    result = {}
    if float_parts:
        result[float_tag] = numpy.concatenate(float_parts)
    if int_parts:
        result[int_tag] = numpy.concatenate(int_parts)
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Export
# ──────────────────────────────────────────────────────────────────────────────


def export_mlir(
    driver_prefill,
    driver_decode,
    config: dict,
    output_dir: str,
    *,
    driver_verify=None,
):
    """Write MLIR files for prefill and decode."""
    variant = config["variant"]
    suffix = f"-{variant}" if variant not in ("f32",) else ""

    files = {
        f"subgraph0_prefill{suffix}.mlir": driver_prefill.subgraphs[
            0
        ]._imported_module,
        f"forward_prefill{suffix}.mlir": driver_prefill.construct_main_graph(
            True
        ),
        f"subgraph0_decode{suffix}.mlir": driver_decode.subgraphs[
            0
        ]._imported_module,
        f"forward_decode{suffix}.mlir": driver_decode.construct_main_graph(
            True
        ),
    }
    if driver_verify is not None:
        files[f"subgraph0_verify{suffix}.mlir"] = driver_verify.subgraphs[
            0
        ]._imported_module
        files[f"forward_verify{suffix}.mlir"] = (
            driver_verify.construct_main_graph(True)
        )

    for name, content in files.items():
        path = os.path.join(output_dir, name)
        with open(path, "w") as f:
            print(content, file=f)
        print(f"[import] Written: {name}", file=sys.stderr)


def _mtp_shared_weight_offsets(main_graph, width, vocab):
    """Check the shared layouts and return the embedding and head offsets."""
    from buddy.compiler.graph.transform.k3_w4 import packed_bytes
    from buddy.compiler.graph.type import TensorDType

    roles = {
        name: key for key, name in main_graph._qwen4_shared_parameters.items()
    }
    offsets = {}
    buckets = {TensorDType.Float32: 0, TensorDType.Int8: 0}
    for node, tensor in zip(
        main_graph.params, main_graph._params_ref, strict=True
    ):
        dtype = node.tensor_meta["dtype"]
        if node.name in roles:
            offsets[roles[node.name]] = (dtype, buckets[dtype], tensor.numel())
        buckets[dtype] += tensor.numel()
    embed_dtype, embed_offset, embed_size = offsets["embedding"]
    lm_dtype, head_offset, head_size = offsets["lm_head"]
    if embed_dtype != TensorDType.Float32 or embed_size != vocab * width:
        raise RuntimeError(
            "Qwen4 MTP: the main embedding does not match the f32 layout"
        )
    if lm_dtype != TensorDType.Int8 or head_size != packed_bytes(width, vocab):
        raise RuntimeError(
            "Qwen4 MTP: the main LM head does not match the W4G32 layout"
        )
    return embed_offset, head_offset


def _export_mtp_weights(graph, output_dir):
    """Write the draft parameters in the order used by the compiled functions."""
    from buddy.compiler.graph.type import TensorDType

    weights = {}
    for dtype, tag in ((TensorDType.Float32, "f32"), (TensorDType.Int8, "q4")):
        name = f"mtp-w4g32-{tag}.data"
        size = 0
        with open(os.path.join(output_dir, name), "wb") as file:
            for param, value in zip(
                graph.params, graph._params_ref, strict=True
            ):
                if param.tensor_meta["dtype"] == dtype:
                    value = (
                        value.float() if dtype == TensorDType.Float32 else value
                    )
                    value.contiguous().numpy().tofile(file)
                    size += value.numel()
        weights[tag] = {"file": name, "num_elements": size}
        print(f"[import] Written: {name} ({size:,} elements)", file=sys.stderr)
    return weights


def export_mtp_graphs(graphs, main_graph, head_kernel, config, tc, output_dir):
    """Write the MTP modules and record the offsets into the main weights."""
    from buddy.compiler.graph.transform.k3_w4 import packed_bytes

    width = tc.hidden_size
    embed_offset, head_offset = _mtp_shared_weight_offsets(
        main_graph, width, tc.vocab_size
    )
    cache = [
        1,
        tc.num_key_value_heads,
        config["shape"]["max_token_len"],
        tc.head_dim,
    ]
    abi = {
        "kv_shape": cache,
        "hidden_size": width,
        "streams_size": tc.hc_count * width,
        "embedding_f32_offset": embed_offset,
        "lm_head_i8_offset": head_offset,
        "lm_head_prefix_bytes": packed_bytes(width, config["mtp_vocab"]),
        "lm_head_kernel": head_kernel,
    }
    rows = {
        "mtp_prefill": config["prefill_chunk"],
        "mtp_kv": config["verify_rows"] - 1,
        "mtp_draft": 1,
    }
    for name, graph in graphs.items():
        graph.fuse_ops([simply_fuse, apply_classic_fusion])
        subgraph = f"subgraph0_{name}"
        graph.op_groups[subgraph] = graph.op_groups.pop("subgraph0")
        graph.group_map_device[subgraph] = DeviceType.CPU
        driver = GraphDriver(graph)
        driver.subgraphs[0].lower_to_top_level_ir()
        function = f"forward_{name}"
        path = os.path.join(output_dir, f"{function}-w4g32.mlir")
        with open(path, "w") as file:
            print(driver.construct_main_graph(True), file=file)
        with open(
            os.path.join(output_dir, f"{subgraph}-w4g32.mlir"), "w"
        ) as file:
            print(driver.subgraphs[0]._imported_module, file=file)
        shape = {
            "embeds": [rows[name], width],
            "streams": [rows[name], tc.hc_count * width],
            "cache_position": [rows[name]],
            "k_cache": cache,
            "v_cache": cache,
            "mixed": [rows[name], width],
        }
        abi[function] = qwen4_abi(graph)
        check_qwen4_abi(path, function, abi[function], shape)
    abi["weights"] = _export_mtp_weights(graphs["mtp_draft"], output_dir)
    return abi


def export_weights(
    weight_buckets: dict[str, numpy.ndarray],
    config: dict,
    output_dir: str,
):
    """Write weight data files."""
    weights_config = config["weights"]
    tag_to_file = {w["tag"]: w["file"] for w in weights_config}

    actual_sizes = {}
    for tag, data in weight_buckets.items():
        fname = tag_to_file.get(tag, f"arg0-{tag}.data")
        path = os.path.join(output_dir, fname)
        data.tofile(path)
        size_mb = data.nbytes / (1024 * 1024)
        actual_sizes[tag] = len(data)
        print(
            f"[import] Written: {fname} ({size_mb:.1f} MB, "
            f"{actual_sizes[tag]:,} elements)",
            file=sys.stderr,
        )

    return actual_sizes


def weights_manifest_path(output_dir: str) -> str:
    return os.path.join(output_dir, ".buddy_weights_manifest.json")


def expected_weight_entries(config: dict, output_dir: str) -> list[dict]:
    entries = []
    for weight in config["weights"]:
        entries.append(
            {
                "tag": weight["tag"],
                "file": weight["file"],
                "bytes_per_element": int(weight["bytes_per_element"]),
                "num_elements": int(weight["num_elements"]),
                "path": os.path.join(output_dir, weight["file"]),
            }
        )
        # Listed so the reuse check sees it. Its size matches the plain file
        # exactly, so size alone cannot tell them apart -- that is what the
        # vector_size in the manifest payload is for.
        if weight.get("decode_file"):
            entries.append(
                {
                    "tag": f"{weight['tag']}_decode",
                    "file": weight["decode_file"],
                    "bytes_per_element": int(weight["bytes_per_element"]),
                    "num_elements": int(weight["num_elements"]),
                    "path": os.path.join(output_dir, weight["decode_file"]),
                }
            )
    return entries


# The config options of apply_k3_w4 that change the w4g32 weight files
# (weights_manifest_payload).
W4G32_LAYOUT_OPTIONS = ("prefill_ime", "moe_ime", "router_bf16", "merge_pairs")


def w4g32_layout(config: dict) -> str:
    """The kernel collection of a w4g32 model and the version of its weight
    layout: the W4G32_LAYOUT_VERSION that graph/transform/<kernels>_w4.py
    must declare (a missing one is an error, not a silent default)."""
    kernels = config.get("kernels") or "k3"
    module = importlib.import_module(
        f"buddy.compiler.graph.transform.{kernels}_w4"
    )
    return f"{kernels}:{module.W4G32_LAYOUT_VERSION}"


def checkpoint_files(model_path: str, key_part: str | None = None) -> list:
    """[name, size, modification time] of each weight file of the local
    checkpoint at `model_path` (those with a weight whose name contains
    `key_part`, if given), for the reuse checks: a checkpoint updated in
    place changes them. Empty for a checkpoint that is not a directory."""
    if not os.path.isdir(model_path):
        return []
    names = None
    for index in (
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    ):
        path = os.path.join(model_path, index)
        if os.path.exists(path):
            with open(path) as f:
                weight_map = json.load(f)["weight_map"]
            names = {
                v
                for k, v in weight_map.items()
                if key_part is None or key_part in k
            }
            break
    if names is None:
        names = {"model.safetensors", "pytorch_model.bin"}
    files = []
    for name in sorted(names):
        path = os.path.join(model_path, name)
        if os.path.exists(path):
            st = os.stat(path)
            files.append([name, st.st_size, st.st_mtime_ns])
    return files


def weights_manifest_payload(config: dict, output_dir: str) -> dict:
    model_path = resolve_model_path(config)
    payload = {
        "model_path": model_path,
        # the checkpoint's files, so that one updated in place is not
        # taken for the one the weights were exported from
        "checkpoint_files": checkpoint_files(model_path),
        "model_id": config.get("model_id"),
        "model_family": config.get("model_family"),
        "variant": config.get("variant"),
        "precision": config.get("precision", {}),
        # Packing changes the bytes of a weight file but not its size, so a
        # size check cannot see a change of panel width. Record it, so that
        # changing it invalidates the reuse check instead of silently leaving
        # decode reading weights packed for a different kernel.
        "decode_pack": config.get("decode_pack", {"enabled": False}),
        "weights": [
            {
                "tag": entry["tag"],
                "file": entry["file"],
                "bytes_per_element": entry["bytes_per_element"],
                "num_elements": entry["num_elements"],
                "size_bytes": entry["bytes_per_element"]
                * entry["num_elements"],
            }
            for entry in expected_weight_entries(config, output_dir)
        ],
    }
    # Likewise the int4 tiles of w4g32: a change of their layout (or of the
    # kernels that read them) keeps the file sizes. Only w4g32 manifests get
    # the field, so that the manifests of other variants stay as they were
    # (the comparison is exact) and their weights are still reused.
    if config.get("variant") == "w4g32":
        payload["w4g32_layout"] = w4g32_layout(config)
        # and the options of apply_k3_w4 that decide which bytes go where at
        # the same sizes ("moe_ime": the experts in the IME layout instead of
        # the RVV one). Only the options that are on, so that the manifests
        # of builds without them stay as they were.
        options = [k for k in W4G32_LAYOUT_OPTIONS if config.get(k)]
        if options:
            payload["w4g32_options"] = options
    # Qwen4: the parameters of the traced step (qwen4_moe.QWEN4_STEP_VERSION)
    if config.get("architecture") == "Qwen4MoeForCausalLM":
        import qwen4_moe

        payload["qwen4_step"] = qwen4_moe.QWEN4_STEP_VERSION
    return payload


def write_weights_manifest(config: dict, output_dir: str) -> None:
    path = weights_manifest_path(output_dir)
    with open(path, "w") as f:
        json.dump(weights_manifest_payload(config, output_dir), f, indent=2)
        f.write("\n")
    print(f"[import] Written: {os.path.basename(path)}", file=sys.stderr)


def can_reuse_existing_weights(config: dict, output_dir: str) -> bool:
    manifest_file = weights_manifest_path(output_dir)
    if not os.path.exists(manifest_file):
        return False

    try:
        with open(manifest_file) as f:
            existing_manifest = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False

    expected_manifest = weights_manifest_payload(config, output_dir)
    if existing_manifest != expected_manifest:
        return False

    for entry in expected_weight_entries(config, output_dir):
        expected_size = entry["bytes_per_element"] * entry["num_elements"]
        try:
            actual_size = os.path.getsize(entry["path"])
        except OSError:
            return False
        if actual_size != expected_size:
            return False

    return True


def update_config(config: dict, actual_sizes: dict, output_dir: str):
    """Update config JSON with actual weight sizes computed during import."""
    changed = False
    for w in config["weights"]:
        if w["tag"] in actual_sizes:
            actual = actual_sizes[w["tag"]]
            if w["num_elements"] != actual:
                print(
                    f"[import] Updated {w['tag']}: {w['num_elements']} → {actual}",
                    file=sys.stderr,
                )
                w["num_elements"] = actual
                changed = True

    if changed:
        config_path = os.path.join(
            output_dir, f"{config['model_id']}_config.json"
        )
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)
            f.write("\n")
        print(f"[import] Updated config: {config_path}", file=sys.stderr)


# ──────────────────────────────────────────────────────────────────────────────
# Main orchestration
# ──────────────────────────────────────────────────────────────────────────────


def import_model(
    config: dict,
    output_dir: str,
    export_layer_partitioned: bool = False,
    export_template_partitioned: bool = False,
    export_layer_partition_debug_wrappers: bool = False,
    export_full_mlir: bool = True,
    direct_plain_weight_export: bool = True,
    reuse_existing_weights: bool = False,
    skip_weights: bool = False,
    emulate_ime: bool = False,
):
    """Full import pipeline: load → compile → transform → export."""
    if export_layer_partitioned and export_template_partitioned:
        raise ValueError(
            "layer and template partitioned exports are mutually exclusive"
        )
    os.makedirs(output_dir, exist_ok=True)
    variant = config["variant"]
    is_quantized = variant.startswith("w")
    chunked_prefill = bool(config.get("prefill_chunk"))
    if chunked_prefill and (
        export_layer_partitioned or export_template_partitioned
    ):
        raise ValueError(
            "prefill_chunk is not supported with partitioned exports"
        )

    # 1. Load model
    with timed_import_step("load_model"):
        model = load_model(config)

    if is_tiered_kv_cache(config):
        if is_quantized:
            raise ValueError(
                "tiered KV cache import does not support quantized variants"
            )
        if config.get("decode_pack", {}).get("enabled"):
            raise ValueError(
                "decode_pack is not yet supported with tiered_kv_cache"
            )
        with timed_import_step("compile_tiered_graphs"):
            original_params = compile_and_export_tiered_graphs(
                model,
                config,
                output_dir,
                export_layer_partitioned=export_layer_partitioned,
                export_template_partitioned=export_template_partitioned,
            )
        with timed_import_step("export_weights"):
            if reuse_existing_weights and can_reuse_existing_weights(
                config, output_dir
            ):
                print("[import] Reusing existing weight data.", file=sys.stderr)
            elif skip_weights:
                print("[import] Skipped weight export.", file=sys.stderr)
            elif direct_plain_weight_export:
                actual_sizes = export_plain_weights_direct(
                    original_params, config, output_dir
                )
                update_config(config, actual_sizes, output_dir)
                write_weights_manifest(config, output_dir)
            else:
                weight_buckets = extract_plain_weights(original_params, config)
                actual_sizes = export_weights(
                    weight_buckets, config, output_dir
                )
                update_config(config, actual_sizes, output_dir)
                write_weights_manifest(config, output_dir)
        print("[import] Tiered KV cache import complete.", file=sys.stderr)
        return

    # 2. Compile graphs
    qwen4 = config.get("architecture") == "Qwen4MoeForCausalLM"
    graph_verify = None
    mtp_graphs = None
    mtp_kernels = None
    if qwen4:
        # the n-gram table first, then freed: the rest of the import does
        # not hold it (82 GB as f32, 41 GB as bf16 for Qwen4-35B-A3B)
        with timed_import_step("export_ngram_table"):
            export_qwen4_ngram(
                model, config, output_dir, reuse=reuse_existing_weights
            )
        release_qwen4_ngram(model)
    with timed_import_step("compile_graphs"):
        if qwen4:
            graphs_prefill, graphs_decode, original_params, graph_verify = (
                compile_qwen4_graphs(model, config)
            )
        elif chunked_prefill:
            graphs_prefill, graphs_decode, original_params = (
                compile_chunk_graphs(model, config)
            )
        else:
            graphs_prefill, graphs_decode, original_params = compile_graphs(
                model, config
            )
    if config.get("mtp"):
        from qwen4_moe import load_mtp

        with timed_import_step("compile_mtp_graphs"):
            mtp_weights = load_mtp(resolve_model_path(config), model.config)
            mtp_graphs = compile_qwen4_mtp(config, model.config, mtp_weights)
            mtp_kernels, mtp_head = apply_mtp_w4(
                mtp_graphs, config, model.config.hidden_size
            )
            del mtp_weights

    # 3. Pre-fusion transforms
    with timed_import_step("pre_transforms"):
        apply_pre_transforms(graphs_prefill[0], graphs_decode[0], graph_verify)

    # 3b. Opt-in decode weight panel-packing (see gen_config.derive_decode_pack).
    # Must come after apply_pre_transforms, so the weights are already [K, N],
    # and before the decode parameters are written out in step 8.
    decode_pack = config.get("decode_pack", {"enabled": False})
    if decode_pack.get("enabled"):
        if is_quantized:
            raise ValueError(
                "decode_pack is only supported for f32/f16/bf16 variants"
            )
        with timed_import_step("pack_decode_weights"):
            pack_decode_weights(graphs_decode[0], decode_pack)

    # 4. Quantization (if applicable)
    if variant == "w4g32":
        with timed_import_step("k3_w4"):
            apply_k3_w4(
                graphs_prefill[0],
                graphs_decode[0],
                config,
                output_dir,
                graph_verify=graph_verify,
                emulate_ime=emulate_ime,
                mtp_kernels=mtp_kernels,
            )
    elif is_quantized:
        with timed_import_step("quantization"):
            apply_quantization(graphs_prefill[0], graphs_decode[0], variant)

    # 5. Extract weights (before fusion changes the graph)
    reused_weights = False
    direct_weight_export = False
    with timed_import_step("extract_weights"):
        if reuse_existing_weights and can_reuse_existing_weights(
            config, output_dir
        ):
            weight_buckets = {}
            reused_weights = True
            print("[import] Reusing existing weight data.", file=sys.stderr)
        elif skip_weights:
            if is_quantized:
                raise ValueError(
                    "--skip-weights is only supported for f32/f16/bf16"
                )
            weight_buckets = {}
        elif variant == "w4g32":
            weight_buckets = extract_k3_weights(graphs_prefill[0], config)
        elif is_quantized:
            weight_buckets = extract_quantized_weights(
                graphs_prefill[0], original_params, config
            )
        elif direct_plain_weight_export:
            weight_buckets = {}
            direct_weight_export = True
        else:
            weight_buckets = extract_plain_weights(original_params, config)

    # 6. Fusion + subgraph rename
    with timed_import_step("fusion"):
        apply_fusion(
            graphs_prefill[0],
            graphs_decode[0],
            chunked_prefill=chunked_prefill,
            graph_verify=graph_verify,
        )

    apply_attention_options(graphs_prefill[0], config, "prefill")
    apply_attention_options(
        graphs_decode[0], config, "decode", config["shape"]["max_token_len"]
    )
    if graph_verify is not None:
        apply_attention_options(
            graph_verify, config, "decode", config["shape"]["max_token_len"]
        )

    if export_layer_partitioned:
        with timed_import_step("export_layer_partitioned_mlir"):
            export_layer_partitioned_mlir(
                graphs_prefill[0],
                graphs_decode[0],
                config,
                output_dir,
                export_debug_wrappers=export_layer_partition_debug_wrappers,
            )
    if export_template_partitioned:
        with timed_import_step("export_template_partitioned_mlir"):
            export_template_partitioned_mlir(
                graphs_prefill[0], graphs_decode[0], output_dir
            )

    # 7. Export whole-graph MLIR when requested. Partitioned runtime builds
    # consume layer_partitioned/forward_*.mlir instead, so this is optional.
    if export_full_mlir:
        with timed_import_step("export_full_mlir"):
            driver_prefill, driver_decode, driver_verify = create_drivers(
                graphs_prefill[0], graphs_decode[0], graph_verify
            )
            export_mlir(
                driver_prefill,
                driver_decode,
                config,
                output_dir,
                driver_verify=driver_verify,
            )
        if qwen4:
            mtp_abi = None
            if mtp_graphs is not None:
                mtp_abi = export_mtp_graphs(
                    mtp_graphs,
                    graphs_prefill[0],
                    mtp_head,
                    config,
                    model.config,
                    output_dir,
                )
            write_qwen4_abi(
                graphs_prefill[0],
                graphs_decode[0],
                model,
                config,
                output_dir,
                graph_verify=graph_verify,
                mtp_abi=mtp_abi,
            )
    else:
        print("[import] Skipped whole-graph MLIR export.", file=sys.stderr)

    if qwen4:
        write_qwen4_vocab(config, output_dir)

    # 8. Export weights.
    if direct_weight_export:
        with timed_import_step("export_weights_direct"):
            actual_sizes = export_plain_weights_direct(
                original_params, config, output_dir
            )
            if decode_pack.get("enabled"):
                # The same parameters again, now with every matmul weight in
                # panel layout -- decode reads this file, prefill the plain one.
                # graphs_decode[0]._params_ref is decode's own list, which
                # pack_decode_matmul_weights rebound in step 3b; prefill's is a
                # separate list and still holds the plain tensors.
                export_plain_weights_direct(
                    graphs_decode[0]._params_ref,
                    config,
                    output_dir,
                    file_key="decode_file",
                )
            update_config(config, actual_sizes, output_dir)
            write_weights_manifest(config, output_dir)
    elif weight_buckets:
        with timed_import_step("export_weights"):
            actual_sizes = export_weights(weight_buckets, config, output_dir)
            update_config(config, actual_sizes, output_dir)
            write_weights_manifest(config, output_dir)
    elif reused_weights:
        print("[import] Reused existing weight data.", file=sys.stderr)
    else:
        print("[import] Skipped weight export.", file=sys.stderr)

    print("[import] Import complete.", file=sys.stderr)


def import_qwen3_vl_model(
    config: dict,
    output_dir: str,
    export_template_partitioned: bool = False,
) -> None:
    """Dispatch Qwen3-VL's multimodal importer through the shared entry."""
    model_path = os.environ.get("QWEN3_VL_MODEL_PATH")
    if not model_path:
        raise RuntimeError(
            "QWEN3_VL_MODEL_PATH is required for model_family=qwen3_vl"
        )

    os.environ["QWEN3_VL_OUT_DIR"] = os.path.join(output_dir, "artifacts")
    os.environ["QWEN3_VL_PKG"] = output_dir

    script = os.path.join(
        _REPO_ROOT, "models", "qwen3_vl", "codegen", "qwen3_vl_codegen.py"
    )
    spec = importlib.util.spec_from_file_location(
        "buddy_qwen3_vl_codegen", script
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load Qwen3-VL importer: {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class ImportArgs:
        no_import = False
        seq_len = int(config.get("max_seq_len", 160))
        experimental_template_partitioned = export_template_partitioned

    module.cmd_import_vision(ImportArgs())
    module.cmd_import_decoder_rt(ImportArgs())


def main():
    parser = argparse.ArgumentParser(
        description="Unified model import: PyTorch → MLIR + weight data."
    )
    parser.add_argument(
        "--config", required=True, help="Full model config JSON"
    )
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument(
        "--experimental-layer-partitioned",
        action="store_true",
        help="Also export per-layer MLIR under output-dir/layer_partitioned.",
    )
    parser.add_argument(
        "--experimental-template-partitioned",
        action="store_true",
        help=(
            "Export unique prefill/decode Region templates and complete "
            "static forwards under output-dir/layer_partitioned."
        ),
    )
    parser.add_argument(
        "--layer-partition-debug-wrappers",
        action="store_true",
        help=(
            "With --experimental-layer-partitioned, also export per-partition "
            "forward_* debug wrapper MLIR files."
        ),
    )
    parser.add_argument(
        "--skip-full-mlir",
        action="store_true",
        help=(
            "Skip standard whole-graph forward/subgraph MLIR export. This is "
            "intended for partitioned runtime builds that only need "
            "layer_partitioned/*.mlir plus weights."
        ),
    )
    parser.add_argument(
        "--skip-weights",
        action="store_true",
        help="Skip weight data export for compile-time MLIR experiments.",
    )
    parser.add_argument(
        "--reuse-existing-weights",
        action="store_true",
        help=(
            "If output-dir already contains matching weight files and a "
            "matching .buddy_weights_manifest.json, skip weight extraction and "
            "export."
        ),
    )
    parser.add_argument(
        "--no-direct-plain-weight-export",
        action="store_true",
        help=(
            "For non-quantized weights, use the legacy concatenate-then-write "
            "path instead of direct memmap export."
        ),
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)

    try:
        if config.get("model_family") == "qwen3_vl":
            import_qwen3_vl_model(
                config,
                args.output_dir,
                export_template_partitioned=(
                    args.experimental_template_partitioned
                ),
            )
        else:
            import_model(
                config,
                args.output_dir,
                export_layer_partitioned=args.experimental_layer_partitioned,
                export_template_partitioned=(
                    args.experimental_template_partitioned
                ),
                export_layer_partition_debug_wrappers=(
                    args.layer_partition_debug_wrappers
                ),
                export_full_mlir=not args.skip_full_mlir,
                direct_plain_weight_export=not args.no_direct_plain_weight_export,
                reuse_existing_weights=args.reuse_existing_weights,
                skip_weights=args.skip_weights,
            )
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

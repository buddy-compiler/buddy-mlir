# ===- import_whisper.py -------------------------------------------------------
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
# AOT importer for the Whisper model used by models/whisper (buddy-cli / .rax).
#
# Split models emit a forward/subgraph pair per stage and a single arg0.data.
# The single-graph variant produces three artifacts in --output-dir:
#   forward.mlir    main graph (calls into subgraph0)
#   subgraph0.mlir  lowered top-level IR for the compute subgraph
#   arg0.data       concatenated model parameters (f32 or f16 from the spec)
#
# The model is resolved in this order:
#   1. $WHISPER_MODEL_PATH        (local HF snapshot, set by CMake)
#   2. --spec base.json hf_model_path
#   3. "openai/whisper-base"      (downloaded on demand)
#
# ===---------------------------------------------------------------------------

import argparse
import json
import os

import numpy
import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph import (
    Graph,
    GraphDriver,
    NodeType,
    PlaceholderOp,
    TemplatePartitionedGraphDriver,
    build_transformer_partition_plan,
)
from buddy.compiler.graph.transform import simply_fuse
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions as inductor_decomp
from transformers import WhisperForConditionalGeneration

# Parse command-line arguments.
parser = argparse.ArgumentParser(description="Whisper model AOT importer")
parser.add_argument(
    "--output-dir",
    type=str,
    default="./",
    help="Directory to save output files.",
)
parser.add_argument(
    "--spec",
    type=str,
    default=None,
    help="Path to the variant spec JSON (for hf_model_path fallback).",
)
parser.add_argument(
    "--experimental-template-partitioned",
    action="store_true",
    help="Export template-partitioned MLIR for internal build integration.",
)
parser.add_argument("--split-encoder-decoder", action="store_true")
args = parser.parse_args()

output_dir = args.output_dir
os.makedirs(output_dir, exist_ok=True)

# Resolve the Whisper model path and selected precision.
spec = {}
if args.spec:
    with open(args.spec) as f:
        spec = json.load(f)
precision = spec.get("precision", "f32")
if precision not in ("f32", "f16"):
    raise ValueError(f"Unsupported Whisper precision: {precision}")
max_token_len = spec.get("max_token_len", 448)
if not isinstance(max_token_len, int) or not 2 <= max_token_len <= 448:
    raise ValueError(
        "Whisper max_token_len must be an integer between 2 and 448"
    )
model_path = os.environ.get("WHISPER_MODEL_PATH") or spec.get("hf_model_path")
if not model_path:
    model_path = "openai/whisper-base"

print(f"[import_whisper] Loading model from: {model_path}")


def decompose_conv1d(
    x,
    weight,
    bias,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
):
    if x.ndim != 3 or transposed or not padding[0]:
        return NotImplemented
    x = torch.nn.functional.pad(x, (padding[0], padding[0]))
    return torch.ops.aten.convolution.default(
        x, weight, bias, stride, [0], dilation, False, output_padding, groups
    )


# Use the typed constant_pad_nd lowering for Whisper's FP16 convolutions.
decompositions = dict(inductor_decomp)
if precision == "f16":
    decompositions[torch.ops.aten.convolution.default] = decompose_conv1d


# Initialize the model from the specified model path.
model = WhisperForConditionalGeneration.from_pretrained(model_path)
model.config.use_cache = False

# Dynamo tracing otherwise inserts a packed-sequence mask for this
# single-sequence decoder and changes the exported attention graph.
try:
    import transformers.masking_utils as _mu

    _mu.find_packed_sequence_indices = lambda *a, **k: None
except (
    Exception
) as _e:  # pragma: no cover - older transformers without this util
    print(f"[import_whisper] packed-sequence patch skipped: {_e}")

if args.split_encoder_decoder or spec.get("encoder_cache", False):
    if precision != "f16":
        raise ValueError("Split Whisper encoder/decoder requires FP16")
    from transformers.cache_utils import EncoderDecoderCache, StaticCache
    from transformers.modeling_outputs import BaseModelOutput

    kv_cache = bool(spec.get("kv_cache", False))
    if kv_cache and not spec.get("last_logits_only", False):
        raise ValueError("Whisper KV cache requires last_logits_only")

    model = model.half()

    class EncoderCore(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_features):
            hidden = self.inner.model.encoder(
                input_features.half()
            ).last_hidden_state
            return hidden.float()

    class DecoderCore(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, encoder_hidden_state, decoder_input_ids):
            result = self.inner(
                encoder_outputs=BaseModelOutput(
                    last_hidden_state=encoder_hidden_state.half()
                ),
                decoder_input_ids=decoder_input_ids,
            )
            return result.logits.float()

    class KvDecoderCore(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(
            self, encoder_hidden_state, decoder_input_ids, past_key_values
        ):
            result = self.inner(
                encoder_outputs=BaseModelOutput(
                    last_hidden_state=encoder_hidden_state.half()
                ),
                decoder_input_ids=decoder_input_ids,
                past_key_values=past_key_values,
                use_cache=True,
            )
            return result.logits.float()

    def make_kv_cache():
        self_cache = StaticCache(model.config, max_token_len)
        cross_cache = StaticCache(model.config, 1500)
        for cache in (self_cache, cross_cache):
            cache.early_initialization(
                1, 8, 64, torch.float16, torch.device("cpu")
            )
            # Each layer's position (cumulative_length) is a graph input and
            # output: [1] as in transformers < 5.26, which made it a scalar,
            # so that the graphs keep the ABI of the runtime.
            for layer in cache.layers:
                n = getattr(layer, "cumulative_length", None)
                if isinstance(n, torch.Tensor) and n.dim() == 0:
                    layer.cumulative_length = n.reshape(1)
        return EncoderDecoderCache(self_cache, cross_cache)

    def share_decoder_layout(graph, params, init_layout):
        # GraphDriver packs placeholders in order. Keep init-only slots in
        # the wrapper without adding them to the step computation. Match by
        # tensor identity across traces of the same model, never by value.
        nodes = dict(zip(params, graph.params, strict=True))
        if len(nodes) != len(params) or not nodes.keys() <= init_layout.keys():
            raise ValueError(
                "KV step weights must be a subset of KV init weights"
            )
        shared = Graph(graph._ops_registry, graph._func_name)
        for index, (param, meta) in enumerate(init_layout.items()):
            node = nodes.get(param)
            if node is None:
                node = PlaceholderOp()
                node.name = f"unused_init_weight_{index}"
                node.tensor_meta = meta
            shared.add_node(node, NodeType.FakeNode)
        for node in graph.inputs:
            shared.add_node(node, NodeType.InputNode)
        for node in graph.body:
            if not isinstance(node, PlaceholderOp):
                shared.add_node(node)
        return shared

    def export_stage(stage, module, inputs, init_layout=None):
        compiler = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        with torch.no_grad():
            graphs = compiler.importer(module, **inputs)
        assert len(graphs) == 1
        graph = graphs[0]
        params = compiler.imported_params[graph]
        if init_layout is not None:
            graph = share_decoder_layout(graph, params, init_layout)
        graph.fuse_ops([simply_fuse])
        driver = GraphDriver(graph)
        driver.subgraphs[0].lower_to_top_level_ir()
        compute = str(driver.subgraphs[0]._imported_module).replace(
            "@subgraph0", f"@subgraph_{stage}"
        )
        forward = (
            str(driver.construct_main_graph(True))
            .replace("@subgraph0", f"@subgraph_{stage}")
            .replace("@forward(", f"@forward_{stage}(")
        )
        with open(os.path.join(output_dir, f"{stage}_subgraph.mlir"), "w") as f:
            f.write(compute)
        with open(os.path.join(output_dir, f"{stage}_forward.mlir"), "w") as f:
            f.write(forward)
        return params, graph.params_shapes

    encoder_params, _ = export_stage(
        "encoder",
        EncoderCore(model),
        {"input_features": torch.zeros((1, 80, 3000), dtype=torch.float32)},
    )
    if kv_cache:
        kv_core = KvDecoderCore(model)
        kv_inputs = {
            "encoder_hidden_state": torch.zeros(
                (1, 1500, 512), dtype=torch.float32
            ),
            "decoder_input_ids": torch.full((1, 1), 50258, dtype=torch.long),
        }
        init_cache = make_kv_cache()
        decoder_params, init_shapes = export_stage(
            "kv_init", kv_core, {**kv_inputs, "past_key_values": init_cache}
        )
        step_cache = make_kv_cache()
        with torch.no_grad():
            kv_core(
                kv_inputs["encoder_hidden_state"],
                kv_inputs["decoder_input_ids"],
                step_cache,
            )
        init_layout = None
        if spec.get("shared_decoder_weights", False):
            init_layout = dict(zip(decoder_params, init_shapes, strict=True))
            if len(init_layout) != len(decoder_params):
                raise ValueError("Duplicate KV init weight")
        step_params, _ = export_stage(
            "kv_step",
            kv_core,
            {**kv_inputs, "past_key_values": step_cache},
            init_layout,
        )
    else:
        decoder_inputs = {
            "encoder_hidden_state": torch.zeros(
                (1, 1500, 512), dtype=torch.float32
            ),
            "decoder_input_ids": torch.zeros(
                (1, max_token_len), dtype=torch.long
            ),
        }
        decoder_params, _ = export_stage(
            "decoder", DecoderCore(model), decoder_inputs
        )

    def write_params(weights, params):
        for param in params:
            if param.dtype != torch.float16:
                raise ValueError("Split Whisper weights must be FP16")
            param.detach().numpy().tofile(weights)

    with open(os.path.join(output_dir, "arg0.data"), "wb") as weights:
        write_params(weights, encoder_params)
        if weights.tell() != spec["encoder_params_size"] * 2:
            raise ValueError(
                "Split Whisper encoder parameters do not match spec"
            )
        decoder_start = weights.tell()
        write_params(weights, decoder_params)
        if kv_cache:
            if (
                weights.tell() - decoder_start
                != spec["decoder_init_params_size"] * 2
            ):
                raise ValueError("Whisper KV init parameters do not match spec")
            if init_layout is None:
                write_params(weights, step_params)
        if weights.tell() != spec["params_size"] * 2:
            raise ValueError(
                "Split Whisper parameters do not match params_size"
            )
    print("[import_whisper] Wrote split encoder and decoder graphs")
    raise SystemExit(0)

if precision == "f16":
    # Keep the runtime's audio and logits descriptors in f32. Only the model
    # weights and internal activations use f16, so the existing ASR API works
    # for both precisions.
    class WhisperF16Core(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner.half()

        def forward(self, input_features, decoder_input_ids):
            result = self.inner(
                input_features=input_features.half(),
                decoder_input_ids=decoder_input_ids,
            )
            return (
                result.encoder_last_hidden_state.float(),
                result.logits.float(),
            )

    model = WhisperF16Core(model)

# Generate placeholder for inputs.
input_features = torch.zeros(size=(1, 80, 3000), dtype=torch.float32)
decoder_input_ids = torch.zeros(size=(1, max_token_len), dtype=torch.long)
inputs = {
    "input_features": input_features,
    "decoder_input_ids": decoder_input_ids,
}

# Initialize Dynamo Compiler with specific configurations as an importer.
dynamo_compiler = DynamoCompiler(
    primary_registry=tosa.ops_registry,
    aot_autograd_decomposition=decompositions,
)

# Import the model into MLIR module and parameters.
with torch.no_grad():
    graphs = dynamo_compiler.importer(model, **inputs)

assert len(graphs) == 1
graph = graphs[0]
params = dynamo_compiler.imported_params[graph]
pattern_list = [simply_fuse]
graph.fuse_ops(pattern_list)

if args.experimental_template_partitioned:
    mlir_dir = os.path.join(output_dir, "layer_partitioned")
    os.makedirs(mlir_dir, exist_ok=True)
    partition_dir = os.path.join(output_dir, "layer_partitioned")
    os.makedirs(partition_dir, exist_ok=True)

    for filename in os.listdir(mlir_dir):
        if filename.startswith("subgraph0_forward_") and filename.endswith(
            ".mlir"
        ):
            os.remove(os.path.join(mlir_dir, filename))

    plan = build_transformer_partition_plan(graph)
    driver = TemplatePartitionedGraphDriver(graph, plan)
    subgraphs = driver.build_template_subgraphs()
    if len(subgraphs) != len(plan.templates):
        raise ValueError(
            "Whisper template count does not match materialized subgraph count: "
            f"templates={len(plan.templates)}, subgraphs={len(subgraphs)}"
        )

    template_files = []
    for unit, subgraph in zip(plan.templates, subgraphs, strict=True):
        subgraph.lower_to_top_level_ir()
        filename = f"{driver.template_symbol(unit.template_id)}.mlir"
        with open(os.path.join(partition_dir, filename), "w") as module_file:
            print(subgraph._imported_module, file=module_file)
        template_files.append(filename)

    with open(os.path.join(partition_dir, "forward.mlir"), "w") as module_file:
        print(
            driver.construct_template_combined_main_graph(True),
            file=module_file,
        )

    manifest = {
        "template_materialization": True,
        "graphs": [
            {
                "name": "forward",
                "component": "model",
                "forward": "forward.mlir",
                "templates": template_files,
            }
        ],
    }
    with open(
        os.path.join(partition_dir, "partition_manifest.json"),
        "w",
    ) as manifest_file:
        json.dump(manifest, manifest_file, indent=2)
        manifest_file.write("\n")
else:
    driver = GraphDriver(graph)
    driver.subgraphs[0].lower_to_top_level_ir()
    with open(os.path.join(output_dir, "subgraph0.mlir"), "w") as module_file:
        print(driver.subgraphs[0]._imported_module, file=module_file)
    with open(os.path.join(output_dir, "forward.mlir"), "w") as module_file:
        print(driver.construct_main_graph(True), file=module_file)

all_param = numpy.concatenate(
    [param.detach().numpy().reshape([-1]) for param in params]
)
all_param.tofile(os.path.join(output_dir, "arg0.data"))
if args.experimental_template_partitioned:
    print(
        "[import_whisper] Wrote layer_partitioned MLIR and "
        f"arg0.data → {output_dir}"
    )
else:
    print(
        "[import_whisper] Wrote forward.mlir, subgraph0.mlir, "
        f"arg0.data → {output_dir}"
    )

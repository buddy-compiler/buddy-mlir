#!/usr/bin/env python3
# ===- import_qwen3.py ---------------------------------------------------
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
# This is the test of Qwen3-0.6B model.
#
# ===---------------------------------------------------------------------------

import argparse
import json
import os

import numpy
import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph import (
    TemplatePartitionedGraphDriver,
    build_transformer_partition_plan,
)
from buddy.compiler.graph.operation import *  # noqa: F403
from buddy.compiler.graph.transform import (
    apply_classic_fusion,
    eliminate_matmul_transpose_reshape,
    eliminate_transpose,
    flash_attention_prefill,
    gqa_attention_fusion,
    simply_fuse,
)
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions as inductor_decomp
from transformers import (
    AutoModelForCausalLM,
    StaticCache,
)

# Add argument parser to allow custom output directory.
parser = argparse.ArgumentParser(description="Qwen3-0.6B Model AOT Importer")
parser.add_argument(
    "--output-dir",
    type=str,
    default="./",
    help="Directory to save output files.",
)
parser.add_argument(
    "--precision",
    type=str,
    default="f32",
    choices=["f32"],
    help="Precision mode for generated MLIR and input data. Choose from 'f32'.",
)
args = parser.parse_args()

# Ensure the output directory exists.
output_dir = args.output_dir
os.makedirs(output_dir, exist_ok=True)

# Retrieve the Qwen3-0.6B model path from environment variables.
model_path = os.environ.get("QWEN3_0_6B_MODEL_PATH") or os.environ.get(
    "QWEN3-0.6B_MODEL_PATH"
)
if model_path is None:
    model_path = "Qwen/Qwen3-0.6B"

# Initialize the model from the specified model path.
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype=torch.float32,
).eval()
model.config.use_cache = False

# Initialize Dynamo Compiler with specific configurations as an importer.

dynamo_compiler_prefill = DynamoCompiler(
    primary_registry=tosa.ops_registry,
    aot_autograd_decomposition=inductor_decomp,
    func_name="forward_prefill",
)

dynamo_compiler_decode = DynamoCompiler(
    primary_registry=tosa.ops_registry,
    aot_autograd_decomposition=inductor_decomp,
    func_name="forward_decode",
)

# Import the model into MLIR module and parameters.
with torch.no_grad():
    past_key_values_prefill = StaticCache(
        config=model.config, max_cache_len=1024
    )
    past_key_values_decode = StaticCache(
        config=model.config, max_cache_len=1024
    )

    data_prefill = {
        "input_ids": torch.zeros((1, 1024), dtype=torch.int64),
    }
    data_decode = {
        "input_ids": torch.zeros((1, 1), dtype=torch.int64),
    }

    cache_position = torch.tensor([200], dtype=torch.int64)

    graphs_prefill = dynamo_compiler_prefill.importer(
        model,
        input_ids=data_prefill["input_ids"],
        use_cache=True,
        cache_implementation="static",
    )
    # Initialize past_key_values once during the first forward call
    model(
        input_ids=data_decode["input_ids"],
        past_key_values=past_key_values_decode,
        use_cache=True,
        cache_implementation="static",
    )

    graphs_decode = dynamo_compiler_decode.importer(
        model,
        input_ids=data_decode["input_ids"],
        use_cache=True,
        cache_position=cache_position,
        past_key_values=past_key_values_decode,
        cache_implementation="static",
    )

assert len(graphs_prefill) == 1
assert len(graphs_decode) == 1
graph_prefill = graphs_prefill[0]
graph_decode = graphs_decode[0]

params = dynamo_compiler_prefill.imported_params[graph_prefill]
# Enable verbose mode for debugging eliminate_matmul_transpose_reshape
graphs_prefill[0].perform(
    [eliminate_transpose, eliminate_matmul_transpose_reshape]
)
graphs_decode[0].perform(
    [eliminate_transpose, eliminate_matmul_transpose_reshape]
)
pattern_list_prefill = [
    simply_fuse,
    apply_classic_fusion,
    flash_attention_prefill,
]
pattern_list_decode = [
    simply_fuse,
    apply_classic_fusion,
    gqa_attention_fusion,
]

graphs_prefill[0].fuse_ops(pattern_list_prefill)
graphs_decode[0].fuse_ops(pattern_list_decode)

partition_dir = os.path.join(output_dir, "layer_partitioned")
os.makedirs(partition_dir, exist_ok=True)
for filename in os.listdir(partition_dir):
    if (
        filename.endswith((".mlir", ".o"))
        or filename == "partition_manifest.json"
    ):
        os.remove(os.path.join(partition_dir, filename))


def export_template_partitioned(graph):
    plan = build_transformer_partition_plan(graph)
    if len(plan.templates) != 3:
        raise ValueError(
            f"{graph._func_name}: expected 3 templates (prelude, layer, "
            f"epilogue), got {len(plan.templates)}; update QWEN3_TEMPLATE_IDS "
            "in examples/BuddyQwen3/CMakeLists.txt"
        )
    driver = TemplatePartitionedGraphDriver(graph, plan)
    subgraphs = driver.build_template_subgraphs()
    if len(subgraphs) != len(plan.templates):
        raise ValueError(
            "template count does not match materialized subgraph count: "
            f"templates={len(plan.templates)}, subgraphs={len(subgraphs)}"
        )

    template_files = []
    for unit, subgraph in zip(plan.templates, subgraphs, strict=True):
        subgraph.lower_to_top_level_ir()
        name = f"{driver.template_symbol(unit.template_id)}.mlir"
        with open(os.path.join(partition_dir, name), "w") as module_file:
            print(subgraph._imported_module, file=module_file)
        template_files.append(name)

    forward_name = f"{graph._func_name}.mlir"
    # The default output order follows producer op order, matching the ABI of
    # the original GraphDriver output (PrefillReturns/DecodeReturns).
    with open(os.path.join(partition_dir, forward_name), "w") as module_file:
        print(
            driver.construct_template_combined_main_graph(True),
            file=module_file,
        )

    return {
        "templates": template_files,
        "regions": len(plan.partition_sequence),
        "forward": forward_name,
    }


prefill_manifest = export_template_partitioned(graph_prefill)
decode_manifest = export_template_partitioned(graph_decode)

all_param = numpy.concatenate(
    [param.detach().numpy().reshape([-1]) for param in params]
)
all_param.tofile(os.path.join(output_dir, "arg0_0_6b.data"))

with open(
    os.path.join(partition_dir, "partition_manifest.json"), "w"
) as manifest_file:
    json.dump(
        {
            "template_materialization": True,
            "prefill": prefill_manifest,
            "decode": decode_manifest,
        },
        manifest_file,
        indent=2,
    )
    manifest_file.write("\n")

#!/usr/bin/env python3
# ===- import_bge_reranker.py - BGE reranker AOT importer -----------------------------===//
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
import json
import os
import sys
import tempfile

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph import GraphDriver
from buddy.compiler.graph.transform import (
    eliminate_transpose,
    pack_prefill_matmul_weights,
    simply_fuse,
)
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions as inductor_decomp
from transformers import AutoModelForSequenceClassification


class Reranker(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.fp16 = model.dtype == torch.float16

    def forward(self, input_ids, attention_mask):
        # Supply the additive mask directly so tracing does not depend on
        # Transformers' dynamic mask factory.
        # Querying model.dtype while tracing reads a parameter and changes
        # the order of the flat weight file. Preserve the FP32 export ABI.
        if self.fp16:
            bias = (
                1.0 - attention_mask[:, None, None, :].to(self.model.dtype)
            ) * torch.finfo(self.model.dtype).min
        else:
            bias = (
                1.0 - attention_mask[:, None, None, :].float()
            ) * torch.finfo(torch.float32).min
        out = self.model(
            input_ids=input_ids,
            attention_mask=bias,
            token_type_ids=torch.zeros_like(input_ids),
        )
        return out.logits.float()


def import_bge_reranker(spec: dict, output_dir: str) -> None:
    model_path = (
        os.environ.get("BUDDY_LOCAL_MODEL_PATH")
        or os.environ.get("BGE_RERANKER_MODEL_PATH")
        or spec["hf_model_path"]
    )
    max_seq_len = int(spec.get("max_seq_len", 512))
    batch = int(spec.get("batch_size", 1))
    if batch < 1 or max_seq_len < 4:
        raise ValueError(
            "batch_size must be positive and max_seq_len at least four"
        )
    os.makedirs(output_dir, exist_ok=True)

    print(f"[import_bge_reranker] Loading model from: {model_path}")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, attn_implementation="eager"
    )
    dtype = torch.float16 if spec["variant"] == "f16" else torch.float32
    model.to(dtype=dtype).eval()
    model.config.use_cache = False
    if (
        max_seq_len
        > model.config.max_position_embeddings - model.config.pad_token_id - 1
    ):
        raise ValueError("max_seq_len exceeds the learned position embeddings")
    if model.config.num_labels != 1:
        raise ValueError("Expected a single relevance score per pair")
    wrapped = Reranker(model).eval()

    input_ids = torch.zeros((batch, max_seq_len), dtype=torch.long)
    attention_mask = torch.ones((batch, max_seq_len), dtype=torch.long)

    dynamo_compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=inductor_decomp,
    )

    with torch.no_grad():
        graphs = dynamo_compiler.importer(
            wrapped, input_ids=input_ids, attention_mask=attention_mask
        )

    if len(graphs) != 1:
        raise RuntimeError(f"expected one graph, got {len(graphs)}")

    graph = graphs[0]
    params = dynamo_compiler.imported_params[graph]
    if spec.get("pretranspose_weights", False):
        eliminate_transpose(graph)
        print(f"Pretransposed {len(graph._transposed_params)} weights")
    if spec.get("prepack_ime_weights"):
        from gen_config import derive_encoder_optimizations

        prefill = derive_encoder_optimizations(spec)
        packed = pack_prefill_matmul_weights(graph, prefill["ime_widths"])
        if (
            len(packed) != 6 * model.config.num_hidden_layers
            or model.config.num_hidden_layers != spec["num_hidden_layers"]
        ):
            raise ValueError(
                "Expected six packed projections per encoder layer"
            )
        params = graph._params_ref
    graph.fuse_ops([simply_fuse])
    driver = GraphDriver(graph)
    driver.subgraphs[0].lower_to_top_level_ir()

    with open(os.path.join(output_dir, "subgraph0.mlir"), "w") as f:
        print(driver.subgraphs[0]._imported_module, file=f)
    with open(os.path.join(output_dir, "forward.mlir"), "w") as f:
        print(driver.construct_main_graph(True), file=f)

    if sum(param.numel() for param in params) != int(spec["params_size"]):
        raise ValueError("Exported parameter count differs from the manifest")
    with tempfile.TemporaryDirectory(dir=output_dir) as staging:
        staged_weights = os.path.join(staging, "arg0.data")
        with open(staged_weights, "wb") as weights:
            for param in params:
                if param.dtype != dtype:
                    raise ValueError(f"Unexpected weight type {param.dtype}")
                data = param.detach()
                data.contiguous().numpy().tofile(weights)
        os.replace(staged_weights, os.path.join(output_dir, "arg0.data"))
    print(
        "[import_bge_reranker] Wrote forward.mlir, subgraph0.mlir, arg0.data "
        f"to {output_dir}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="BGE reranker importer")
    parser.add_argument("--spec", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    with open(args.spec) as f:
        spec = json.load(f)

    import_bge_reranker(spec, args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

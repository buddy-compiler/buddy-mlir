#!/usr/bin/env python3
# ===- gen_colbertv2_manifest.py - ColBERTv2 RHAL -----------------------------===//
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
import math
from pathlib import Path


def manifest(spec, args):
    size = spec["params_size"]
    q, d, dim = spec["query_maxlen"], spec["doc_maxlen"], spec["dim"]
    dtype = spec["variant"]
    layout = json.loads(args.import_abi.read_text())["layout"]
    expected = {"f16": "torch.float16", "f32": "torch.float32"}[dtype]
    if sum(math.prod(shape) for _, shape, _ in layout) != size or any(
        ty != expected for _, _, ty in layout
    ):
        raise ValueError(
            "Imported parameter layout does not match the manifest"
        )
    attrs = {
        "version": args.version,
        "model_name": spec["model_id"],
        "vocab_uri": "file:colbert_tokenizer.json",
        "runner_library": "file:" + args.runner_library,
        "weight_type": dtype,
        "params_size": size,
        "query_maxlen": q,
        "doc_maxlen": d,
        "dim": dim,
    }
    lines = [
        "rhal.module @colbertv2 attributes {",
        ",\n".join(f'  {k} = "{v}"' for k, v in attrs.items()),
        "} {",
    ]
    lines.append(
        f'  rhal.constant @params {{id = 1 : i32, storage = "external", type = tensor<{size}x{dtype}>, uri = "file:arg0.data"}}'
    )
    for i, uri in enumerate(
        ["file:colbertv2_model.so", *args.dep_shared_lib], 1
    ):
        symbol = "model_kernels" if i == 1 else f"runtime_dep_{i - 1}"
        lines.append(
            f'  rhal.codeobj @{symbol} {{id = {i} : i32, kind = "host_shared_lib", backend = "cpu", uri = "{uri}"}}'
        )

    def buffer(name, shape):
        lines.append(
            f'  rhal.buffer @{name} {{space = "host", type = tensor<{shape}>}}'
        )

    def function(name, inputs, output):
        lines.append(
            f'  rhal.func @{name} {{inputs = {json.dumps(inputs)}, outputs = ["{output}"], dispatch = "model_kernels", args = {json.dumps(inputs + [output])}}}'
        )

    for name, n in [("query", q), ("document", d)]:
        inputs = [f"{name}_{suffix}" for suffix in ("ids", "bias", "valid")]
        output = f"{name}_embeddings"
        buffer(inputs[0], f"1x{n}xi64")
        buffer(inputs[1], f"1x1x1x{n}xf32")
        buffer(inputs[2], f"1x{n}x1xf32")
        buffer(output, f"1x{n}x{dim}xf32")
        function(name, inputs, output)
    buffer("penalty", f"1x1x{d}xf32")
    buffer("score", "1xf32")
    function(
        "maxsim",
        ["document_embeddings", "query_embeddings", "penalty"],
        "score",
    )
    return "\n".join(lines + ["}", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--import-abi", type=Path, required=True)
    parser.add_argument("--runner-library", required=True)
    parser.add_argument("--version", default="0.1.0")
    parser.add_argument("--dep-shared-lib", action="append", default=[])
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(manifest(json.loads(args.spec.read_text()), args))

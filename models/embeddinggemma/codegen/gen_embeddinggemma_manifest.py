#!/usr/bin/env python3
# ===- gen_embeddinggemma_manifest.py - RHAL manifest for embeddinggemma -===//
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
# Usage:
#   python gen_embeddinggemma_manifest.py --spec specs/f32.json -o embeddinggemma.mlir
#
# The buffer/function layout mirrors the AOT forward ABI produced by
# codegen/import_embeddinggemma.py:
#   forward(weights: memref<param_count x f32>,
#           input_ids: memref<batch_size x max_seq_len x i64>,
#           attention_mask: memref<batch_size x max_seq_len x i64>)
#     -> (embedding: memref<batch_size x hidden_size x f32>)
#
# ===----------------------------------------------------------------------===//

import argparse
import json
import os
import sys

# arg0.data ends with one four-byte layout tag outside the forward memref.
WEIGHT_LAYOUTS = {
    "f32": ("f32_v2", b"EGF2"),
    "fp16_comp3": ("fp16_comp3_v2", b"EGH2"),
}


def normalize_uri(raw: str) -> str:
    s = raw.strip()
    if ":" in s:
        return s
    return f"file:{s}"


def spec_shape(spec: dict) -> tuple[int, int, int, int]:
    batch_size = spec.get("batch_size", 1)
    max_seq_len = spec.get("max_seq_len")
    hidden_size = spec.get("hidden_size")
    params_size = spec.get("params_size")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(max_seq_len) is not int or max_seq_len < 2:
        raise ValueError("max_seq_len must be an integer of at least 2")
    if type(hidden_size) is not int or hidden_size != 768:
        raise ValueError("EmbeddingGemma requires hidden_size=768")
    if type(params_size) is not int or params_size < 1:
        raise ValueError("params_size must be a positive integer")
    if spec.get("variant") == "fp16_comp3" and batch_size * max_seq_len % 8:
        raise ValueError(
            "Linear IME requires batch_size * max_seq_len divisible by 8"
        )
    return batch_size, max_seq_len, hidden_size, params_size


def gen_manifest(
    spec: dict,
    runner_library: str,
    dep_shared_libs: list[str] | None = None,
    version: str = "0.1.0",
) -> str:
    model_family = spec["model_family"]
    variant = spec.get("variant", "f32")
    if variant not in WEIGHT_LAYOUTS:
        raise ValueError(f"Unsupported EmbeddingGemma variant: {variant}")
    weight_layout, _ = WEIGHT_LAYOUTS[variant]
    model_id = spec.get("model_id", f"{model_family}_{variant}")
    batch_size, max_seq_len, hidden_size, params_size = spec_shape(spec)
    weight_slots = params_size + 1
    max_position_embeddings = int(spec.get("max_position_embeddings", 2048))
    so_name = "embeddinggemma_model.so"
    weight_file = "arg0.data"
    tokenizer_file = "tokenizer.json"
    for key, name in (
        ("so_name", so_name),
        ("weight_file", weight_file),
        ("tokenizer_file", tokenizer_file),
    ):
        if spec.get(key, name) != name:
            raise ValueError(f"EmbeddingGemma requires {key}={name}")

    lines = []
    p = lines.append
    p(f"rhal.module @{model_family} attributes {{")
    p(f'    version = "{version}",')
    p(f'    model_name = "{model_id}",')
    p(f'    params_size = "{weight_slots}",')
    p(f'    weight_layout = "{weight_layout}",')
    p(f'    vocab_uri = "file:{tokenizer_file}",')
    p(f'    max_seq_len = "{max_seq_len}",')
    p(f'    batch_size = "{batch_size}",')
    p(f'    max_position_embeddings = "{max_position_embeddings}",')
    p(f'    hidden_size = "{hidden_size}",')
    p(f'    runner_library = "{normalize_uri(runner_library)}"}} {{')
    p("")
    p('  rhal.constant @params {id = 1 : i32, storage = "external",')
    p(f"                         type = tensor<{weight_slots}xf32>,")
    p(f'                         uri = "file:{weight_file}"}}')
    p("")
    p('  rhal.codeobj @model_kernels {id = 1 : i32, kind = "host_shared_lib",')
    p('                                backend = "cpu",')
    p(f'                                uri = "file:{so_name}"}}')
    for idx, dep in enumerate(dep_shared_libs or [], start=2):
        p(
            f'  rhal.codeobj @runtime_dep_{idx - 1} {{id = {idx} : i32, kind = "host_shared_lib",'
        )
        p('                                backend = "cpu",')
        p(f'                                uri = "{normalize_uri(dep)}"}}')
    p("")
    p(
        f'  rhal.buffer @input_ids {{space = "host", '
        f"type = tensor<{batch_size}x{max_seq_len}xi64>}}"
    )
    p(
        f'  rhal.buffer @attention_mask {{space = "host", '
        f"type = tensor<{batch_size}x{max_seq_len}xi64>}}"
    )
    p(
        f'  rhal.buffer @embedding {{space = "host", '
        f"type = tensor<{batch_size}x{hidden_size}xf32>}}"
    )
    p("")
    p("  rhal.func @forward {")
    p('    inputs   = ["input_ids", "attention_mask"],')
    p('    outputs  = ["embedding"],')
    p('    dispatch = "model_kernels",')
    p('    args     = ["input_ids", "attention_mask", "embedding"]}')
    p("}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate RHAL manifest for the embeddinggemma model."
    )
    parser.add_argument(
        "--spec", required=True, help="Path to the variant spec JSON"
    )
    parser.add_argument(
        "--runner-library",
        default="embeddinggemma_runner.so",
        help="Runner plugin library URI/name for module attrs.",
    )
    parser.add_argument(
        "-o", "--output", default="-", help="Output path (- for stdout)"
    )
    parser.add_argument("--version", default="0.1.0", help="RAX module version")
    parser.add_argument(
        "--dep-shared-lib",
        action="append",
        default=[],
        help="Runtime shared library URI/name (repeatable)",
    )
    args = parser.parse_args()

    with open(args.spec) as f:
        spec = json.load(f)

    text = gen_manifest(
        spec,
        args.runner_library,
        dep_shared_libs=args.dep_shared_lib,
        version=args.version,
    )

    if args.output == "-":
        sys.stdout.write(text)
    else:
        os.makedirs(
            os.path.dirname(os.path.abspath(args.output)), exist_ok=True
        )
        with open(args.output, "w") as f:
            f.write(text)
        print(
            f"[gen_embeddinggemma_manifest] Written: {args.output}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# ===- gen_smolvlm2_manifest.py - SmolVLM2-500M RHAL manifest --------------===//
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
import argparse
import json
from pathlib import Path


def manifest(spec, abi, runner, deps, version):
    dtype = abi["precision"]
    if dtype != spec["precision"] or dtype not in ("f16", "f32"):
        raise ValueError("Inconsistent exported precision")
    vision, text = abi["vision_elements"], abi["shared_text_elements"]
    layers, width = abi["kv_layers"], abi["kv_width"]
    if min(vision, text, layers, width) <= 0:
        raise ValueError("Invalid SmolVLM2 weight or KV dimensions")
    seq, tokens = spec["max_seq_len"], spec["num_image_tokens"]
    short = spec.get("short_seq_len")
    if short != abi.get("short_seq_len") or (
        short is not None and not tokens < short < seq
    ):
        raise ValueError("Inconsistent short context capacity")
    size, hidden = spec["image_size"], spec["hidden_size"]
    vocab = spec["vocab_size"]
    lines = [
        "rhal.module @smolvlm2 attributes {",
        f'  version = "{version}",',
        f'  model_name = "{spec["model_id"]}",',
        '  vocab_uri = "file:tokenizer.json",',
        f'  precision = "{dtype}",',
        f'  vision_elements = "{vision}",',
        f'  shared_text_elements = "{text}",',
        f'  kv_layers = "{layers}",',
        f'  kv_width = "{width}",',
        f'  image_size = "{size}",',
        f'  max_seq_len = "{seq}",',
        *([f'  short_seq_len = "{short}",'] if short is not None else []),
        f'  num_image_tokens = "{tokens}",',
        f'  hidden_size = "{hidden}",',
        f'  vocab_size = "{vocab}",',
        f'  runner_library = "file:{runner}"}} {{',
        '  rhal.constant @params {id = 1 : i32, storage = "external",',
        f'    type = tensor<{vision + text}x{dtype}>, uri = "file:arg0.data"}}',
    ]
    for i, dep in enumerate(["smolvlm2_model.so", *deps], 1):
        name = "model_kernels" if i == 1 else f"runtime_dep_{i - 1}"
        uri = dep if ":" in dep else "file:" + dep
        lines.append(
            f'  rhal.codeobj @{name} {{id = {i} : i32, kind = "host_shared_lib", backend = "cpu", uri = "{uri}"}}'
        )
    buffers = [
        ("pixels", f"1x1x3x{size}x{size}x{dtype}"),
        ("features", f"{tokens}x{hidden}x{dtype}"),
        ("input_ids", f"1x{seq - tokens}xi64"),
        ("logits", f"1x{vocab}x{dtype}"),
        ("position", "1xi64"),
        ("token", "1xi64"),
        ("key_cache", f"{layers * width}x{seq}x{dtype}"),
        ("value_cache", f"{layers * seq}x{width}x{dtype}"),
        ("mask", f"1x{seq}x{dtype}"),
        ("key_delta", f"{layers * width}x1x{dtype}"),
        ("value_delta", f"{layers}x{width}x{dtype}"),
    ]
    if short is not None:
        buffers.extend(
            [
                ("input_ids_short", f"1x{short - tokens}xi64"),
                ("key_cache_short", f"{layers * width}x{short}x{dtype}"),
                ("value_cache_short", f"{layers * short}x{width}x{dtype}"),
                ("mask_short", f"1x{short}x{dtype}"),
            ]
        )
    for name, shape in buffers:
        lines.append(
            f'  rhal.buffer @{name} {{space = "host", type = tensor<{shape}>}}'
        )
    stages = [("vision", ["pixels"], ["features"])]
    for suffix in ("", "_short") if short is not None else ("",):
        caches = ["key_cache" + suffix, "value_cache" + suffix]
        stages.append(
            (
                "text" + suffix,
                ["input_ids" + suffix, "features", "position"],
                ["logits", *caches],
            )
        )
        stages.append(
            (
                "decode" + suffix,
                ["token", "position", *caches, "mask" + suffix],
                ["logits", "key_delta", "value_delta"],
            )
        )
    for name, inputs, outputs in stages:
        lines.extend(
            [
                f"  rhal.func @{name} {{",
                f"    inputs = {json.dumps(inputs)},",
                f"    outputs = {json.dumps(outputs)},",
                '    dispatch = "model_kernels",',
                f"    args = {json.dumps(inputs + outputs)}}}",
            ]
        )
    return "\n".join(lines + ["}", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--version", default="0.1.0")
    parser.add_argument("--import-abi", required=True, type=Path)
    parser.add_argument("--runner-library", required=True)
    parser.add_argument("--dep-shared-lib", action="append", default=[])
    parser.add_argument("-o", "--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        manifest(
            json.loads(args.spec.read_text()),
            json.loads(args.import_abi.read_text()),
            args.runner_library,
            args.dep_shared_lib,
            args.version,
        )
    )

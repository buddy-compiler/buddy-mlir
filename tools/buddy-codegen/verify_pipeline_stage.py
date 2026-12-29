#!/usr/bin/env python3
# ===----------------------------------------------------------------------===//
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
"""Check a pipeline stage's public MLIR ABI and emit its C++ binding constants."""

import argparse
import json
import re
from pathlib import Path


def validate_fp16(config):
    """The stage loader and the manifest share a single, unpacked FP16 ABI."""
    weights = config["weights"]
    if (
        config["architecture"] != "Qwen2ForCausalLM"
        or config["variant"] != "f16"
        or any(
            config["precision"][k] != "f16"
            for k in ("activation_type", "kv_type", "logits_type")
        )
        or any(config["mlir_types"][k] != "f16" for k in ("kv", "logits"))
        or config.get("prefill_chunk")
        or config.get("arena")
        or config.get("separate_output_embedding")
        or config.get("tiered_kv_cache", {}).get("enabled")
        or config.get("decode_pack", {}).get("enabled")
        or len(weights) != 1
        or weights[0]["tag"] != "params"
        or weights[0]["element_type"] != "f16"
        or weights[0]["mlir_type"] != "f16"
        or weights[0].get("decode_file")
    ):
        raise ValueError(
            "stage export needs the plain FP16 Qwen2 configuration"
        )


def validate_stage_config(config):
    """Check shared stage fields before emitting a manifest or a C++ header."""
    validate_fp16(config)
    stage = config["pipeline_stage"]
    shape = config["shape"]
    for key in ("start_layer", "end_layer", "total_layers", "activation_width"):
        if type(stage.get(key)) is not int:
            raise ValueError(f"pipeline_stage.{key} must be an integer")
    start, end = stage["start_layer"], stage["end_layer"]
    if not 0 <= start < end <= stage["total_layers"]:
        raise ValueError("invalid pipeline_stage layer interval")
    count = end - start
    if (
        stage.get("activation_type") != "f16"
        or stage["activation_width"] <= 0
        or shape["num_hidden_layers"] != count
        or shape["kv_layers"] != 2 * count
    ):
        raise ValueError("expected FP16 stage with two KV tensors per layer")
    for key in ("vocab_size", "max_token_len", "head_num", "hidden_size"):
        if type(shape[key]) is not int or shape[key] <= 0:
            raise ValueError(f"invalid stage shape.{key}")
    elements = config["weights"][0]["num_elements"]
    if type(elements) is not int or elements <= 0:
        raise ValueError("invalid stage weight element count")


def check_signature(directory, phase, inputs, outputs):
    name = f"forward_{phase}"
    source = (directory / f"{name}-f16.mlir").read_text()
    matches = re.findall(
        rf"^\s*func\.func @{name}\(([^\n]*)\) -> \(([^\n]*)\)",
        source,
        re.MULTILINE,
    )
    if len(matches) != 1:
        raise ValueError(f"{name} must have exactly one public entry point")
    args, results = matches[0]

    # Match every argument and result. Extracting memrefs alone would
    # silently skip an extra scalar, shifting the following ABI positions.
    def types(field, is_input):
        result = []
        prefix = r"%[\w.$-]+:\s*" if is_input else ""
        for part in field.split(","):
            match = re.fullmatch(prefix + r"memref<([^>]+)>", part.strip())
            if not match:
                raise ValueError(f"{name} unexpected ABI operand: {part}")
            result.append(match.group(1))
        return result

    actual = [types(args, True), types(results, False)]
    if actual != [inputs, outputs]:
        raise ValueError(f"{name} ABI differs from stage config: {actual}")
    print(
        f"{name}: {len(inputs)} inputs, {len(outputs)} results; "
        f"data {inputs[1]} -> {outputs[-1]}"
    )


def verify_stage(config, directory, header=None):
    validate_stage_config(config)
    stage = config["pipeline_stage"]
    start = stage["start_layer"]
    end = stage["end_layer"]
    total = stage["total_layers"]
    count = end - start
    shape = config["shape"]
    width = stage["activation_width"]
    vocab = shape["vocab_size"]
    context = shape["max_token_len"]
    heads = shape["head_num"]
    head_dim = shape["hidden_size"]
    (weights,) = config["weights"]
    elements = weights["num_elements"]
    param = f"{elements}xf16"
    kv = f"1x{heads}x{context}x{head_dim}xf16"
    pos = "1xi64"
    for phase, rows in (("prefill", context), ("decode", 1)):
        data = f"1x{rows}x{width}xf16" if start else f"1x{rows}xi64"
        output = f"1x{rows}x{vocab if end == total else width}xf16"
        cache = (
            [kv, kv] * count if phase == "prefill" else [pos, kv, kv] * count
        )
        inputs = [param, data] + (cache if phase == "decode" else [])
        check_signature(directory, phase, inputs, cache + [output])

    path = directory / weights["file"]
    if path.stat().st_size != elements * 2:
        raise ValueError(
            f"{path}: weight file length differs from the stage config"
        )
    print(
        f"layer range [{start}, {end}); {count * 2} KV tensors; {elements} FP16 weights"
    )

    if header:
        fields = [
            start,
            end,
            total,
            context,
            width,
            vocab,
            config["tokens"]["eos_id"],
        ]
        signature = ", ".join(["PositionRef *, KVRef *, KVRef *"] * count)
        header.write_text(
            "// Generated by verify_pipeline_stage.py.\n"
            "constexpr StageConfig config{"
            + ", ".join(map(str, fields))
            + ", ActivationType::F16};\n"
            f"constexpr size_t weightElements = {elements};\n"
            f"constexpr size_t kvHeads = {heads};\n"
            f"constexpr size_t headDim = {head_dim};\n"
            f"constexpr char weightFile[] = {json.dumps(weights['file'])};\n"
            "#define BUDDY_STAGE_DECODE_ARGS " + signature + "\n"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--header", type=Path)
    args = parser.parse_args()
    config = json.loads((args.stage_dir / "config.json").read_text())
    verify_stage(config, args.stage_dir, args.header)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# ===- gen_paddleocr_manifest.py - RHAL manifest for PaddleOCR-VL -----------===//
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
#   python gen_paddleocr_manifest.py --spec specs/f32.json -o paddleocr.mlir \
#       --runner-library paddleocr_runner.so
#
# The FP16 prefill/decode package also requires --import-abi kv_abi.json.
# Both graphs share the weight layout and static dimensions checked below.
import argparse
import json
import os
import sys

MODEL_FIELDS = (
    "num_hidden_layers",
    "num_key_value_heads",
    "head_dim",
    "hidden_size",
    "vocab_size",
)
ABI_FIELDS = MODEL_FIELDS + (
    "max_seq_len",
    "max_cache_len",
    "params_size",
    "params_f32_size",
    "num_image_patches",
    "num_image_tokens",
    "patch_size",
)


# The synthetic single-forward trace has a fixed image grid and ten text slots.
# Use the same shape contract for the importer and standalone manifest builds.
def synthetic_inputs(spec):
    expected = {
        "max_seq_len": 982,
        "num_image_patches": 3888,
        "num_image_tokens": 972,
        "image_grid_thw": [1, 54, 72],
        "patch_size": 14,
        "image_token_id": 100295,
        "vocab_size": 103424,
    }
    for name, value in expected.items():
        actual = spec.get(name, value)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"Single-forward trace requires {name}={value}")
    return expected


def kv_abi(spec, model_config=None):
    if (
        spec.get("precision") != "f16"
        or spec.get("last_token_only") is not True
    ):
        raise ValueError("KV graphs require f16 and last-token logits")
    dims = {}
    for name in ABI_FIELDS:
        value = spec.get(name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"Expected a positive integer for {name}")
        if model_config is not None and name in MODEL_FIELDS:
            actual = getattr(model_config, name, None)
            if value != actual:
                raise ValueError(
                    f"{name}: spec declares {value}, model has {actual}"
                )
        dims[name] = value
    if dims["max_seq_len"] >= dims["max_cache_len"]:
        raise ValueError("max_cache_len must exceed max_seq_len")
    # The trace bakes in both the patch order and the prompt tensors.
    grid = spec.get("image_grid_thw")
    if (
        not isinstance(grid, list)
        or len(grid) != 3
        or any(type(n) is not int or n <= 0 for n in grid)
        or grid[0] != 1
        or grid[1] * grid[2] != dims["num_image_patches"]
    ):
        raise ValueError("Invalid image_grid_thw for the fixed OCR input")
    dims["image_grid_thw"] = grid
    dims["prompt"] = spec.get("prompt", "OCR:")
    return dims


def normalize_uri(raw: str) -> str:
    s = raw.strip()
    if ":" in s:
        return s
    return f"file:{s}"


def gen_manifest(
    spec: dict,
    runner_library: str,
    dep_shared_libs: list[str] | None = None,
    version: str = "0.1.0",
    exported_abi: dict | None = None,
) -> str:
    if spec.get("kv_cache"):
        expected = kv_abi(spec)
        if exported_abi != expected:
            raise ValueError(
                "KV ABI mismatch: re-import the model for this spec"
            )
        capacity = expected["max_cache_len"] - expected["max_seq_len"]
        budget = spec.get("max_new_tokens", capacity)
        if type(budget) is not int or not 0 < budget <= capacity:
            raise ValueError("max_new_tokens must fit the available KV cache")
        spec = {**spec, **exported_abi, "max_new_tokens": budget}
    elif exported_abi is not None:
        raise ValueError("Unexpected KV ABI for single forward")
    elif not spec.get("sample_image"):
        spec = {**spec, **synthetic_inputs(spec)}
    model_family = spec["model_family"]
    variant = spec.get("variant", "f32")
    model_id = spec.get("model_id", f"{model_family}_{variant}")
    params_size = int(spec["params_size"])
    params_f32_size = int(spec.get("params_f32_size", 0))
    precision = spec.get("precision", "f32")
    if precision not in ("f32", "f16"):
        raise ValueError(f"Unsupported PaddleOCR precision: {precision}")
    max_seq_len = int(spec["max_seq_len"])
    logits_seq_len = 1 if spec.get("last_token_only", False) else max_seq_len
    hidden_size = int(spec["hidden_size"])
    vocab_size = int(spec["vocab_size"])
    num_image_patches = int(spec.get("num_image_patches", 3888))
    num_image_tokens = int(spec.get("num_image_tokens", 972))
    image_grid = spec.get("image_grid_thw", [1, 54, 72])
    patch_size = int(spec.get("patch_size", 14))
    so_name = spec.get("so_name", f"{model_family}_model.so")
    weight_file = spec.get("weight_file", "arg0.data")
    f32_weight_file = spec.get("f32_weight_file", "arg1.data")
    tokenizer_file = spec.get("tokenizer_file", "tokenizer.json")

    lines = []
    p = lines.append
    p(f"rhal.module @{model_family} attributes {{")
    p(f'    version = "{version}",')
    p(f'    model_name = "{model_id}",')
    p(f'    vocab_uri = "file:{tokenizer_file}",')
    p(f'    max_seq_len = "{max_seq_len}",')
    p(f'    logits_seq_len = "{logits_seq_len}",')
    p(f'    hidden_size = "{hidden_size}",')
    p(f'    vocab_size = "{vocab_size}",')
    p(f'    params_size = "{params_size}",')
    if params_f32_size:
        p(f'    params_f32_size = "{params_f32_size}",')
    p(f'    precision = "{precision}",')
    p(f'    num_image_patches = "{num_image_patches}",')
    p(f'    num_image_tokens = "{num_image_tokens}",')
    p(f'    image_grid_h = "{image_grid[1]}",')
    p(f'    image_grid_w = "{image_grid[2]}",')
    if spec.get("sample_image"):
        p(f'    fixed_prompt = "{spec.get("prompt", "OCR:")}",')
    p(f'    patch_size = "{patch_size}",')
    if spec.get("kv_cache", False):
        p('    kv_cache = "true",')
        for name in (
            "max_cache_len",
            "max_new_tokens",
            "eos_token_id",
            "num_hidden_layers",
            "num_key_value_heads",
            "head_dim",
        ):
            p(f'    {name} = "{int(spec[name])}",')
    p(f'    runner_library = "{normalize_uri(runner_library)}"}} {{')
    p("")
    p('  rhal.constant @params {id = 1 : i32, storage = "external",')
    p(f"                         type = tensor<{params_size}x{precision}>,")
    p(f'                         uri = "file:{weight_file}"}}')
    if params_f32_size:
        p('  rhal.constant @params_f32 {id = 2 : i32, storage = "external",')
        p(f"                             type = tensor<{params_f32_size}xf32>,")
        p(f'                             uri = "file:{f32_weight_file}"}}')
    if spec.get("sample_image"):
        for idx, name in enumerate(
            ("input_ids", "attention_mask", "position_ids"), start=3
        ):
            count = max_seq_len * (3 if name == "position_ids" else 1)
            p(
                f'  rhal.constant @fixed_{name} {{id = {idx} : i32, storage = "external",'
            )
            p(f'    type = tensor<{count}xi64>, uri = "file:{name}.i64"}}')
    p("")
    p('  rhal.codeobj @model_kernels {id = 1 : i32, kind = "host_shared_lib",')
    p('                                backend = "cpu",')
    p(f'                                uri = "file:{so_name}"}}')
    for idx, dep in enumerate(dep_shared_libs or [], start=2):
        p(
            f'  rhal.codeobj @runtime_dep_{idx - 1} {{id = {idx} : i32, kind = "host_shared_lib",'
        )
        p(f'    backend = "cpu", uri = "{normalize_uri(dep)}"}}')
    p("")

    # RHAL dispatch lists buffers in kernel order. Weight packs are constants.
    def buffer(name, shape):
        p(f'  rhal.buffer @{name} {{space = "host", type = tensor<{shape}>}}')

    def entry(name, inputs, outputs):
        p(f"  rhal.func @{name} {{")
        p(f"    inputs   = {json.dumps(inputs)},")
        p(f"    outputs  = {json.dumps(outputs)},")
        p('    dispatch = "model_kernels",')
        p(f"    args     = {json.dumps(inputs + outputs)}}}")

    buffer("input_ids", f"1x{max_seq_len}xi64")
    buffer(
        "pixel_values",
        f"{num_image_patches}x3x{patch_size}x{patch_size}x{precision}",
    )
    buffer("attention_mask", f"1x{max_seq_len}xi64")
    buffer("position_ids", f"3x1x{max_seq_len}xi64")
    buffer("logits", f"1x{logits_seq_len}x{vocab_size}x{precision}")
    inputs = ["input_ids", "pixel_values", "attention_mask", "position_ids"]
    if spec.get("kv_cache"):
        layers = spec["num_hidden_layers"]
        heads = spec["num_key_value_heads"]
        dim = spec["head_dim"]
        capacity = spec["max_cache_len"]
        for kind in ("k", "v"):
            buffer(
                f"prefill_{kind}", f"{layers}x{heads}x{max_seq_len}x{dim}xf16"
            )
            buffer(
                f"cache_{kind}", f"{layers}x{heads}x{capacity - 1}x{dim}xf16"
            )
            buffer(f"new_{kind}", f"{layers}x{heads}x1x{dim}xf16")
        buffer("decode_token", "1x1xi64")
        buffer("decode_positions", "3x1x1xi64")
        buffer("decode_mask", f"1x1x1x{capacity}xf16")
        buffer("decode_logits", f"1x1x{vocab_size}xf16")
        entry("forward", inputs, ["logits", "prefill_k", "prefill_v"])
        entry(
            "forward_decode",
            [
                "decode_token",
                "decode_positions",
                "cache_k",
                "cache_v",
                "decode_mask",
            ],
            ["decode_logits", "new_k", "new_v"],
        )
    else:
        entry("forward", inputs, ["logits"])
    p("}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate RHAL manifest for the PaddleOCR-VL model."
    )
    parser.add_argument(
        "--spec", required=True, help="Path to the variant spec JSON"
    )
    parser.add_argument(
        "--runner-library",
        default="paddleocr_runner.so",
        help="Runner plugin library URI/name for module attrs.",
    )
    parser.add_argument(
        "-o", "--output", default="-", help="Output path (- for stdout)"
    )
    parser.add_argument("--version", default="0.1.0")
    parser.add_argument("--dep-shared-lib", action="append", default=[])
    parser.add_argument(
        "--import-abi", help="KV dimensions emitted by the importer"
    )
    args = parser.parse_args()

    with open(args.spec) as f:
        spec = json.load(f)

    exported = None
    if args.import_abi:
        with open(args.import_abi) as f:
            exported = json.load(f)
    text = gen_manifest(
        spec, args.runner_library, args.dep_shared_lib, args.version, exported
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
            f"[gen_paddleocr_manifest] Written: {args.output}", file=sys.stderr
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# ===- gen_kimi_audio_manifest.py - RHAL manifest for Kimi-Audio ---------===//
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


def normalize_uri(raw: str) -> str:
    s = raw.strip()
    if ":" in s:
        return s
    return f"file:{s}"


def gen_manifest(
    spec: dict,
    runner_library: str,
    version: str,
    runtime_libs: list[str],
) -> str:
    model_family = spec["model_family"]
    variant = spec.get("variant", "f16")
    precision = spec.get("precision", "f16")
    weight_ty = "f16" if precision in ("f16", "w8a16") else "f32"
    model_id = spec.get("model_id", f"{model_family}_{variant}")
    params_size = int(spec["params_size"])
    params_i8_size = int(spec.get("params_i8_size", 0))
    max_seq_len = int(spec["max_seq_len"])
    max_cache_len = int(spec.get("max_cache_len", max_seq_len * 2))
    hidden_size = int(spec["hidden_size"])
    vocab_size = int(spec["vocab_size"])
    num_hidden_layers = int(spec["num_hidden_layers"])
    num_mimo_layers = int(spec.get("num_mimo_layers", 6))
    num_kv_layers = int(
        spec.get("num_kv_layers", num_hidden_layers + num_mimo_layers)
    )
    num_kv_heads = int(spec.get("num_key_value_heads", 4))
    head_dim = int(spec.get("head_dim", 128))
    rope_theta = float(spec.get("rope_theta", 1000000.0))
    kv_cache = bool(spec.get("kv_cache", True))
    so_name = spec.get("so_name", f"{model_family}_model.so")
    weight_file = spec.get("weight_file", "arg0.data")
    weight_i8_file = spec.get("weight_i8_file", "arg1.data")
    tokenizer_file = spec.get("tokenizer_file", "tiktoken.model")

    lines = []
    p = lines.append
    p(f"rhal.module @{model_family} attributes {{")
    p(f'    version = "{version}",')
    p(f'    model_name = "{model_id}",')
    p(f'    precision = "{precision}",')
    p(f'    vocab_uri = "file:{tokenizer_file}",')
    p(f'    max_seq_len = "{max_seq_len}",')
    p(f'    max_cache_len = "{max_cache_len}",')
    p(f'    kv_cache = "{"true" if kv_cache else "false"}",')
    p(f'    hidden_size = "{hidden_size}",')
    p(f'    vocab_size = "{vocab_size}",')
    p(f'    num_hidden_layers = "{num_hidden_layers}",')
    p(f'    num_mimo_layers = "{num_mimo_layers}",')
    p(f'    num_kv_layers = "{num_kv_layers}",')
    p(f'    num_kv_heads = "{num_kv_heads}",')
    p(f'    head_dim = "{head_dim}",')
    p(f'    rope_theta = "{rope_theta}",')
    p(f'    runner_library = "{normalize_uri(runner_library)}"}} {{')
    p("")
    p('  rhal.constant @params {id = 1 : i32, storage = "external",')
    p(f"                         type = tensor<{params_size}x{weight_ty}>,")
    p(f'                         uri = "file:{weight_file}"}}')
    if params_i8_size > 0:
        p('  rhal.constant @params_i8 {id = 2 : i32, storage = "external",')
        p(f"                            type = tensor<{params_i8_size}xi8>,")
        p(f'                            uri = "file:{weight_i8_file}"}}')
    p("")
    p('  rhal.codeobj @model_kernels {id = 1 : i32, kind = "host_shared_lib",')
    p('                                backend = "cpu",')
    p(f'                                uri = "file:{so_name}"}}')
    for idx, lib in enumerate(runtime_libs, start=2):
        p(
            f"  rhal.codeobj @runtime_dep_{idx - 1} {{id = {idx} : i32, "
            f'kind = "host_shared_lib", backend = "cpu", '
            f'uri = "{normalize_uri(lib)}"}}'
        )
    p("")
    p(
        f'  rhal.buffer @input_ids {{space = "host", '
        f"type = tensor<1x{max_seq_len}xi64>}}"
    )
    p(
        f'  rhal.buffer @cos {{space = "host", '
        f"type = tensor<1x1x{max_seq_len}x{head_dim}x{weight_ty}>}}"
    )
    p(
        f'  rhal.buffer @sin {{space = "host", '
        f"type = tensor<1x1x{max_seq_len}x{head_dim}x{weight_ty}>}}"
    )
    p(
        f'  rhal.buffer @attn_mask {{space = "host", '
        f"type = tensor<1x1x{max_seq_len}x{max_seq_len}x{weight_ty}>}}"
    )
    p(
        f'  rhal.buffer @text_logits {{space = "host", '
        f"type = tensor<1x1x{vocab_size}xf32>}}"
    )
    p(
        f'  rhal.buffer @audio_logits {{space = "host", '
        f"type = tensor<1x1x{vocab_size}xf32>}}"
    )
    p(
        f'  rhal.buffer @prefill_k {{space = "host", '
        f"type = tensor<{num_kv_layers}x{num_kv_heads}x{max_seq_len}x{head_dim}x{weight_ty}>}}"
    )
    p(
        f'  rhal.buffer @prefill_v {{space = "host", '
        f"type = tensor<{num_kv_layers}x{num_kv_heads}x{max_seq_len}x{head_dim}x{weight_ty}>}}"
    )
    p("")
    p("  rhal.func @forward {")
    p('    inputs   = ["input_ids", "cos", "sin", "attn_mask"],')
    p(
        '    outputs  = ["text_logits", "audio_logits", "prefill_k", "prefill_v"],'
    )
    p('    dispatch = "model_kernels",')
    p('    args     = ["input_ids", "cos", "sin", "attn_mask",')
    p(
        '                "text_logits", "audio_logits", "prefill_k", "prefill_v"]}'
    )
    p("}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate RHAL manifest for Kimi-Audio-7B-Instruct."
    )
    parser.add_argument("--spec", required=True, help="Variant spec JSON")
    parser.add_argument(
        "--runner-library",
        default="kimi_audio_runner.so",
        help="Runner plugin library URI/name for module attrs.",
    )
    parser.add_argument(
        "--version", default="0.1.0", help="Package semantic version"
    )
    parser.add_argument(
        "--dep-shared-lib",
        "--runtime-lib",
        dest="runtime_lib",
        action="append",
        default=[],
        help="Additional runtime shared library URI/filename (repeatable)",
    )
    parser.add_argument(
        "-o", "--output", default="-", help="Output path (- for stdout)"
    )
    args = parser.parse_args()

    with open(args.spec, encoding="utf-8") as f:
        spec = json.load(f)

    text = gen_manifest(
        spec, args.runner_library, args.version, args.runtime_lib
    )
    if args.output == "-":
        sys.stdout.write(text)
    else:
        os.makedirs(
            os.path.dirname(os.path.abspath(args.output)), exist_ok=True
        )
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(
            f"[gen_kimi_audio_manifest] Written: {args.output}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

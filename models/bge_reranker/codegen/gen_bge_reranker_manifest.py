#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate the RHAL manifest for the single-forward BGE reranker."""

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
    spec: dict, runner_library: str, version: str, deps: list[str]
) -> str:
    model_family = spec["model_family"]
    variant = spec.get("variant", "f32")
    weight_type = "f16" if variant == "f16" else "f32"
    model_id = spec.get("model_id", f"{model_family}_{variant}")
    params_size = int(spec["params_size"])
    max_seq_len = int(spec["max_seq_len"])
    batch = int(spec.get("batch_size", 1))
    hidden_size = int(spec["hidden_size"])
    num_labels = int(spec.get("num_labels", 1))
    so_name = spec.get("so_name", f"{model_family}_model.so")
    weight_file = spec.get("weight_file", "arg0.data")
    tokenizer_file = spec.get("tokenizer_file", "tokenizer.json")

    lines = []
    p = lines.append
    p(f"rhal.module @{model_family} attributes {{")
    p(f'    version = "{version}",')
    p(f'    model_name = "{model_id}",')
    p(f'    vocab_uri = "file:{tokenizer_file}",')
    p(f'    max_seq_len = "{max_seq_len}",')
    p(f'    batch_size = "{batch}",')
    p(f'    weight_type = "{weight_type}",')
    p(f'    params_size = "{params_size}",')
    p(f'    hidden_size = "{hidden_size}",')
    p(f'    num_labels = "{num_labels}",')
    p(f'    runner_library = "{normalize_uri(runner_library)}"}} {{')
    p("")
    p('  rhal.constant @params {id = 1 : i32, storage = "external",')
    p(f"                         type = tensor<{params_size}x{weight_type}>,")
    p(f'                         uri = "file:{weight_file}"}}')
    p("")
    p('  rhal.codeobj @model_kernels {id = 1 : i32, kind = "host_shared_lib",')
    p('                                backend = "cpu",')
    p(f'                                uri = "file:{so_name}"}}')
    p("")
    for i, dep in enumerate(deps, 2):
        p(
            f'  rhal.codeobj @dep_{i} {{id = {i} : i32, kind = "host_shared_lib", backend = "cpu", uri = "{normalize_uri(dep)}"}}'
        )
    p(
        f'  rhal.buffer @input_ids {{space = "host", '
        f"type = tensor<{batch}x{max_seq_len}xi64>}}"
    )
    p(
        f'  rhal.buffer @attention_mask {{space = "host", '
        f"type = tensor<{batch}x{max_seq_len}xi64>}}"
    )
    p(
        f'  rhal.buffer @logits {{space = "host", '
        f"type = tensor<{batch}x{num_labels}xf32>}}"
    )
    p("")
    p("  rhal.func @forward {")
    p('    inputs   = ["input_ids", "attention_mask"],')
    p('    outputs  = ["logits"],')
    p('    dispatch = "model_kernels",')
    p('    args     = ["attention_mask", "input_ids",')
    p('                "logits"]}')
    p("}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate RHAL manifest for the BGE-Reranker model."
    )
    parser.add_argument(
        "--spec", required=True, help="Path to the variant spec JSON"
    )
    parser.add_argument(
        "--runner-library",
        default="bge_reranker_runner.so",
        help="Runner plugin library URI/name for module attrs.",
    )
    parser.add_argument(
        "-o", "--output", default="-", help="Output path (- for stdout)"
    )
    parser.add_argument("--version", default="0.1.0")
    parser.add_argument("--dep-shared-lib", action="append", default=[])
    args = parser.parse_args()

    with open(args.spec) as f:
        spec = json.load(f)

    text = gen_manifest(
        spec, args.runner_library, args.version, args.dep_shared_lib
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
            f"[gen_bge_reranker_manifest] Written: {args.output}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

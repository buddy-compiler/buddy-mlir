#!/usr/bin/env python3
# ===- gen_whisper_manifest.py - RHAL .mlir manifest for Whisper -----------===//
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
# Generates the RHAL dialect .mlir manifest that rax-pack consumes for the
# Whisper encoder-decoder model.
#
# Unlike the LLM manifest (tools/buddy-codegen/gen_manifest.py), Whisper has a
# single `forward` entrypoint, no KV cache, and an audio-feature input.  buddy-cli
# does not interpret the rhal.func/buffer bodies at runtime; it only reads the
# external constant (weights), the host_shared_lib code object (model .so), and
# the module attrs (model_name, vocab_uri, runner_library,
# model_library).  The func/buffer entries exist only so rax-pack can
# parse a well-formed module.
#
# Usage:
#   python gen_whisper_manifest.py --spec specs/base.json -o whisper.mlir
#
# ===----------------------------------------------------------------------===//

import argparse
import json
import os
import sys


def _normalize_uri(raw: str) -> str:
    value = raw.strip()
    if ":" in value:
        return value
    return f"file:{value}"


def gen_manifest(
    spec: dict,
    runner_library: str,
    model_library: str,
    dep_shared_libs: list[str] | None = None,
    version: str = "0.1.0",
) -> str:
    model_id = spec.get("model_id", f"{spec['model_family']}_{spec['variant']}")
    params_size = spec["params_size"]
    precision = spec.get("precision", "f32")
    if precision not in ("f32", "f16"):
        raise ValueError(f"Unsupported Whisper precision: {precision}")
    vocab_size = spec["vocab_size"]
    max_token_len = spec["max_token_len"]
    mel_bins = spec["mel_bins"]
    audio_frames = spec["audio_frames"]
    so_name = spec.get("so_name", "whisper_model.so")
    weight_file = spec.get("weight_file", "arg0.data")
    vocab_file = spec.get("vocab_file", "vocab.txt")

    lines = []
    emit = lines.append
    emit("rhal.module @whisper attributes {")
    emit(f'    version = "{version}",')
    emit(f'    model_name = "{model_id}",')
    emit(f'    vocab_uri = "file:{vocab_file}",')
    emit(f'    runner_library = "{runner_library}",')
    emit(f'    model_library = "{model_library}",')
    if precision == "f16":
        emit('    precision = "f16",')
    if spec.get("encoder_cache", False):
        emit('    encoder_cache = "true",')
        emit(f'    encoder_params_size = "{spec["encoder_params_size"]}",')
    last_logits_only = bool(spec.get("last_logits_only", False))
    kv_cache = bool(spec.get("kv_cache", False))
    if last_logits_only:
        emit('    last_logits_only = "true",')
    if kv_cache:
        emit('    kv_cache = "true",')
        if spec.get("shared_decoder_weights", False):
            emit('    shared_decoder_weights = "true",')
        emit(
            f'    decoder_init_params_size = "{spec["decoder_init_params_size"]}",'
        )
    emit(f'    params_size = "{params_size}",')
    emit(f'    vocab_size = "{vocab_size}",')
    emit(f'    max_token_len = "{max_token_len}",')
    emit(f'    mel_bins = "{mel_bins}",')
    emit(f'    audio_frames = "{audio_frames}",')
    emit(f'    enc_seq = "{spec["enc_seq"]}",')
    emit(f'    enc_dim = "{spec["enc_dim"]}",')
    emit(f'    sot_token = "{spec["sot_token"]}",')
    emit(f'    eot_token = "{spec["eot_token"]}"')
    emit("} {")
    emit("")

    emit('  rhal.constant @params {id = 1 : i32, storage = "external",')
    emit(f"                         type = tensor<{params_size}x{precision}>,")
    emit(f'                         uri = "file:{weight_file}"}}')
    emit("")

    emit(
        '  rhal.codeobj @model_kernels {id = 1 : i32, kind = "host_shared_lib",'
    )
    emit('                                backend = "cpu",')
    emit(f'                                uri = "file:{so_name}"}}')
    for idx, dep in enumerate(dep_shared_libs or [], start=2):
        emit(
            f'  rhal.codeobj @runtime_dep_{idx - 1} {{id = {idx} : i32, kind = "host_shared_lib",'
        )
        emit('                                backend = "cpu",')
        emit(f'                                uri = "{_normalize_uri(dep)}"}}')
    emit("")

    emit(
        f'  rhal.buffer @audio_features {{space = "host", '
        f"type = tensor<1x{mel_bins}x{audio_frames}xf32>}}"
    )
    emit(
        f'  rhal.buffer @decoder_tokens {{space = "host", '
        f"type = tensor<1x{max_token_len}xi64>}}"
    )
    logits_length = 1 if last_logits_only else max_token_len
    emit(
        f'  rhal.buffer @logits {{space = "host", '
        f"type = tensor<1x{logits_length}x{vocab_size}xf32>}}"
    )
    emit("")

    emit("  rhal.func @forward {")
    emit('    inputs   = ["audio_features", "decoder_tokens"],')
    emit('    outputs  = ["logits"],')
    emit('    dispatch = "model_kernels",')
    emit('    args     = ["audio_features", "decoder_tokens", "logits"]}')
    emit("}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(
        description="Generate RHAL .mlir manifest for the Whisper model."
    )
    parser.add_argument(
        "--spec", required=True, help="Path to the variant spec JSON"
    )
    parser.add_argument(
        "--runner-library",
        default="whisper_runner.so",
        help="Runner plugin library URI/name for module attrs.",
    )
    parser.add_argument(
        "--model-library",
        default="whisper_server.so",
        help="Server model plugin URI/name for module attrs.",
    )
    parser.add_argument(
        "-o", "--output", default="-", help="Output path (- for stdout)"
    )
    parser.add_argument(
        "--version",
        default="0.1.0",
        help="RAX module version string (usually the CLI release version).",
    )
    parser.add_argument(
        "--dep-shared-lib",
        action="append",
        default=[],
        metavar="URI_OR_NAME",
        help="Additional shared library dependency URI/name (repeatable).",
    )
    args = parser.parse_args()

    with open(args.spec, encoding="utf-8") as spec_file:
        spec = json.load(spec_file)

    text = gen_manifest(
        spec,
        _normalize_uri(args.runner_library),
        _normalize_uri(args.model_library),
        dep_shared_libs=args.dep_shared_lib,
        version=args.version,
    )

    if args.output == "-":
        sys.stdout.write(text)
    else:
        os.makedirs(
            os.path.dirname(os.path.abspath(args.output)), exist_ok=True
        )
        with open(args.output, "w", encoding="utf-8") as output_file:
            output_file.write(text)
        print(f"[gen_whisper_manifest] Written: {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

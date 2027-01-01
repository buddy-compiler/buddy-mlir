#!/usr/bin/env python3
# ===- gen_mms_manifest.py - RHAL manifest for MMS -------------------------===//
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
#   python gen_mms_manifest.py --spec specs/f32.json -o mms.mlir \
#       --runner-library mms_runner.so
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


def stage_sizes(spec: dict) -> dict[str, int]:
    sizes = {
        name: spec[name]
        for name in (
            "max_tokens",
            "flow_window",
            "speech_window",
            "encoder_params",
            "duration_params",
            "flow_params",
        )
    }
    if any(type(n) is not int or n <= 0 for n in sizes.values()):
        raise ValueError("invalid MMS stage dimensions")
    # One character uses a token between two blanks. Each window must
    # retain context at both ends and at least one new frame.
    if not (
        3 <= sizes["max_tokens"] <= 4096
        and 64 < sizes["flow_window"] <= 4096
        and 26 < sizes["speech_window"] <= 4096
    ):
        raise ValueError("invalid MMS token limit or window context")
    return sizes


def gen_manifest(
    spec: dict,
    runner_library: str,
    dep_shared_libs: list[str] | None = None,
    version: str = "0.1.0",
    model_library: str | None = None,
) -> str:
    model_family = spec["model_family"]
    variant = spec.get("variant", "f32")
    model_id = spec.get("model_id", f"{model_family}_{variant}")
    params_size = int(spec["params_size"])
    max_seq_len = int(spec["max_seq_len"])
    flow_size = int(spec.get("flow_size", 192))
    upsample_rates = [int(r) for r in spec.get("upsample_rates", [8, 8, 2, 2])]
    if min(params_size, max_seq_len, flow_size) <= 0:
        raise ValueError(
            "params_size, max_seq_len and flow_size must be positive"
        )
    if not upsample_rates or any(r <= 0 for r in upsample_rates):
        raise ValueError("upsample_rates must contain positive integers")
    audio_rate = 1
    for r in upsample_rates:
        audio_rate *= r
    audio_buffer_size = max_seq_len * audio_rate
    sample_rate = spec.get("sample_rate", 16000)
    if type(sample_rate) is not int or sample_rate != 16000:
        raise ValueError("MMS requires a 16000 Hz sample rate")
    so_name = spec.get("so_name", f"{model_family}_model.so")
    weight_file = spec.get("weight_file", "arg0.data")

    sizes = stage_sizes(spec)
    tokens, flow, speech = (
        sizes["max_tokens"],
        sizes["flow_window"],
        sizes["speech_window"],
    )
    # Three inverse spline couplings, then a two-channel affine transform.
    text_params = (
        sizes["encoder_params"]
        + 3 * sizes["duration_params"]
        + 4
        + sizes["flow_params"]
    )
    lines = []
    p = lines.append
    p(f"rhal.module @{model_family} attributes {{")
    p(f'    version = "{version}",')
    p(f'    model_name = "{model_id}",')
    p(f'    max_seq_len = "{max_seq_len}",')
    p(f'    flow_size = "{flow_size}",')
    p(f'    params_size = "{params_size}",')
    p(f'    audio_rate = "{audio_rate}",')
    p(f'    sample_rate = "{sample_rate}",')
    p('    vocab_uri = "file:vocab.json",')
    for key, value in sizes.items():
        p(f'    {key} = "{value}",')
    if model_library:
        p(f'    model_library = "{normalize_uri(model_library)}",')
    p(f'    audio_buffer_size = "{audio_buffer_size}",')
    p(f'    runner_library = "{normalize_uri(runner_library)}"}} {{')
    p("")
    p('  rhal.constant @params {id = 1 : i32, storage = "external",')
    p(f"                         type = tensor<{params_size}xf32>,")
    p(f'                         uri = "file:{weight_file}"}}')
    p("")
    p('  rhal.constant @text_params {id = 2 : i32, storage = "external",')
    p(f"                              type = tensor<{text_params}xf32>,")
    p('                              uri = "file:text.data"}')
    p("")
    p('  rhal.codeobj @model_kernels {id = 1 : i32, kind = "host_shared_lib",')
    p('                                backend = "cpu",')
    p(f'                                uri = "file:{so_name}"}}')
    for idx, dependency in enumerate(dep_shared_libs or [], start=2):
        p(
            f"  rhal.codeobj @runtime_dep_{idx - 1} {{id = {idx} : i32, "
            'kind = "host_shared_lib",'
        )
        p('                                backend = "cpu",')
        p(
            f'                                uri = "{normalize_uri(dependency)}"}}'
        )
    p("")

    def stage(name, x, xshape, y, yshape):
        p(f'  rhal.buffer @{x} {{space = "host", type = tensor<1x{xshape}>}}')
        p(f'  rhal.buffer @{y} {{space = "host", type = tensor<1x{yshape}>}}')
        p(f"  rhal.func @{name} {{")
        p(f'    inputs = ["{x}"], outputs = ["{y}"],')
        p(f'    dispatch = "model_kernels", args = ["{x}", "{y}"]}}')

    stage(
        "forward",
        "latents",
        f"{flow_size}x{max_seq_len}xf32",
        "waveform",
        f"{audio_buffer_size}xf32",
    )
    stage(
        "mms_encoder",
        "tokens",
        f"2x{tokens}xi64",
        "stats",
        f"{3 * flow_size}x{tokens}xf32",
    )
    stage(
        "mms_duration",
        "conditions",
        f"{flow_size + 2}x{tokens}xf32",
        "splines",
        f"29x{tokens}xf32",
    )
    stage(
        "mms_flow",
        "prior",
        f"{flow_size + 1}x{flow}xf32",
        "spectrogram",
        f"{flow_size}x{flow}xf32",
    )
    stage(
        "mms_speech",
        "window",
        f"{flow_size + 1}x{speech}xf32",
        "audio",
        f"{speech * audio_rate}xf32",
    )
    p("}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate RHAL manifest for MMS-TTS."
    )
    parser.add_argument("--spec", required=True)
    parser.add_argument("--runner-library", default="mms_runner.so")
    parser.add_argument("--model-library")
    parser.add_argument("--version", default="0.1.0")
    parser.add_argument("--dep-shared-lib", action="append", default=[])
    parser.add_argument("-o", "--output", default="-")
    args = parser.parse_args()

    with open(args.spec) as f:
        spec = json.load(f)

    text = gen_manifest(
        spec,
        args.runner_library,
        args.dep_shared_lib,
        args.version,
        args.model_library,
    )

    if args.output == "-":
        sys.stdout.write(text)
    else:
        os.makedirs(
            os.path.dirname(os.path.abspath(args.output)), exist_ok=True
        )
        with open(args.output, "w") as f:
            f.write(text)
        print(f"[gen_mms_manifest] Written: {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

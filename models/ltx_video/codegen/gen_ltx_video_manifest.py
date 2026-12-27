# ===- gen_ltx_video_manifest.py - RHAL manifest of LTX-Video ------------===//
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
# Writes the RHAL manifest from the spec and from ltx_abi.json (the layout of
# the weights, written by the importer). Invoked by buddy_add_model.
#
# ===----------------------------------------------------------------------===//

import argparse
import json
import os
import sys


def uri(name):
    return name if ":" in name else f"file:{name}"


def section_attrs(abi):
    """<stage>_offset and <stage>_bytes; the blocks have a constant stride."""
    stages = {}
    for s in abi["sections"] + abi["text_sections"]:
        stages.setdefault(s["stage"], []).append(s)
    attrs = {}
    for stage, parts in stages.items():
        attrs[f"{stage}_offset"] = parts[0]["offset"]
        attrs[f"{stage}_bytes"] = parts[0]["bytes"]
        if len(parts) > 1:
            stride = parts[1]["offset"] - parts[0]["offset"]
            for i, p in enumerate(parts):
                if (
                    p["bytes"] != parts[0]["bytes"]
                    or p["offset"] != parts[0]["offset"] + i * stride
                ):
                    raise ValueError(f"{stage}: the sections are not uniform")
            attrs[f"{stage}_stride"] = stride
    for stage, layers in (("dit_block", "layers"), ("t5_block", "text_layers")):
        if len(stages[stage]) != abi[layers]:
            raise ValueError(f"{stage}: wrong number of layers")
    return attrs


def gen_manifest(spec, abi, runner_library, deps=(), version="0.1.0"):
    frames, height, width = (spec[k] for k in ("frames", "height", "width"))
    f, h, w = (abi[f"latent_{k}"] for k in ("frames", "height", "width"))
    if (f * 8 - 7, h * 32, w * 32) != (frames, height, width):
        raise ValueError("the imported model has another size: re-import it")
    if bool(spec.get("ime")) != bool(abi.get("ime")):
        raise ValueError("the model was imported for other cores: re-import it")
    attrs = {
        "version": version,
        "model_name": spec["model_id"],
        "variant": spec["variant"],
        "output": "file",
        # The package has a prompt and a first frame of its own.
        "inputs": "optional",
        "frames": frames,
        "height": height,
        "width": width,
        "fps": spec["fps"],
        "timesteps": ",".join(str(t) for t in spec["timesteps"]),
        "image_cond_noise_scale": spec["image_cond_noise_scale"],
        "decode_timestep": spec["decode_timestep"],
        "decode_timestep_scale": abi["decode_timestep_scale"],
        "decode_noise_scale": spec["decode_noise_scale"],
        "title_frames": spec["title_frames"],
        "crf": spec["crf"],
        "layers": abi["layers"],
        "dim": abi["dim"],
        "text_tokens": abi["text_tokens"],
        "params_bytes": abi["params_bytes"],
        "text_params_bytes": abi["text_params_bytes"],
        "text_layers": abi["text_layers"],
        "vocabulary": abi["vocabulary"],
        **section_attrs(abi),
        **{
            key: ",".join(f"{x:.9g}" for x in abi[key])
            for key in (
                "timestep_frequencies",
                "rotary_frequencies",
                "latent_mean",
                "latent_std",
            )
        },
        # the inference runs on the A100 cores of the SpacemiT K3
        "ai_cores": "spacemit_k3" if spec.get("ime") else "none",
        "encoder_uri": "file:ffmpeg",
        "runner_library": uri(runner_library),
    }
    lines = ["rhal.module @ltx_video attributes {"]
    lines.append(
        ",\n".join(f'    {k} = "{v}"' for k, v in attrs.items()) + "} {"
    )
    # pairs of bf16 or fp16 in 32 bit words, the biases and tables f32
    words = abi["params_bytes"] // 4
    lines.append(
        '  rhal.constant @params {id = 1 : i32, storage = "external",\n'
        f"    type = tensor<{words}xf32>, "
        f'uri = "file:{spec["weight_file"]}"}}'
    )
    lines.append(
        '  rhal.constant @conditions {id = 2 : i32, storage = "external",\n'
        f"    type = tensor<{abi['text_tokens']}x4096xf32>, "
        'uri = "file:conditions.bin"}'
    )
    # An optional file: without it the package runs its own prompt only.
    lines.append(
        '  rhal.constant @text_params {id = 3 : i32, storage = "external",\n'
        f"    type = tensor<{abi['text_params_bytes'] // 4}xf32>, "
        'uri = "file:text_encoder.data"}'
    )
    lines.append(
        '  rhal.constant @tokenizer {id = 4 : i32, storage = "external",\n'
        f"    type = tensor<{abi['vocabulary']}xf32>, "
        'uri = "file:tokenizer.json"}'
    )
    libraries = [("model_kernels", spec["so_name"])]
    libraries += [(f"runtime_dep_{i}", d) for i, d in enumerate(deps, 1)]
    for i, (name, lib) in enumerate(libraries, 1):
        lines.append(
            f"  rhal.codeobj @{name} {{id = {i} : i32, "
            f'kind = "host_shared_lib",\n    backend = "cpu", '
            f'uri = "{uri(lib)}"}}'
        )
    m, d, text = f * h * w, abi["dim"], abi["text_tokens"]
    buffers = {
        "features": [2, 256],
        "text": [text, 4096],
        "latents": [m, 128],
        "embedded_t": [2, d],
        "context": [text, d],
        "hidden": [m, d],
        "modulation": [2, 6 * d],
        "rope_cos": [m, d],
        "rope_sin": [m, d],
        "text_bias": [text],
        "velocity": [m, 128],
        "vae_latents": [f, h, w, 128],
        "vae_features": [1, 256],
        "pixels": [frames, height, width, 3],
        "picture": [height, width, 3],
        "moments": [h * w, 256],
        "text_bias_pairs": [64, text, text],
    }
    for name, shape in buffers.items():
        ty = "x".join(map(str, shape))
        lines.append(
            f'  rhal.buffer @{name} {{space = "host", type = tensor<{ty}xf32>}}'
        )
    calls = {
        "forward_dit_prepare": (
            ["features", "text", "latents"],
            ["embedded_t", "context", "hidden", "modulation"],
        ),
        "forward_dit_block": (
            [
                "modulation",
                "hidden",
                "rope_cos",
                "rope_sin",
                "context",
                "text_bias",
            ],
            ["hidden"],
        ),
        "forward_dit_final": (["embedded_t", "hidden"], ["velocity"]),
        "forward_vae_decoder": (["vae_latents", "vae_features"], ["pixels"]),
        "forward_vae_encoder": (["picture"], ["moments"]),
        "forward_t5_block": (["text", "text_bias_pairs"], ["text"]),
        "forward_t5_final": (["text"], ["text"]),
    }
    for name, (ins, outs) in calls.items():
        lines.append(
            f"  rhal.func @{name} {{\n    inputs   = {json.dumps(ins)},\n"
            f"    outputs  = {json.dumps(outs)},\n"
            '    dispatch = "model_kernels",\n'
            f"    args     = {json.dumps(ins + outs)}}}"
        )
    lines.append("}")
    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description="LTX-Video RHAL manifest")
    p.add_argument("--spec", required=True)
    p.add_argument("--import-abi", required=True)
    p.add_argument("--runner-library", default="ltx_video_runner.so")
    p.add_argument("--dep-shared-lib", action="append", default=[])
    p.add_argument("--version", default="0.1.0")
    p.add_argument("-o", "--output", default="-")
    args = p.parse_args()
    with open(args.spec) as f:
        spec = json.load(f)
    with open(args.import_abi) as f:
        abi = json.load(f)
    text = gen_manifest(
        spec, abi, args.runner_library, args.dep_shared_lib, args.version
    )
    if args.output == "-":
        sys.stdout.write(text)
    else:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

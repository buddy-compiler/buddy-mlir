#!/usr/bin/env python3
# ===- stage_test.py - Inputs and references of stage_test.cpp ------------===//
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
# Inputs and reference outputs of tests/stage_test.cpp.
#
#   stage_test.py make  --stage S --dir D [--checkpoint C] [--size F H W]
#   stage_test.py check --stage S --dir D
#
# `make` imports the stage into D (<stage>_*.mlir, <stage>_kernels.mlir) and
# writes params.bin, random inputs and the outputs of the PyTorch module
# (ref<i>.bin). Without a checkpoint the weights are random bf16 values of the
# same shapes. `check` compares every output listed in shapes.txt (out<i>.bin
# with ref<i>.bin); a missing file is an error. Tolerance, fixed before the
# first run: relative L2 2e-5 and all values finite (f32 against f32; only the
# order of the sums differs). With --ime the activations of the convolutions
# are rounded to fp16 (ltx_ime.py), 46 of them in a row: 2e-3 for the VAE
# decoder; the other stages keep 2e-5.
#
# ===----------------------------------------------------------------------===//

import argparse
import os
import re
import sys

import numpy
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../codegen"))
import import_ltx_video as importer  # noqa: E402
import ltx_model  # noqa: E402
from ltx_kernels import KernelSet  # noqa: E402

TOLERANCE = 2e-5
TOLERANCE_IME_VAE = 2e-3
T5 = {"layer_norm": (4096,), "wi_0": (10240, 4096), "wi_1": (10240, 4096)}
T5["wo"] = (4096, 10240)
TEXT = 256


class RandomWeights(dict):
    """Random bf16 weights of the shapes of the checkpoint, made on use."""

    def __missing__(self, name):
        shape = _shape(name)
        g = torch.Generator().manual_seed(sum(map(ord, name)))
        fan = int(numpy.prod(shape[1:])) if len(shape) > 1 else 100
        x = torch.randn(shape, generator=g) * fan**-0.5
        if name.endswith("norm.weight") or "std-of" in name:
            x = x + 1
        return x.to(torch.bfloat16)


def _shape(name):
    d = ltx_model.DIM
    if name.startswith("encoder."):
        part = name.split(".")[-2]
        return T5.get(part.replace("final_", ""), (4096, 4096))
    bias = name.endswith(".bias")
    if name.startswith("vae"):
        if "statistics" in name:
            return [128]
        if "last_scale" in name:
            return [2, 128]
        width = 128
        if "down_blocks" in name:
            index = int(name.split("down_blocks.")[1].split(".")[0])
            width = n = ltx_model.ENCODER[index // 2][0]
            if index % 2:
                time, space = ltx_model.ENCODER[index // 2][2]
                out = ltx_model.ENCODER[index // 2 + 1][0]
                n = out // ((2 if time else 1) * (4 if space else 1))
            return [n] if bias else [n, width, 3, 3, 3]
        if "encoder.conv" in name:
            n, c = (128, 48) if "conv_in" in name else (129, 2048)
            return [n] if bias else [n, c, 3, 3, 3]
        if "up_blocks" in name:
            index = int(name.split("up_blocks.")[1].split(".")[0])
            width = ltx_model.VAE_WIDTHS[index // 2]
        if name.endswith("scale_shift_table"):
            return [4, width]
        if "time_embedder" in name:
            out = 256 if "last" in name else 4 * width
            src = 256 if "linear_1" in name else out
            return [out] if bias else [out, src]
        n, c = width, width
        if "conv_in" in name:
            n, c = 1024, 128
        elif "conv_out" in name:
            n, c = 48, 128
        elif "res_blocks" not in name:
            n = 4 * width
        return [n] if bias else [n, c, 3, 3, 3]
    if name.endswith("scale_shift_table"):
        return [6 if "blocks" in name else 2, d]
    if name.endswith("_norm.weight"):
        return [d]
    out, src = d, d
    for key, value in {
        "timestep_embedder.linear_1": (d, 256),
        "adaln_single.linear": (6 * d, d),
        "caption_projection.linear_1": (d, 4096),
        "patchify": (d, 128),
        "proj_out": (128, d),
        "ff.net.0": (4 * d, d),
        "ff.net.2": (d, 4 * d),
    }.items():
        if key in name:
            out, src = value
    return [out] if bias else [out, src]


def make(args):
    f, h, w = args.size
    ltx_model.select(args.ime)
    sd = RandomWeights()
    if args.checkpoint:
        from safetensors.torch import load_file

        sd = load_file(args.checkpoint)
    module = {
        "dit_prepare": lambda: ltx_model.DitPrepare(sd),
        "dit_block": lambda: ltx_model.DitBlock(sd, args.layer, h * w),
        "dit_final": lambda: ltx_model.DitFinal(sd, h * w),
        "vae_decoder": lambda: ltx_model.VaeDecoder(sd),
        "vae_encoder": lambda: ltx_model.VaeEncoder(sd),
        "t5_block": lambda: ltx_model.T5Block(sd, args.layer),
        "t5_final": lambda: ltx_model.T5Final(sd),
    }[args.stage]()
    os.makedirs(args.dir, exist_ok=True)
    for name in os.listdir(args.dir):  # of an earlier run
        if re.fullmatch(r"(in|ref|out)\d+\.bin", name):
            os.remove(os.path.join(args.dir, name))
    kernels = KernelSet("ltx", args.ime)
    zeros = importer.stage_inputs(args.stage, f, h, w, TEXT)
    order = importer.export_stage(args.stage, module, zeros, kernels, args.dir)
    with open(os.path.join(args.dir, "ltx_kernels.mlir"), "w") as out:
        out.write(kernels.module())
    params = dict(module.named_parameters())
    with open(os.path.join(args.dir, "params.bin"), "wb") as out:
        for name in order:
            params[name].detach().numpy().tofile(out)

    g = torch.Generator().manual_seed(1)
    inputs = [torch.randn(z.shape, generator=g) for z in zeros]
    if args.stage in ("dit_prepare", "vae_decoder"):
        i = 0 if args.stage == "dit_prepare" else 1
        t = [0.0, 0.9375] if i == 0 else [0.05]
        inputs[i] = ltx_model.timestep_features(t, 1000 if i == 0 else 916)
    if args.stage == "t5_block":
        inputs[1][:, :, 60:] = -1e9
    if args.stage == "dit_block":
        inputs[0] *= 0.1
        inputs[2], inputs[3] = ltx_model.rotary_table(f, h, w, 12)
        inputs[5] = torch.where(torch.arange(TEXT) < 60, 0.0, -10000.0)
    with torch.no_grad():
        outputs = module(*inputs)
    if isinstance(outputs, torch.Tensor):
        outputs = (outputs,)
    with open(os.path.join(args.dir, "shapes.txt"), "w") as out:
        for kind, tensors in (("in", inputs), ("out", outputs)):
            for i, t in enumerate(tensors):
                name = kind if kind == "in" else "ref"
                t.numpy().tofile(os.path.join(args.dir, f"{name}{i}.bin"))
                print(kind, *t.shape, file=out)


def check(args):
    with open(os.path.join(args.dir, "shapes.txt")) as f:
        lines = [line.split() for line in f]
    shapes = [[int(n) for n in dims] for kind, *dims in lines if kind == "out"]
    if not shapes:
        raise RuntimeError(f"{args.dir}/shapes.txt lists no output")
    ok = True
    vae = args.ime and args.stage in ("vae_decoder", "vae_encoder")
    tolerance = TOLERANCE_IME_VAE if vae else TOLERANCE
    for i, shape in enumerate(shapes):
        ref, out = (
            numpy.fromfile(os.path.join(args.dir, f"{n}{i}.bin"), "f4").astype(
                float
            )
            for n in ("ref", "out")
        )
        if not ref.size == out.size == numpy.prod(shape):
            raise RuntimeError(f"{args.stage} output {i}: size")
        rel = numpy.linalg.norm(out - ref) / numpy.linalg.norm(ref)
        good = bool(numpy.isfinite(out).all() and rel < tolerance)
        ok &= good
        print(
            f"{args.stage} output {i}: rel_l2 {rel:.2e}, max_abs "
            f"{abs(out - ref).max():.2e}, max_ref {abs(ref).max():.2e} "
            f"{'ok' if good else 'FAILED'}"
        )
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("make", "check"))
    p.add_argument("--stage", required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--size", type=int, nargs=3, default=[3, 8, 8])
    p.add_argument("--ime", action="store_true", help="for the A100 cores")
    args = p.parse_args()
    return make(args) or 0 if args.action == "make" else check(args)


if __name__ == "__main__":
    sys.exit(main())

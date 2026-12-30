#!/usr/bin/env python3
# ===- reference_run.py - The official pipeline as a reference ------------===//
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
# Runs LTXVideoPipeline of Lightricks/LTX-Video on the output of
# reference_inputs.py, in f32, with every random number from one PyTorch CPU
# generator, and writes the tensors LtxVideoRunner writes with
# BUDDY_LTX_DUMP_DIR: text_embedding, first_frame (with a picture), noise,
# velocity_<s>, latents_<s>, vae_input, pixels (.f32), the number of steps
# (reference.json) and the video.
#
# compare: reference_run.py compare REF_DIR RUN_DIR prints relative L2 and
# maximum absolute error of each tensor. Every tensor has a limit (limits()); a
# missing one, another number of steps, NaN or infinity are errors. The
# official model runs its f32 matrix products and its rotary angles in another
# order, and each step accumulates the differences of the earlier ones: hence
# one limit for the first step and one for the later ones. Those of noise,
# velocity_0, the last step and pixels were fixed beforehand; those of the
# encoders are 5 to 10 times what the K3 build measured (first_frame: for the
# picture the runner encoded, reference_inputs.py --picture).
#
# ===----------------------------------------------------------------------===//

import argparse
import json
import os
import sys
import time

import numpy

REFERENCE = "reference.json"


def limits(steps, pictured):
    """{tensor: the largest relative L2 error}, in the order of the run"""
    first, later = 1e-3, 2e-2
    table = {"text_embedding": 1e-4}
    if pictured:
        table["first_frame"] = 1e-3
    table["noise"] = 1e-5
    for s in range(steps):
        table[f"velocity_{s}"] = table[f"latents_{s}"] = later if s else first
    table["vae_input"] = later
    table["pixels"] = 5e-2
    return table


def relative_l2(d, a):
    size, error = numpy.linalg.norm(a), numpy.linalg.norm(d)
    if size == 0:
        return 0.0 if error == 0 else float("inf")
    return float(error / size)


def compare(ref_dir, run_dir):
    with open(os.path.join(ref_dir, REFERENCE)) as f:
        steps = json.load(f)["steps"]
    if steps < 1:
        raise RuntimeError(f"{ref_dir}: {steps} steps")
    for d in (ref_dir, run_dir):
        found = {n for n in os.listdir(d) if n.startswith("velocity_")}
        if found != {f"velocity_{s}.f32" for s in range(steps)}:
            raise RuntimeError(f"{d}: not {steps} steps: {sorted(found)}")
    pictured = any(
        os.path.exists(os.path.join(d, "first_frame.f32"))
        for d in (ref_dir, run_dir)
    )
    ok = True
    for name, limit in limits(steps, pictured).items():
        a, b = (
            numpy.fromfile(os.path.join(d, name + ".f32"), "<f4").astype(float)
            for d in (ref_dir, run_dir)
        )
        if a.shape != b.shape or not a.size:
            raise RuntimeError(f"{name}: {a.shape} against {b.shape}")
        # Before anything else: clip() makes a number of infinity.
        if not (numpy.isfinite(a).all() and numpy.isfinite(b).all()):
            print(f"{name:14s} NaN or infinity  FAILED")
            ok = False
            continue
        if name == "pixels":  # the official pipeline returns them clamped
            b = b.clip(-1, 1)
        rel = relative_l2(b - a, a)
        good = rel <= limit
        ok &= good
        print(
            f"{name:14s} rel_l2 {rel:.3e}  max_abs {abs(b - a).max():.3e}  "
            f"limit {limit:.0e} {'ok' if good else 'FAILED'}"
        )
    return 0 if ok else 1


def run(args):
    import imageio
    import ltx_video.pipelines.pipeline_ltx_video as P
    import torch
    from ltx_video.models.autoencoders.causal_video_autoencoder import (
        CausalVideoAutoencoder,
    )
    from ltx_video.models.transformers.symmetric_patchifier import (
        SymmetricPatchifier,
    )
    from ltx_video.models.transformers.transformer3d import Transformer3DModel
    from ltx_video.schedulers.rf import RectifiedFlowScheduler

    with open(args.spec) as f:
        spec = json.load(f)
    cond = numpy.load(args.inputs)
    dtype = getattr(torch, args.dtype)
    device = args.device
    f, h, w = (
        (spec["frames"] - 1) // 8 + 1,
        spec["height"] // 32,
        spec["width"] // 32,
    )
    vae = CausalVideoAutoencoder.from_pretrained(args.checkpoint)
    dit = Transformer3DModel.from_pretrained(args.checkpoint)
    vae, dit = vae.to(device, dtype).eval(), dit.to(device, dtype).eval()
    pipe = P.LTXVideoPipeline(
        tokenizer=None,
        text_encoder=None,
        vae=vae,
        transformer=dit,
        scheduler=RectifiedFlowScheduler.from_pretrained(args.checkpoint),
        patchifier=SymmetricPatchifier(patch_size=1),
        prompt_enhancer_image_caption_model=None,
        prompt_enhancer_image_caption_processor=None,
        prompt_enhancer_llm_model=None,
        prompt_enhancer_llm_tokenizer=None,
    )
    # The steps compiled into the runner are those of the scheduler.
    latent_shape = (1, 128, f, h, w)
    pipe.scheduler.set_timesteps(len(spec["timesteps"]), latent_shape)
    if pipe.scheduler.timesteps.tolist() != [
        float(numpy.float32(t)) for t in spec["timesteps"]
    ]:
        raise RuntimeError(f"scheduler: {pipe.scheduler.timesteps.tolist()}")
    os.makedirs(args.dir, exist_ok=True)

    def save(name, t):
        t.detach().float().cpu().numpy().astype("<f4").tofile(
            os.path.join(args.dir, name + ".f32")
        )

    # The embedding and the latent of the first frame come from the inputs.
    pictured = "first_frame" in cond
    for name in ("text_embedding", "first_frame"):
        if name in cond:
            save(name, torch.from_numpy(cond[name]))
    if pictured:
        latent = torch.from_numpy(cond["first_frame"].copy()).T.reshape(
            1, 128, 1, h, w
        )
        P.vae_encode = lambda *a, **k: latent.to(device, dtype)

    # One CPU generator for everything.
    def randn_like(x, **_):
        return torch.randn(x.shape).to(x.device, x.dtype)

    torch.randn_like = randn_like
    first = []
    randn_tensor = P.randn_tensor

    def traced_randn(shape, generator=None, device=None, dtype=None, **_):
        noise = randn_tensor(shape, generator=generator, dtype=torch.float32)
        if not first:
            first.append(True)
            save("noise", noise)
        return noise.to(device, dtype)

    P.randn_tensor = traced_randn
    step = P.LTXVideoPipeline.denoising_step
    count = [0]

    def traced_step(self, latents, noise_pred, *a, **k):
        out = step(self, latents, noise_pred, *a, **k)
        save(f"velocity_{count[0]}", noise_pred)
        save(f"latents_{count[0]}", out)
        count[0] += 1
        return out

    P.LTXVideoPipeline.denoising_step = traced_step
    decode = P.vae_decode

    def traced_decode(latents, *a, **k):
        save("vae_input", latents[0].permute(1, 2, 3, 0))
        return decode(latents, *a, **k)

    P.vae_decode = traced_decode
    torch.manual_seed(args.seed)
    item = P.ConditioningItem(
        torch.zeros(1, 3, 1, spec["height"], spec["width"]), 0, 1.0
    )
    t0 = time.time()
    with torch.no_grad():
        video = pipe(
            height=spec["height"],
            width=spec["width"],
            num_frames=spec["frames"],
            frame_rate=spec["fps"],
            prompt=None,
            negative_prompt=None,
            prompt_embeds=torch.from_numpy(cond["text_embedding"].copy()).to(
                device, dtype
            )[None],
            prompt_attention_mask=torch.from_numpy(cond["text_mask"].copy()).to(
                device
            )[None],
            negative_prompt_embeds=torch.zeros(
                1, spec["text_tokens"], 4096, device=device, dtype=dtype
            ),
            negative_prompt_attention_mask=torch.zeros(
                1, spec["text_tokens"], device=device
            ),
            num_inference_steps=len(spec["timesteps"]),
            timesteps=None,
            guidance_scale=1,
            stg_scale=0,
            rescaling_scale=1,
            generator=torch.default_generator,
            output_type="pt",
            conditioning_items=[item] if pictured else None,
            decode_timestep=spec["decode_timestep"],
            decode_noise_scale=spec["decode_noise_scale"],
            stochastic_sampling=True,
            image_cond_noise_scale=args.cond_noise
            if args.cond_noise is not None
            else spec["image_cond_noise_scale"],
            is_video=True,
            vae_per_channel_normalize=True,
            mixed_precision=False,
            enhance_prompt=False,
        ).images
    print(f"{time.time() - t0:.1f} s, {count[0]} steps, {tuple(video.shape)}")
    with open(os.path.join(args.dir, REFERENCE), "w") as out:
        json.dump({"steps": count[0], "seed": args.seed}, out)
    pixels = video[0].permute(1, 2, 3, 0).float().cpu()  # [0, 1], clamped
    save("pixels", pixels * 2 - 1)
    frames = (pixels.numpy() * 255 + 0.5).astype(numpy.uint8)
    numpy.save(os.path.join(args.dir, "frames.npy"), frames)
    imageio.mimwrite(
        os.path.join(args.dir, "reference.mp4"),
        frames,
        fps=spec["fps"],
        quality=9,
        macro_block_size=16,
    )
    return 0


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "compare":
        return compare(*sys.argv[2:])
    p = argparse.ArgumentParser()
    p.add_argument("--ltx-repo", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--inputs", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--cond-noise", type=float)
    p.add_argument("--dtype", default="float32")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    sys.path.insert(0, args.ltx_repo)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())

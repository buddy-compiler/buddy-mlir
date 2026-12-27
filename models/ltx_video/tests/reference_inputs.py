# ===- reference_inputs.py - Inputs of reference_run.py --------------------===//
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
# Encodes a prompt and an image with the official code (its preprocessing, its
# VAE encoder) and the T5 encoder of transformers, for reference_run.py.
# Writes text_embedding, text_mask and, with an image, first_frame (.npz).
#
#   python reference_inputs.py --ltx-repo LTX-Video --checkpoint C \
#     --text-encoder DIR --spec ../specs/k3_ime_512x288.json \
#     --prompt "..." --image first.png -o inputs.npz
#
# --picture takes the image as the runner compressed it (picture.f32 of
# BUDDY_LTX_DUMP_DIR): builds of x264 differ, and the model is sensitive to it.
#
# ===----------------------------------------------------------------------===//

import argparse
import json
import sys

import numpy
import torch

ENCODER_SEED = 0  # of the sample drawn from the VAE posterior


def encode_prompt(prompt, directory, tokens, device, dtype):
    from transformers import T5EncoderModel, T5Tokenizer

    tokenizer = T5Tokenizer.from_pretrained(directory, subfolder="tokenizer")
    ids = tokenizer(
        [prompt.strip()],
        padding="max_length",
        max_length=tokens,
        truncation=False,
        return_tensors="pt",
    )
    if ids.input_ids.shape[1] != tokens:
        raise ValueError(
            f"the prompt has {ids.input_ids.shape[1]} tokens, at most {tokens}"
        )
    model = T5EncoderModel.from_pretrained(
        directory, subfolder="text_encoder", torch_dtype=dtype
    ).to(device)
    with torch.no_grad():
        out = model(
            ids.input_ids.to(device),
            attention_mask=ids.attention_mask.to(device),
        )[0]
    return out[0].float().cpu().numpy(), ids.attention_mask[0].float().numpy()


def encode_pixels(pixels, checkpoint):
    # On the CPU: the sample of the posterior depends on the generator.
    from ltx_video.models.autoencoders.causal_video_autoencoder import (
        CausalVideoAutoencoder,
    )
    from ltx_video.models.autoencoders.vae_encode import vae_encode

    vae = CausalVideoAutoencoder.from_pretrained(checkpoint)
    vae = vae.float()
    torch.manual_seed(ENCODER_SEED)
    with torch.no_grad():
        latent = vae_encode(pixels.float(), vae, vae_per_channel_normalize=True)
    # [1, 128, 1, h, w] -> [h * w, 128]
    return latent[0, :, 0].flatten(1).T.float().cpu().numpy()


def main() -> int:
    p = argparse.ArgumentParser(description="LTX-Video reference inputs")
    p.add_argument("--ltx-repo", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--text-encoder", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--prompt", required=True)
    image = p.add_mutually_exclusive_group()
    image.add_argument("--image", help="the first frame, an image file")
    image.add_argument("--picture", help="the first frame, picture.f32")
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--text-dtype",
        default="float32",
        help="of the T5 encoder; the official pipeline runs it in bfloat16",
    )
    p.add_argument("-o", "--output", required=True)
    args = p.parse_args()
    sys.path.insert(0, args.ltx_repo)
    from ltx_video.inference import load_image_to_tensor_with_resize_and_crop

    with open(args.spec) as f:
        spec = json.load(f)
    height, width = spec["height"], spec["width"]
    text, mask = encode_prompt(
        args.prompt,
        args.text_encoder,
        spec["text_tokens"],
        args.device,
        getattr(torch, args.text_dtype),
    )
    tensors = {"text_embedding": text, "text_mask": mask}
    pixels = None
    if args.image:
        pixels = load_image_to_tensor_with_resize_and_crop(
            args.image, height, width
        )
    elif args.picture:
        flat = torch.from_numpy(numpy.fromfile(args.picture, "<f4"))
        pixels = flat.reshape(height, width, 3).permute(2, 0, 1)[None, :, None]
    if pixels is not None:
        tensors["first_frame"] = encode_pixels(pixels, args.checkpoint)
    numpy.savez(args.output, **tensors)
    print(f"{args.output}: {int(mask.sum())} prompt tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())

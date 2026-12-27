# ===- prepare_conditions.py - Fixed inputs of LTX-Video ------------------===//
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
# Makes conditions.bin, the inputs a packaged LTX-Video model generates from:
# the T5 embedding of the prompt, the VAE latent of the first frame, and the
# title that the runner lays over the end of the video. Runs on a development
# machine with the official code (its preprocessing and its VAE encoder), the
# T5 encoder and the checkpoint; see models/ltx_video/README.md.
#
#   python prepare_conditions.py --ltx-repo LTX-Video --checkpoint C \
#     --text-encoder DIR --spec specs/bf16_512x288.json --image first.png \
#     --prompt "..." --title "Happy New Year 2027" \
#     --subtitle "RuyiAI × Buddy Compiler" --font Montserrat-Bold.ttf \
#     -o conditions.bin
#
# The file holds no output of the denoising: only encodings of its inputs.
# Format: "LTXCOND1", header size (u64), JSON header, tensors.
#
# ===----------------------------------------------------------------------===//

import argparse
import hashlib
import json
import struct
import sys

import numpy
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ENCODER_SEED = 0  # of the sample drawn from the VAE posterior


def render_title(lines, font_path, width, height, center):
    """RGBA [height, width, 4], straight alpha: warm white text on a soft
    shadow, drawn at 4 times the size. `lines` is [(text, relative size)]."""
    scale = 4
    w, h = width * scale, height * scale
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    margin = 0.08 * w  # title-safe area
    fonts = []
    for text, size in lines:
        px = round(size * h)
        font = ImageFont.truetype(font_path, px)
        while font.getlength(text) > w - 2 * margin:
            px -= 1
            font = ImageFont.truetype(font_path, px)
        missing = font.getmask("\uffff").getbbox()
        for ch in set(text) - {" "}:
            glyph = font.getmask(ch)
            if glyph.getbbox() is None or (
                bytes(glyph) == bytes(font.getmask("\uffff")) and missing
            ):
                raise ValueError(f"{font_path} has no glyph for {ch!r}")
        fonts.append((text, font, px))
    total = sum(px * 1.35 for _, _, px in fonts)
    y = center * h - total / 2
    for text, font, px in fonts:
        draw.text((w / 2, y + px * 0.675), text, 255, font, anchor="mm")
        y += px * 1.35
    small = (width, height)
    text = numpy.asarray(mask.resize(small, Image.LANCZOS), numpy.float32) / 255
    halo = mask.filter(ImageFilter.GaussianBlur(5 * scale)).resize(small)
    edge = mask.filter(ImageFilter.GaussianBlur(1.6 * scale)).resize(small)
    shadow = numpy.maximum(
        numpy.asarray(halo, numpy.float32) / 255 * 1.6,
        numpy.asarray(edge, numpy.float32) / 255 * 1.2,
    )
    shadow = numpy.clip(shadow, 0, 0.85)
    # the text over the shadow
    alpha = text + shadow * (1 - text)
    color = numpy.array([255, 244, 214], numpy.float32)
    ink = numpy.array([4, 8, 24], numpy.float32)
    weight = numpy.where(alpha > 0, text / numpy.maximum(alpha, 1e-6), 0)
    rgb = color * weight[..., None] + ink * (1 - weight[..., None])
    rgba = numpy.concatenate((rgb, alpha[..., None] * 255), -1)
    return numpy.clip(rgba + 0.5, 0, 255).astype(numpy.uint8)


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


def encode_image(path, checkpoint, height, width, device):
    from ltx_video.inference import load_image_to_tensor_with_resize_and_crop
    from ltx_video.models.autoencoders.causal_video_autoencoder import (
        CausalVideoAutoencoder,
    )
    from ltx_video.models.autoencoders.vae_encode import vae_encode

    with Image.open(path) as image:
        if image.size != (width, height):
            print(f"note: {path} is {image.size}, resized and cropped")
    pixels = load_image_to_tensor_with_resize_and_crop(path, height, width)
    vae = CausalVideoAutoencoder.from_pretrained(checkpoint)
    vae = vae.to(device).float()
    torch.manual_seed(ENCODER_SEED)
    with torch.no_grad():
        latent = vae_encode(
            pixels.to(device).float(), vae, vae_per_channel_normalize=True
        )
    # [1, 128, 1, h, w] -> [h * w, 128]
    return latent[0, :, 0].flatten(1).T.float().cpu().numpy()


def write(path, tensors, header):
    payload = b""
    index = {}
    for name, array in tensors.items():
        payload += b"\0" * (-len(payload) % 64)
        index[name] = {
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "offset": len(payload),
        }
        payload += numpy.ascontiguousarray(array).tobytes()
    digest = hashlib.sha256(payload).hexdigest()
    header = {**header, "sha256": digest, "tensors": index}
    text = json.dumps(header, ensure_ascii=False).encode()
    with open(path, "wb") as f:
        f.write(b"LTXCOND1" + struct.pack("<Q", len(text)) + text + payload)
    return digest


def read(path):
    """The header and the tensors of a conditions file."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"LTXCOND1":
        raise ValueError(f"{path} is not a conditions file")
    size = struct.unpack("<Q", data[8:16])[0]
    header = json.loads(data[16 : 16 + size])
    payload = data[16 + size :]
    if hashlib.sha256(payload).hexdigest() != header["sha256"]:
        raise ValueError(f"{path}: SHA-256 mismatch")
    tensors = {}
    for name, t in header["tensors"].items():
        count = int(numpy.prod(t["shape"]))
        flat = numpy.frombuffer(payload, t["dtype"], count, t["offset"])
        tensors[name] = flat.reshape(t["shape"])
    return header, tensors


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description="LTX-Video fixed inputs")
    p.add_argument("--ltx-repo", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--text-encoder", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--image", help="the first frame; without it: text to video")
    p.add_argument("--prompt", required=True)
    p.add_argument("--title", default="")
    p.add_argument("--subtitle", default="")
    p.add_argument("--font", help="TrueType font of the title")
    p.add_argument(
        "--title-center",
        type=float,
        default=0.2,
        help="vertical center of the title, 0 = top, 1 = bottom",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--text-dtype",
        default="bfloat16",
        help="of the T5 encoder; the official pipeline runs it in bfloat16",
    )
    p.add_argument("-o", "--output", required=True)
    args = p.parse_args()
    sys.path.insert(0, args.ltx_repo)
    with open(args.spec) as f:
        spec = json.load(f)
    height, width = spec["height"], spec["width"]
    lines = [(args.title, 0.13), (args.subtitle, 0.065)]
    lines = [(text, size) for text, size in lines if text]
    if lines and not args.font:
        p.error("--title and --subtitle need --font")
    title = (
        render_title(lines, args.font, width, height, args.title_center)
        if lines
        else numpy.zeros((height, width, 4), numpy.uint8)
    )
    text, mask = encode_prompt(
        args.prompt,
        args.text_encoder,
        spec["text_tokens"],
        args.device,
        getattr(torch, args.text_dtype),
    )
    tensors = {"text_embedding": text, "text_mask": mask, "title": title}
    if args.image:
        tensors["first_frame"] = encode_image(
            args.image, args.checkpoint, height, width, args.device
        )
    digest = write(
        args.output,
        tensors,
        {
            "prompt": args.prompt,
            "title": args.title,
            "subtitle": args.subtitle,
            "image_sha256": file_sha256(args.image) if args.image else None,
            "checkpoint_sha256": file_sha256(args.checkpoint),
            "font_sha256": file_sha256(args.font) if args.font else None,
            "encoder_seed": ENCODER_SEED,
            "contents": "inputs only: T5 embedding of the prompt, VAE latent "
            "of the first frame, title overlay",
        },
    )
    print(f"{args.output}: {int(mask.sum())} prompt tokens, sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

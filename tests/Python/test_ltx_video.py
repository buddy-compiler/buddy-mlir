# RUN: %PYTHON %s 2>&1 | FileCheck %s

# LTX-Video: the manifest is valid, and buddy-cli gets from it to the runner.

import os
import subprocess
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
sys.path.insert(0, os.path.join(ROOT, "models/ltx_video/codegen"))
from gen_ltx_video_manifest import gen_manifest  # noqa: E402
from import_ltx_video import model_abi_marker, sample_sha256  # noqa: E402

SPEC = {
    "model_id": "ltx",
    "variant": "test",
    "frames": 9,
    "height": 32,
    "width": 64,
    "fps": 12,
    "timesteps": [1.0, 0.5],
    "image_cond_noise_scale": 0.15,
    "decode_timestep": 0.05,
    "decode_noise_scale": 0.025,
    "crf": 14,
    "weight_file": "arg0.data",
    "so_name": "m.so",
}
SECTIONS = [("dit_prepare", 8), ("dit_block", 8), ("dit_block", 8)]
SECTIONS += [("dit_final", 8), ("vae_decoder", 8), ("vae_encoder", 8)]
TEXT = [("t5_embedding", 8), ("t5_position", 8), ("t5_block", 8)]
TEXT += [("t5_block", 8), ("t5_final", 8)]


def sections(parts):
    return [
        {"stage": s, "offset": 4096 * i, "bytes": b}
        for i, (s, b) in enumerate(parts)
    ]


ABI = {
    "latent_frames": 2,
    "latent_height": 1,
    "latent_width": 2,
    "layers": 2,
    "dim": 2048,
    "text_tokens": 256,
    "params_bytes": 4096 * 6,
    "text_params_bytes": 4096 * 5,
    "params_sample_sha256": "0" * 64,
    "text_params_sample_sha256": "1" * 64,
    "model_abi_marker": "ltx_model_abi1_0",
    "text_layers": 2,
    "vocabulary": 32128,
    "latent_mean": [0.0] * 128,
    "latent_std": [1.0] * 128,
    "decode_timestep_scale": 916.0,
    "timestep_frequencies": [1.0] * 128,
    "rotary_frequencies": [1.0] * 341,
    "sections": sections(SECTIONS),
    "text_sections": sections(TEXT),
}


text = gen_manifest(SPEC, ABI, "missing_runner.so")
with tempfile.TemporaryDirectory() as d:
    with open(f"{d}/m.mlir", "w") as f:
        f.write(text)
    subprocess.run(["rax-pack", f"{d}/m.mlir", "-o", f"{d}/m.rax"], check=True)
    r = subprocess.run(
        ["buddy-cli", "--model", f"{d}/m.rax", "--output", f"{d}/o.mp4"]
        + ["--prompt", "x", "--image", "x.png"],
        capture_output=True,
        text=True,
    )
    # CHECK: run: 1 {{.*}}missing_runner.so
    print("run:", r.returncode, r.stderr.strip())

# The runner moves the inference to the A100 cores for "ime".
ime = gen_manifest({**SPEC, "ime": True}, {**ABI, "ime": True}, "r.so")
# CHECK: ai cores: True True
print(
    "ai cores:",
    'ai_cores = "spacemit_k3"' in ime,
    'ai_cores = "none"' in text,
)

# The runner compares a digest of the weights with that of the import: another
# order of the same numbers has to give another one.
with tempfile.TemporaryDirectory() as d:
    samples = []
    for name, first in (("a", b"xy"), ("b", b"yx"), ("c", b"xy")):
        with open(f"{d}/{name}", "wb") as f:
            f.write(first * 5000)
        samples.append(sample_sha256(f"{d}/{name}"))
a, b, c = samples
# CHECK: weights: True True
print("weights:", a == c, a != b)

# The model library is known by a marker. It has to differ for every difference
# in what was compiled: the specs of 512x288 and 256x256 have the same weights.
same = model_abi_marker(dict(reversed(ABI.items()))) == model_abi_marker(ABI)
changes = {
    "latent_frames": 3,
    "latent_height": 8,
    "latent_width": 8,
    "text_tokens": 128,
    "dim": 1024,
    "layers": 28,
    "ime": True,
    "params_sample_sha256": a,
    "text_params_sample_sha256": a,
}
markers = {model_abi_marker({**ABI, k: v}) for k, v in changes.items()}
markers.add(model_abi_marker(ABI))
# CHECK: marker: True True
print("marker:", same, len(markers) == len(changes) + 1)
# CHECK: manifest: True True
print(
    "manifest:",
    f'params_sample_sha256 = "{"0" * 64}"' in text,
    'model_abi_marker = "ltx_model_abi1_0"' in text,
)

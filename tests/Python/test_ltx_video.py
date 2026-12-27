# RUN: %PYTHON %s 2>&1 | FileCheck %s

# LTX-Video: the manifest and the buddy-cli options of a package with inputs
# of its own that writes a file, and the lowering of the RVV kernels. Their
# results are checked in models/ltx_video/tests.

import os
import shutil
import subprocess
import sys
import tempfile

import numpy

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
CODEGEN = os.path.join(ROOT, "models/ltx_video/codegen")
sys.path.insert(0, CODEGEN)
import ltx_ime  # noqa: E402
from gen_ltx_video_manifest import gen_manifest  # noqa: E402
from ltx_kernels import KernelSet, pack_matrix  # noqa: E402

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
    "title_frames": 4,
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


def cli(name, *args):
    r = subprocess.run(
        ["buddy-cli", *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )
    lines = (r.stderr + r.stdout).strip().splitlines() or [""]
    print(f"{name}: rc={r.returncode} {lines[0]}", flush=True)


with tempfile.TemporaryDirectory() as d:
    text = gen_manifest(SPEC, ABI, "missing_runner.so")
    plain = text.replace('    output = "file",\n', "").replace(
        '    inputs = "optional",\n', ""
    )
    for name, source in (("video", text), ("plain", plain)):
        with open(f"{d}/{name}.mlir", "w") as f:
            f.write(source)
        subprocess.run(
            ["rax-pack", f"{d}/{name}.mlir", "-o", f"{d}/{name}.rax"],
            check=True,
            capture_output=True,
        )
    video, out = ("--model", f"{d}/video.rax"), ("--output", f"{d}/o.mp4")
    # CHECK: no output: rc=1 {{.*}}needs --output
    cli("no output", *video)
    # CHECK: empty prompt: rc=1 {{.*}}--prompt is empty
    cli("empty prompt", *video, *out, "--prompt", "")
    # CHECK: audio: rc=1 {{.*}}does not support --audio
    cli("audio", *video, *out, "--audio", "x.wav")
    # CHECK: prompt: rc=1 {{.*}}missing_runner.so
    cli("prompt", *video, *out, "--prompt", "x", "--image", "x.png")
    # Without a prompt none is asked for: the run gets to the runner plugin.
    # CHECK: run: rc=1 {{.*}}missing_runner.so
    # CHECK-NOT: Prompt:
    cli("run", *video, *out)
    # CHECK: other model: rc=1 {{.*}}does not support --output
    cli("other model", "--model", f"{d}/plain.rax", *out, "--prompt", "x")
    # The other models still ask for the prompt.
    # CHECK: other prompt: rc=1 {{.*}}missing_runner.so
    cli("other prompt", "--model", f"{d}/plain.rax")

    kernels = KernelSet("t")
    kernels.get("linear", 7, 4, 128)
    kernels.get("conv3d", 2, 2, 2, 128, 48)
    kernels.get("attn_bias", 6, 100, 128, 2)
    kernels.get("attn_pair", 6, 100, 128, 2)
    kernels.get("near", 2, 3, 48, 512)
    kernels.get("gelu", 1, 128)
    with open(f"{d}/k.mlir", "w") as f:
        f.write(kernels.module())
    r = subprocess.run(
        ["buddy-opt", f"{d}/k.mlir", "-lower-affine"],
        capture_output=True,
        text=True,
    )
    # CHECK: kernels: 0 6
    print("kernels:", r.returncode, r.stdout.count("llvm.emit_c_interface"))

    # The kernels for the matrix engine of the K3 A100 cores.
    kernels = KernelSet("i", ime=True)
    kernels.get("linear", 7, 128, 128)
    kernels.get("conv3d", 2, 2, 2, 128, 48)
    kernels.get("attn", 6, 48, 256, 4)
    kernels.get("attn_bias", 6, 48, 256, 4)
    kernels.get("attn_pair", 16, 48, 256, 4)
    with open(f"{d}/i.mlir", "w") as f:
        f.write(kernels.module())
    lower = os.path.join(CODEGEN, "lower_kernels.sh")
    bins = os.path.dirname(shutil.which("buddy-opt"))
    r = subprocess.run(
        [
            "bash",
            lower,
            f"{bins}/buddy-opt",
            bins,
            f"{d}/i.mlir",
            f"{d}/i.ll",
            "8",
        ],
        capture_output=True,
        text=True,
    )
    with open(f"{d}/i.ll") as f:
        ir = f.read()
    # CHECK: ime kernels: 0 True
    print("ime kernels:", r.returncode, "@llvm.riscv.ime.vfmadot" in ir)

# The runner moves the inference to the A100 cores for "ime".
ime = gen_manifest({**SPEC, "ime": True}, {**ABI, "ime": True}, "r.so")
# CHECK: ai cores: True True
print(
    "ai cores:",
    'ai_cores = "spacemit_k3"' in ime,
    'ai_cores = "none"' in text,
)

# Two rows of bf16 weights share a word: 1.0 = 0x3F80, -2.0 = 0xC000.
w = numpy.zeros((2, 128), numpy.float32)
w[0, 0], w[1, 0] = 1.0, -2.0
# CHECK: packed: 0x3f80c000
print("packed:", hex(pack_matrix(w).view(numpy.uint32)[0, 0, 0]))
# fp16 for the matrix engine, times 2^12: 4096 = 0x6C00, -8192 = 0xF000.
w = numpy.zeros((16, 32), numpy.float32)
w[0, 0], w[1, 0] = 1.0, -2.0
# CHECK: packed fp16: 0xf0006c00
print("packed fp16:", hex(ltx_ime.pack_matrix(w).view(numpy.uint32)[0, 0, 0]))

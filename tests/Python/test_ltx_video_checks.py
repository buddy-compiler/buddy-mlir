# RUN: %PYTHON %s 2>&1 | FileCheck %s

# LTX-Video: the scripts that compare a run with its reference fail when an
# output is missing or wrong, and the layers of ltx_model.py do what those of
# PyTorch do with the weights as they are in the checkpoint.

import os
import subprocess
import sys
import tempfile

import numpy
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
TESTS = os.path.join(ROOT, "models/ltx_video/tests")


def fails(script, *args):
    r = subprocess.run(
        [sys.executable, os.path.join(TESTS, script), *args],
        capture_output=True,
    )
    return r.returncode != 0


def write(directory, names, value=1.0):
    os.makedirs(directory, exist_ok=True)
    for name in names:
        x = numpy.full(4, value, "<f4")
        x.tofile(os.path.join(directory, name))


with tempfile.TemporaryDirectory() as d:
    check = ["check", "--stage", "dit_prepare", "--dir", d]
    files = [f"{k}{i}.bin" for i in range(4) for k in ("ref", "out")]
    write(d, files)
    with open(f"{d}/shapes.txt", "w") as f:
        f.write("in 7\n" + "out 2 2\n" * 4)
    # CHECK: stage: complete False
    print("stage: complete", fails("stage_test.py", *check))
    # CHECK: stage: one wrong True
    write(d, ["out3.bin"], 1.1)
    print("stage: one wrong", fails("stage_test.py", *check))
    # CHECK: stage: no reference True
    write(d, files)
    os.remove(f"{d}/ref1.bin")
    print("stage: no reference", fails("stage_test.py", *check))

    # An output of an earlier run does not stay for the next check.
    write(d, ["out0.bin", "out7.bin"])
    make = ["make", "--stage", "t5_final", "--dir", d]
    failed = fails("stage_test.py", *make)
    left = [n for n in os.listdir(d) if n.startswith("out")]
    # CHECK: stage: made again False []
    print("stage: made again", failed, left)

with tempfile.TemporaryDirectory() as d:
    steps = 3
    names = ["text_embedding", "noise", "vae_input", "pixels"]
    names += [f"{k}_{s}" for s in range(steps) for k in ("velocity", "latents")]
    dirs = ref, run = f"{d}/ref", f"{d}/run"
    compare = ["compare", *dirs]
    for x in dirs:
        write(x, [f"{n}.f32" for n in names])
    # CHECK: compare: steps unknown True
    print("compare: steps unknown", fails("reference_run.py", *compare))
    with open(f"{ref}/reference.json", "w") as f:
        f.write(f'{{"steps": {steps}}}')
    # CHECK: compare: text only False
    print("compare: text only", fails("reference_run.py", *compare))
    # CHECK: compare: one picture True
    write(ref, ["first_frame.f32"])
    print("compare: one picture", fails("reference_run.py", *compare))
    # CHECK: compare: picture False
    write(run, ["first_frame.f32"])
    print("compare: picture", fails("reference_run.py", *compare))

    # Each tensor alone: one that is off, and values that are no numbers.
    # 1.0 is also what clip() makes of infinity.
    passed = []
    for name in [*names, "first_frame"]:
        for value in (1.06, numpy.nan, numpy.inf, -numpy.inf):
            # The limit of pixels holds for values within [-1, 1].
            wrong = 0.9 if (name, value) == ("pixels", 1.06) else value
            write(run, [f"{name}.f32"], wrong)
            if not fails("reference_run.py", *compare):
                passed.append((name, value))
        write(run, [f"{name}.f32"])
    # CHECK: compare: wrong but passed []
    print("compare: wrong but passed", passed)
    write(run, ["pixels.f32"], -1.0)
    write(ref, ["pixels.f32"], -numpy.inf)
    # CHECK: compare: infinite reference True
    print("compare: infinite reference", fails("reference_run.py", *compare))
    # CHECK: compare: zeros False
    for x in dirs:
        write(x, ["pixels.f32"], 0.0)
    print("compare: zeros", fails("reference_run.py", *compare))
    # CHECK: compare: zero reference True
    write(run, ["pixels.f32"], 1e-3)
    print("compare: zero reference", fails("reference_run.py", *compare))
    write(run, ["pixels.f32"], 0.0)
    # CHECK: compare: a step more True
    write(run, [f"velocity_{steps}.f32", f"latents_{steps}.f32"])
    print("compare: a step more", fails("reference_run.py", *compare))

sys.path.insert(0, os.path.join(ROOT, "models/ltx_video/codegen"))
import ltx_model  # noqa: E402

# conv3d and Linear take the bf16 weights without a loss. FrameConv sums the
# filters over the time and rounds the sums: to bf16 (RVV) or fp16 (IME).
g = torch.Generator().manual_seed(0)
sd = {
    "c.conv.weight": torch.randn(48, 128, 3, 3, 3, generator=g) * 0.02,
    "c.conv.bias": torch.randn(48, generator=g),
    "l.weight": torch.randn(128, 256, generator=g) * 0.06,
    "l.bias": torch.randn(128, generator=g),
}
sd = {k: v.to(torch.bfloat16) for k, v in sd.items()}
weight, bias = sd["c.conv.weight"].float(), sd["c.conv.bias"].float()


def error(got, want):
    return ((got - want).norm() / want.norm()).item()


def convolution(x, before, after):
    """nn.functional.conv3d of [F, H, W, C], the first and the last frame
    repeated `before` and `after` times."""
    x = torch.cat((*[x[:1]] * before, x, *[x[-1:]] * after))
    y = nn.conv3d(x.permute(3, 0, 1, 2)[None], weight, bias, padding=(0, 1, 1))
    return y[0].permute(1, 2, 3, 0)


nn = torch.nn.functional
video, rows = torch.randn(2, 5, 6, 128, generator=g), torch.randn(7, 256)
for ime, limit in ((False, 3e-3), (True, 3e-4)):
    ltx_model.select(ime)
    conv = error(ltx_model.Conv3d(sd, "c")(video), convolution(video, 1, 1))
    want = nn.linear(rows, sd["l.weight"].float(), sd["l.bias"].float())
    product = error(ltx_model.Linear(sd, "l")(rows), want)
    frame = ltx_model.FrameConv(sd, "c")(video[0])
    frame = error(frame, convolution(video[:1], 2, 0)[0])
    print(
        "weights:", conv < 1e-6, product < 1e-6, frame < limit, f"{frame:.1e}"
    )
# CHECK: weights: True True True
# CHECK: weights: True True True

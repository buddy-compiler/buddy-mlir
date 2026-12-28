# RUN: %PYTHON %s 2>&1 | FileCheck %s

# LTX-Video: the scripts that compare a run with its reference fail when an
# output is missing or wrong.

import os
import subprocess
import sys
import tempfile

import numpy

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

with tempfile.TemporaryDirectory() as d:
    names = ["text_embedding", "noise", "vae_input", "pixels"]
    names += [f"{k}_{s}" for s in range(8) for k in ("velocity", "latents")]
    dirs = [f"{d}/ref", f"{d}/run"]
    compare = ["compare", *dirs]
    for x in dirs:
        write(x, [f"{n}.f32" for n in names])
    # CHECK: compare: text only False
    print("compare: text only", fails("reference_run.py", *compare))
    # CHECK: compare: wrong embedding True
    write(dirs[1], ["text_embedding.f32"], 1.01)
    print("compare: wrong embedding", fails("reference_run.py", *compare))
    write(dirs[1], ["text_embedding.f32"])
    # CHECK: compare: one picture True
    write(dirs[0], ["first_frame.f32"])
    print("compare: one picture", fails("reference_run.py", *compare))
    # CHECK: compare: picture False
    write(dirs[1], ["first_frame.f32"])
    print("compare: picture", fails("reference_run.py", *compare))
    # CHECK: compare: wrong picture True
    write(dirs[1], ["first_frame.f32"], 1.01)
    print("compare: wrong picture", fails("reference_run.py", *compare))

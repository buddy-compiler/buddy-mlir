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

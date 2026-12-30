# RUN: %PYTHON %s 2>&1 | FileCheck %s

# buddy-cli --output: required by a package whose manifest says
# output = "file", an error with every other one. The runners are
# tests/Runtime/core/BuddyCliTestRunner.cpp.

import os
import shutil
import subprocess
import tempfile

MANIFEST = """rhal.module @m attributes {{
    version = "0.1.0", model_name = "m",{output}
    runner_library = "file:missing_runner.so"}} {{
  rhal.codeobj @kernels {{id = 1 : i32, kind = "host_shared_lib",
    backend = "cpu", uri = "file:m.so"}}
}}
"""


def cli(name, *args, cwd=None):
    r = subprocess.run(
        ["buddy-cli", *args],
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )
    lines = (r.stderr + r.stdout).strip().splitlines() or [""]
    print(f"{name}: rc={r.returncode} {lines[0]}", flush=True)


with tempfile.TemporaryDirectory() as d:
    for name, output in (("video", ' output = "file",'), ("plain", "")):
        with open(f"{d}/{name}.mlir", "w") as f:
            f.write(MANIFEST.format(output=output))
        subprocess.run(
            ["rax-pack", f"{d}/{name}.mlir", "-o", f"{d}/{name}.rax"],
            check=True,
        )
    video, plain = ("--model", f"{d}/video.rax"), ("--model", f"{d}/plain.rax")
    out, prompt = ("--output", f"{d}/o.mp4"), ("--prompt", "x")
    # CHECK: no output: rc=1 {{.*}}needs --output
    cli("no output", *video, *prompt)
    # CHECK: audio: rc=1 {{.*}}does not support --audio
    cli("audio", *video, *out, "--audio", "x.wav")
    # CHECK: interactive: rc=1 {{.*}}does not support --interactive
    cli("interactive", *video, *out, "--interactive")
    # CHECK: perplexity: rc=1 {{.*}}does not support --perplexity
    cli("perplexity", *video, *out, "--perplexity", "ids.txt")
    # Accepted: the run gets to the runner plugin.
    # CHECK: output: rc=1 {{.*}}missing_runner.so
    cli("output", *video, *out, *prompt)
    # CHECK: other model: rc=1 {{.*}}does not support --output
    cli("other model", *plain, *out, *prompt)
    # CHECK: no model: rc=2 {{.*}}--output needs --model
    cli("no model", "--model-so", "m.so", *out, *prompt)
    # CHECK: unchanged: rc=1 {{.*}}missing_runner.so
    cli("unchanged", *plain, *prompt)

    bin_dir = os.path.dirname(os.path.realpath(shutil.which("buddy-cli")))
    v1, v2 = (
        ("--runner-so", f"{bin_dir}/buddy-cli-test-runner-v{v}.so")
        for v in (1, 2)
    )
    # The runner gets the path as given and runs in the caller's directory.
    os.mkdir(f"{d}/caller")
    # CHECK: absolute: rc=0 v2 prompt=x output=/abs/o.mp4
    cli("absolute", *video, *v2, *prompt, "--output", "/abs/o.mp4")
    # CHECK: relative: rc=0 v2 prompt=x output=sub/o.mp4
    relative = ("--output", "sub/o.mp4")
    cli("relative", *video, *v2, *prompt, *relative, cwd=f"{d}/caller")
    # CHECK: written: sub/o.mp4
    print(
        "written:",
        *(
            os.path.relpath(os.path.join(root, f), f"{d}/caller")
            for root, _, files in os.walk(f"{d}/caller")
            for f in files
        ),
        flush=True,
    )
    # Both versions of the plugin interface run other models; a model that
    # writes a file needs a runner that knows RunConfig::outputPath.
    # CHECK: plain v1: rc=0 v1 prompt=x
    cli("plain v1", *plain, *v1, *prompt)
    # CHECK: plain v2: rc=0 v2 prompt=x output={{$}}
    cli("plain v2", *plain, *v2, *prompt)
    # CHECK: file v1: rc=1 {{.*}}buddy_create_inference_runner_v2
    cli("file v1", *video, *v1, *out, *prompt)

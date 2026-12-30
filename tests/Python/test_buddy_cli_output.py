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
    text_runner, file_runner, draft_runner = (
        ("--runner-so", f"{bin_dir}/buddy-cli-test-runner-{kind}.so")
        for kind in ("text", "file", "draft")
    )
    # The runner gets the path as given and runs in the caller's directory.
    os.mkdir(f"{d}/caller")
    # CHECK: absolute: rc=0 file prompt=x output=/abs/o.mp4
    cli("absolute", *video, *file_runner, *prompt, "--output", "/abs/o.mp4")
    # CHECK: relative: rc=0 file prompt=x output=sub/o.mp4
    relative = ("--output", "sub/o.mp4")
    cli("relative", *video, *file_runner, *prompt, *relative, cwd=f"{d}/caller")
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
    # The manifest says which of the two kinds of runners is needed.
    # CHECK: text: rc=0 text prompt=x
    cli("text", *plain, *text_runner, *prompt)
    # CHECK: not a file runner: rc=1 {{.*}}buddy_create_file_output_runner_v1
    cli("not a file runner", *video, *text_runner, *out, *prompt)
    # CHECK: not a text runner: rc=1 {{.*}}buddy_create_inference_runner_v1
    cli("not a text runner", *plain, *file_runner, *prompt)

    drafts = ("--draft-tokens", "2")
    # CHECK: v2 default: rc=0 draft prompt=x tokens=0
    cli("v2 default", *plain, *draft_runner, *prompt)
    # CHECK: v2 drafts: rc=0 draft prompt=x tokens=2
    cli("v2 drafts", *plain, *draft_runner, *prompt, *drafts)
    # CHECK: v1 rejects drafts: rc=1 {{.*}}--draft-tokens requires a v2 inference runner
    cli("v1 rejects drafts", *plain, *text_runner, *prompt, *drafts)
    # CHECK: file rejects drafts: rc=1 {{.*}}this model does not support --draft-tokens
    cli("file rejects drafts", *video, *file_runner, *out, *prompt, *drafts)
    # CHECK: builtin rejects drafts: rc=1 {{.*}}--draft-tokens requires a v2 inference runner
    cli("builtin rejects drafts", "--model-so", "m.so", *prompt, *drafts)
    # CHECK: perplexity rejects drafts: rc=1 {{.*}}--draft-tokens cannot be combined with --perplexity
    cli(
        "perplexity rejects drafts",
        *plain,
        *draft_runner,
        *drafts,
        "--perplexity",
        "ids.txt",
    )

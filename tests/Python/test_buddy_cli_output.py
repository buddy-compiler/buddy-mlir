# RUN: %PYTHON %s 2>&1 | FileCheck %s

# buddy-cli --output: required by a package whose manifest says
# output = "file", an error with every other one.

import subprocess
import tempfile

MANIFEST = """rhal.module @m attributes {{
    version = "0.1.0", model_name = "m",{output}
    runner_library = "file:missing_runner.so"}} {{
  rhal.codeobj @kernels {{id = 1 : i32, kind = "host_shared_lib",
    backend = "cpu", uri = "file:m.so"}}
}}
"""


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
    # Accepted: the run gets to the runner plugin.
    # CHECK: output: rc=1 {{.*}}missing_runner.so
    cli("output", *video, *out, *prompt)
    # CHECK: other model: rc=1 {{.*}}does not support --output
    cli("other model", *plain, *out, *prompt)
    # CHECK: no model: rc=2 {{.*}}--output needs --model
    cli("no model", "--model-so", "m.so", *out, *prompt)
    # CHECK: unchanged: rc=1 {{.*}}missing_runner.so
    cli("unchanged", *plain, *prompt)

# RUN: %PYTHON %s

"""Exercise the MMS build entry point and the packaged MMS synthesis ABI."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(os.environ["BUDDY_SRC_ROOT"])
spec_path = root / "models/mms/specs/f32.json"
spec = json.loads(spec_path.read_text())

with tempfile.TemporaryDirectory() as directory:
    directory = str(Path(directory).resolve())
    result = subprocess.run(
        [
            sys.executable,
            str(root / "tools/buddy-codegen/build_model.py"),
            "--spec",
            str(spec_path),
            "--build-dir",
            "build",
            "--dry-run",
        ],
        cwd=directory,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "-DBUDDY_BUILD_MMS_MODEL=ON" in result.stderr
    assert f"-DBUDDY_MMS_SPEC={spec_path}" in result.stderr
    assert "-DBUDDY_MMS_MODEL_PATH=" in result.stderr.split()
    local = subprocess.run(
        [*result.args, "--local-model", str(spec_path.parent)],
        cwd=directory,
        text=True,
        capture_output=True,
        check=True,
    )
    assert f"-DBUDDY_MMS_MODEL_PATH={spec_path.parent}" in local.stderr
    assert f"--build {directory}/build --target mms_rax" in result.stderr

module_spec = importlib.util.spec_from_file_location(
    "gen_mms_manifest", root / "models/mms/codegen/gen_mms_manifest.py"
)
generator = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(generator)
manifest = generator.gen_manifest(spec, "mms_runner.so")
for attribute, value in (
    ("max_seq_len", spec["max_seq_len"]),
    ("flow_size", spec["flow_size"]),
    ("params_size", spec["params_size"]),
    ("audio_rate", 256),
    ("sample_rate", 16000),
    ("audio_buffer_size", spec["max_seq_len"] * 256),
):
    assert f'{attribute} = "{value}"' in manifest, attribute
assert "tensor<1x192x30xf32>" in manifest
assert "tensor<1x7680xf32>" in manifest
assert 'vocab_uri = "file:vocab.json"' in manifest
assert 'uri = "file:text.data"' in manifest
assert "tensor<13945627xf32>" in manifest
for stage in ("encoder", "duration", "flow", "speech"):
    assert f"rhal.func @mms_{stage} " in manifest
assert "tensor<1x2x512xi64>" in manifest
assert "tensor<1x193x96xf32>" in manifest
assert "tensor<1x24576xf32>" in manifest
assert 'runner_library = "file:mms_runner.so"' in manifest
with_dependencies = generator.gen_manifest(
    spec,
    "mms_runner.so",
    ["libomp.so", "file:libmlir_c_runner_utils.so"],
    version="1.2.3",
)
assert 'version = "1.2.3"' in with_dependencies
assert 'uri = "file:libomp.so"' in with_dependencies
assert 'uri = "file:libmlir_c_runner_utils.so"' in with_dependencies
assert "@runtime_dep_1 {id = 2 : i32" in with_dependencies
assert "@runtime_dep_2 {id = 3 : i32" in with_dependencies
manifest_cli = subprocess.run(
    [
        sys.executable,
        str(root / "models/mms/codegen/gen_mms_manifest.py"),
        "--spec",
        str(spec_path),
        "--version",
        "1.2.3",
        "--dep-shared-lib",
        "libomp.so",
        "--dep-shared-lib",
        "file:libmlir_c_runner_utils.so",
    ],
    text=True,
    capture_output=True,
    check=True,
)
assert manifest_cli.stdout == with_dependencies

server_manifest = generator.gen_manifest(
    spec, "mms_runner.so", model_library="mms_server.so"
)
assert 'model_library = "file:mms_server.so"' in server_manifest
assert "model_library" not in manifest
server_cli = subprocess.run(
    [
        sys.executable,
        str(root / "models/mms/codegen/gen_mms_manifest.py"),
        "--spec",
        str(spec_path),
        "--model-library",
        "mms_server.so",
    ],
    text=True,
    capture_output=True,
    check=True,
)
assert server_cli.stdout == server_manifest

# A second input length must change both the runtime metadata and the ABI.
short_spec = dict(spec, max_seq_len=7, max_tokens=3)
short_manifest = generator.gen_manifest(short_spec, "mms_runner.so")
assert 'max_seq_len = "7"' in short_manifest
assert 'audio_buffer_size = "1792"' in short_manifest
assert "tensor<1x2x3xi64>" in short_manifest
assert "tensor<1x192x7xf32>" in short_manifest
assert "tensor<1x1792xf32>" in short_manifest

for changes in (
    {"max_seq_len": 0},
    {"max_tokens": 0},
    {"max_tokens": 2},
    {"max_tokens": 4097},
    {"speech_window": 4097},
    {"flow_window": 4097},
    {"speech_window": 26},
    {"flow_window": 64},
    {"duration_params": -1},
    {"flow_size": -1},
    {"params_size": 0},
    {"sample_rate": 22050},
    {"sample_rate": 16000.0},
    {"upsample_rates": []},
    {"upsample_rates": [8, 8, 0, 2]},
):
    try:
        generator.gen_manifest(dict(spec, **changes), "mms_runner.so")
    except ValueError:
        pass
    else:
        raise AssertionError(f"accepted invalid MMS dimensions: {changes}")

print("MMS build entry point, manifest ABI and invalid dimensions: PASS")

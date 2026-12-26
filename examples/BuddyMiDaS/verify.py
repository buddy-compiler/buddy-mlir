# ===- verify.py - Check compiled MiDaS tensors against PyTorch -----------===#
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
# ===--------------------------------------------------------------------===#

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from import_midas import config_header, prepare_model
from midas_model import (
    INPUT_SHAPE,
    OUTPUTS,
    WEIGHTS_SHA256,
    MiDaSFeatures,
    load_model,
)


def verify_parameters(directory, model):
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        manifest["checkpoint_sha256"] != WEIGHTS_SHA256
        or manifest["dtype"] != "<f4"
    ):
        raise ValueError("Expected MiDaS v2.1 Small FP32 parameters")
    if manifest["layout"] != "row-major":
        raise ValueError("Unexpected parameter layout")
    # The captured graph omits unused parameters. Consume each name at most
    # once and check the bytes against the prepared checkpoint.
    state = model.state_dict()
    digest = hashlib.sha256()
    with (directory / "params.bin").open("rb") as stream:
        for entry in manifest["parameters"]:
            name = entry["name"]
            tensor = state.pop(name, None)
            if tensor is None:
                raise ValueError(f"Unknown or duplicate parameter {name}")
            expected = tensor.contiguous().numpy()
            if (
                expected.dtype != np.dtype("<f4")
                or entry["shape"] != list(expected.shape)
                or entry["offset_bytes"] != stream.tell()
                or entry["nbytes"] != expected.nbytes
            ):
                raise ValueError(f"Invalid parameter metadata for {name}")
            data = stream.read(expected.nbytes)
            if (
                data != expected.tobytes()
                or hashlib.sha256(data).hexdigest() != entry["sha256"]
            ):
                raise ValueError(f"Invalid parameter data for {name}")
            digest.update(data)
        if stream.tell() != manifest["nbytes"] or stream.read(1):
            raise ValueError("Unexpected parameters file length")
    if digest.hexdigest() != manifest["sha256"]:
        raise ValueError("Packed parameters checksum mismatch")
    # A reordered or shortened pack can still have consistent hashes.
    if (directory / "midas-config.h").read_text() != config_header(manifest):
        raise ValueError("Parameter manifest does not match the compiled graph")
    return manifest


def compare(name, actual, expected, atol=1e-4, rtol=1e-3):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError(f"{name} shape or dtype mismatch")
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError(f"{name} contains non-finite values")
    reference = expected.astype(np.float64)
    error = np.abs(actual - reference)
    index = np.unravel_index(error.argmax(), error.shape)
    print(
        f"{name} {actual.shape} max_abs={error.max():.8g} at {list(map(int, index))} mean_abs={error.mean():.8g}"
    )
    np.testing.assert_allclose(
        actual, reference, atol=atol, rtol=rtol, err_msg=name
    )


def check_network(directory, manifest, references):
    outputs = manifest["outputs"]
    if tuple(item["name"] for item in outputs) != OUTPUTS:
        raise ValueError("Unexpected output names or order")
    for spec, reference in zip(outputs, references, strict=True):
        name = spec["name"]
        layout = "NCHW" if reference.ndim == 4 else "NHW"
        if (
            spec["layout"] != layout
            or spec["dtype"] != "<f4"
            or spec["shape"] != list(reference.shape)
        ):
            raise ValueError(f"Invalid output metadata for {name}")
        path = directory / f"{name}.bin"
        if path.stat().st_size != reference.numel() * reference.element_size():
            raise ValueError(f"Unexpected output length for {name}")
        data = np.fromfile(path, dtype="<f4")
        compare(name, data.reshape(reference.shape), reference.numpy())


def run_network(runner, params, image, directory):
    path = directory / "input.bin"
    image.tofile(path)
    command = [runner, params, path, directory, "--features"]
    subprocess.run(command, check=True)
    # Neither truncated inputs nor truncated weights may reach the MLIR entry.
    for index in (1, 2):
        invalid = command.copy()
        invalid[index] = directory / "short.bin"
        invalid[index].write_bytes(b"\0" * 4)
        result = subprocess.run(invalid, capture_output=True, text=True)
        if result.returncode != 1 or "wrong length" not in result.stderr:
            raise AssertionError("Expected a tensor length error")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(
        description="Check all nine MiDaS network results"
    )
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument(
        "--input",
        type=Path,
        help="Normalized FP32 NCHW .npy file (default: ramp)",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runner", type=Path, help="Run the native executable")
    source.add_argument(
        "--outputs", type=Path, help="Check files produced with --features"
    )
    args = parser.parse_args()

    torch.set_num_threads(1)
    if args.input:
        image = np.load(args.input, allow_pickle=False)
    else:
        image = np.linspace(
            -2, 2, math.prod(INPUT_SHAPE), dtype=np.float32
        ).reshape(INPUT_SHAPE)
    if image.shape != INPUT_SHAPE or image.dtype != np.dtype("<f4"):
        raise ValueError("Expected a 1x3x256x256 FP32 input")

    model, _ = load_model(args.model_dir)
    references = MiDaSFeatures(model).eval()(torch.from_numpy(image))
    # Preparation replaces modules in place, so compute the reference first.
    manifest = verify_parameters(args.artifacts, prepare_model(model))
    if manifest["input"] != {
        "shape": list(INPUT_SHAPE),
        "layout": "NCHW",
        "dtype": "<f4",
    }:
        raise ValueError("Invalid input metadata")
    with tempfile.TemporaryDirectory() as temp:
        directory = args.outputs or Path(temp)
        if args.runner:
            run_network(
                args.runner.resolve(),
                args.artifacts / "params.bin",
                image,
                directory,
            )
        check_network(directory, manifest, references)


if __name__ == "__main__":
    main()

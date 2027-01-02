# ===- import_midas.py - Compile MiDaS Small    --------------------------===#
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
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from midas_model import (
    INPUT_SHAPE,
    OUTPUTS,
    WEIGHTS_SHA256,
    MiDaSFeatures,
    load_model,
)
from torch import nn


class FrozenBatchNorm(nn.Module):
    """Precompute the scale and shift used by CPU BatchNorm in eval mode."""

    def __init__(self, bn):
        super().__init__()
        scale = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
        shift = torch.addcmul(bn.bias, -bn.running_mean, scale)
        self.register_buffer("scale", scale.reshape(1, -1, 1, 1))
        self.register_buffer("shift", shift.reshape(1, -1, 1, 1))

    def forward(self, x):
        return x * self.scale + self.shift


def _panels(channels, pixels):
    """Split wide FP32 dot products into CPU GEMM reduction panels."""
    # The smaller spatial maps fit wider panels. Balance the last two
    # panels on those maps and when the split would leave just one tail.
    width = 256 if pixels <= 64 else 192
    full, tail = divmod(channels, width)
    sizes = [width] * full
    if tail:
        if full == 1 or width == 256:
            half = (width + tail) // 2
            sizes[-1:] = [half, width + tail - half]
        else:
            sizes.append(tail)
    return sizes


def _project(x, weight):
    """Accumulate the two-column tail of a six-column CPU GEMM separately."""
    n, channels, h, w = x.shape
    if weight.shape[0] % 6 != 2 or channels % 2:
        return F.conv2d(x, weight)
    products = x.unsqueeze(1) * weight[-2:].unsqueeze(0)
    # Sum even and odd channels separately before combining the two lanes.
    pairs = products.reshape(n, 2, channels // 2, 2, h, w)
    tail = pairs.sum(2).sum(2)
    if weight.shape[0] == 2:
        return tail
    return torch.cat((F.conv2d(x, weight[:-2]), tail), dim=1)


class PointwiseConv(nn.Module):
    """Accumulate the bias with the first panel of a blocked projection."""

    def __init__(self, conv):
        super().__init__()
        self.weight = conv.weight
        self.bias = conv.bias

    def forward(self, x):
        _, channels, h, w = x.shape
        pixels = h * w
        outputs = self.weight.shape[0]
        # At small spatial sizes the CPU reference groups eight six-column
        # tiles per panel and balances the final two panels. Full tiles can
        # share one convolution since each output is independent.
        panel = 8 * 6
        remainder = outputs % panel
        if (
            self.bias is None
            and pixels <= 64
            and outputs > panel
            and remainder > panel // 2
        ):
            last = (panel + remainder) // 2
            weights = self.weight.split([outputs - last, last], 0)
        else:
            weights = (self.weight,)

        project = _project if self.bias is None else F.conv2d
        sizes = _panels(channels, pixels) if channels > 256 else None
        inputs = x.split(sizes, 1) if sizes else (x,)
        columns = []
        for weight in weights:
            slices = weight.split(sizes, 1) if sizes else (weight,)
            parts = [project(a, b) for a, b in zip(inputs, slices)]
            # The CPU GEMM adds the bias to the first partial dot
            # product, then accumulates the remaining panels into it.
            if self.bias is not None:
                parts[0] = parts[0] + self.bias[None, :, None, None]
            columns.append(sum(parts[1:], parts[0]))
        return torch.cat(columns, dim=1) if len(columns) > 1 else columns[0]


def bilinear_2x(x, *, scale_factor, mode, align_corners):
    """Expand the two bilinear kernels used by the fixed MiDaS decoder."""
    if scale_factor != 2 or mode != "bilinear":
        raise ValueError("Expected 2x bilinear upsampling")

    def axis(n):
        index = torch.arange(2 * n, device=x.device).to(x.dtype)
        if align_corners:
            pos = index * ((n - 1) / (2 * n - 1))
        else:
            pos = ((index + 0.5) * 0.5 - 0.5).clamp(min=0)
        lo = pos.to(torch.int64)
        return lo, (lo + 1).clamp(max=n - 1), pos - lo

    h, w = x.shape[-2:]
    top, bottom, dy = axis(h)
    left, right, dx = axis(w)
    dy = dy.reshape(-1, 1)

    def sample(row, col):
        return torch.ops.aten._unsafe_index(
            x, [None, None, row.reshape(-1, 1), col]
        )

    tl, tr = sample(top, left), sample(top, right)
    bl, br = sample(bottom, left), sample(bottom, right)
    # The reference CPU kernel combines the two axis weights first when
    # the sum of the output height and width is at most 128.
    # Keep the products on the left for multiply-add contraction.
    if 2 * (h + w) <= 128:
        lower = br * (dy * dx) + bl * (dy * (1 - dx))
        return tl * ((1 - dy) * (1 - dx)) + (tr * ((1 - dy) * dx) + lower)
    upper = tl * (1 - dx) + tr * dx
    lower = bl * (1 - dx) + br * dx
    return upper * (1 - dy) + lower * dy


def prepare_model(model):
    """Specialize evaluation for the fixed FP32 network before capture."""
    for name, layer in list(model.named_modules()):
        if isinstance(layer, nn.BatchNorm2d):
            model.set_submodule(name, FrozenBatchNorm(layer))
        elif (
            isinstance(layer, nn.Conv2d)
            and layer.kernel_size == (1, 1)
            and layer.stride == (1, 1)
            and layer.padding == (0, 0)
            and layer.groups == 1
            # A single output uses the bias as the initial accumulator.
            and layer.out_channels > 1
        ):
            model.set_submodule(name, PointwiseConv(layer))
    return MiDaSFeatures(model).eval()


def _pack_parameters(path, model, params):
    names = {v.data_ptr(): k for k, v in model.state_dict().items()}
    entries = []
    digest = hashlib.sha256()
    with path.open("wb") as stream:
        for param in params:
            data = param.detach().contiguous().numpy()
            if data.dtype != np.dtype("<f4"):
                raise TypeError("MiDaS requires little-endian FP32 parameters")
            entries.append(
                {
                    "name": names[param.data_ptr()],
                    "shape": list(data.shape),
                    "offset_bytes": stream.tell(),
                    "nbytes": data.nbytes,
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
            digest.update(data)
            data.tofile(stream)
    return {
        "dtype": "<f4",
        "layout": "row-major",
        "checkpoint_sha256": WEIGHTS_SHA256,
        "parameters": entries,
        "sha256": digest.hexdigest(),
        "nbytes": path.stat().st_size,
    }


@torch.no_grad()
def export_model(model, directory):
    """Emit the network, packed entry point, and their shared tensor metadata."""
    from buddy.compiler.frontend import DynamoCompiler
    from buddy.compiler.graph import GraphDriver
    from buddy.compiler.graph.transform import simply_fuse
    from buddy.compiler.ops import tosa
    from torch._inductor.decomposition import decompositions

    directory.mkdir(parents=True, exist_ok=True)
    network = prepare_model(model)
    image = torch.zeros(INPUT_SHAPE)
    # EfficientNet initializes its static SAME padding on the first call.
    outputs = network(image)
    compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=decompositions,
    )
    # Scope the decomposition to this export. The default Inductor
    # decomposition evaluates a + (b - a) * t, changing FP32 rounding.
    # The output head caches the function when the model is constructed.
    with (
        patch.object(F, "interpolate", bilinear_2x),
        patch.object(model.scratch.output_conv[1], "interp", bilinear_2x),
    ):
        (graph,) = compiler.importer(network, image)
    graph.fuse_ops([simply_fuse])
    driver = GraphDriver(graph)
    (subgraph,) = driver.subgraphs
    subgraph.lower_to_top_level_ir()
    (directory / "subgraph0.mlir").write_text(str(subgraph._imported_module))
    (directory / "forward.mlir").write_text(
        str(driver.construct_main_graph(True))
    )

    manifest = _pack_parameters(
        directory / "params.bin", network, compiler.imported_params[graph]
    )
    manifest["input"] = {
        "shape": list(INPUT_SHAPE),
        "layout": "NCHW",
        "dtype": "<f4",
    }
    manifest["outputs"] = [
        {
            "name": name,
            "shape": list(t.shape),
            "dtype": "<f4",
            "layout": "NCHW" if t.ndim == 4 else "NHW",
        }
        for name, t in zip(OUTPUTS, outputs, strict=True)
    ]
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    (directory / "midas-config.h").write_text(config_header(manifest))


def config_header(manifest):
    """Record the ordered tensor metadata alongside the runner's shapes."""
    entries = json.dumps(manifest["parameters"], sort_keys=True).encode()
    lines = [
        f"// Parameter metadata SHA-256 {hashlib.sha256(entries).hexdigest()}",
        f"constexpr int64_t PARAMETER_COUNT = {manifest['nbytes'] // 4};",
        "constexpr FeatureSpec FEATURES[] = {",
    ]
    for feature in manifest["outputs"][:-1]:
        dims = ", ".join(map(str, feature["shape"]))
        lines.append(f'  {{"{feature["name"]}.bin", {{{dims}}}}},')
    return "\n".join([*lines, "};", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compile MiDaS v2.1 Small")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, _ = load_model(args.model_dir)
    export_model(model, args.output_dir)

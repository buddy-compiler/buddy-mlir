# ===- midas_model.py - MiDaS v2.1 Small on CPU --------------------------===#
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

import hashlib
import sys
from unittest.mock import patch

import torch
from torch import nn

CHECKPOINT = "midas_v21_small_256.pt"
WEIGHTS_SHA256 = (
    "70d6b9c891758c67f974a6097fb0c608c7ee67fb81ac3e5588847d5596d56fca"
)
INPUT_SHAPE = (1, 3, 256, 256)
ENCODER = ("layer1", "layer2", "layer3", "layer4")
FUSION = ("refinenet4", "refinenet3", "refinenet2", "refinenet1")
OUTPUTS = ENCODER + FUSION + ("inverse_depth",)


def load_model(directory):
    """Load the official model and its square input transform offline."""
    weights = directory / CHECKPOINT
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError(f"Unexpected SHA-256 for {CHECKPOINT}")

    with patch.object(sys, "path", [str(directory / "MiDaS"), *sys.path]):
        from midas.model_loader import load_model as load_midas

    # MiDaS normally fetches the backbone from the default Hub branch.
    hub_load = torch.hub.load

    def load_backbone(repo, name, **kwargs):
        if (repo, name) != (
            "rwightman/gen-efficientnet-pytorch",
            "tf_efficientnet_lite3",
        ) or kwargs != {"pretrained": False, "exportable": True}:
            raise ValueError("Unexpected MiDaS backbone request")
        return hub_load(
            str(directory / "gen-efficientnet-pytorch"),
            name,
            source="local",
            **kwargs,
        )

    with patch.object(torch.hub, "load", load_backbone):
        model, transform, width, height = load_midas(
            torch.device("cpu"),
            str(weights),
            "midas_v21_small_256",
            optimize=False,
            square=True,
        )
    if (height, width) != INPUT_SHAPE[-2:]:
        raise ValueError("Unexpected MiDaS input size")
    return model.eval(), transform


class MiDaSFeatures(nn.Module):
    """Expose the encoder and fusion tensors from the original forward pass."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.features = {}
        for name in ENCODER + FUSION:
            parent = model.pretrained if name in ENCODER else model.scratch
            getattr(parent, name).register_forward_hook(self._record(name))

    def _record(self, name):
        def hook(module, args, result):
            self.features[name] = result

        return hook

    def forward(self, image):
        depth = self.model(image)
        return tuple(self.features[name] for name in ENCODER + FUSION) + (
            depth,
        )

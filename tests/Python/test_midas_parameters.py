# RUN: %PYTHON -B %s
#
# A manifest can have valid byte ranges and hashes but still describe
# different tensors from those in the prepared network.

import json
import os
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

import torch
from numpy.testing import assert_raises_regex

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples" / "BuddyMiDaS")
)
from import_midas import _pack_parameters, config_header  # noqa: E402
from verify import verify_parameters  # noqa: E402

with tempfile.TemporaryDirectory() as temp:
    directory = Path(temp)
    model = torch.nn.ParameterList([torch.zeros(2, 2), torch.zeros(2, 2)])
    manifest = _pack_parameters(directory / "params.bin", model, model)
    manifest["outputs"] = []
    (directory / "midas-config.h").write_text(config_header(manifest))
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest))
    verify_parameters(directory, model)

    path.write_text(json.dumps(dict(manifest, layout="column-major")))
    with assert_raises_regex(ValueError, "layout"):
        verify_parameters(directory, model)

    for change in ({"name": "0"}, {"name": "missing"}, {"shape": [4]}):
        invalid = deepcopy(manifest)
        invalid["parameters"][1].update(change)
        path.write_text(json.dumps(invalid))
        with assert_raises_regex(ValueError, "parameter"):
            verify_parameters(directory, model)

    # Swapping two equal tensors keeps all file and per-tensor hashes valid.
    swapped = deepcopy(manifest)
    for entry, name in zip(swapped["parameters"], ("1", "0"), strict=True):
        entry["name"] = name
    path.write_text(json.dumps(swapped))
    with assert_raises_regex(ValueError, "compiled graph"):
        verify_parameters(directory, model)

    path.write_text(json.dumps(manifest))
    with torch.no_grad():
        model[0].fill_(1)
    with assert_raises_regex(ValueError, "data"):
        verify_parameters(directory, model)

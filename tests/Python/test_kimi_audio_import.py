# RUN: %PYTHON %s | FileCheck %s
"""Exercise fresh import and graph-only rebuild with a tiny real traced model."""

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

torch.set_num_threads(1)
source = (
    Path(__file__).resolve().parents[2]
    / "models/kimi_audio/codegen/import_kimi_audio.py"
)
module_spec = importlib.util.spec_from_file_location("kimi_import_test", source)
importer = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(importer)
config = {
    "hidden_size": 128,
    "vocab_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_hidden_layers": 1,
    "kimia_mimo_layers": 1,
    "kimia_mimo_transformer_from_layer_index": 0,
    "intermediate_size": 128,
}
loaded = []


def initialize(_path, core, _dtype, _precision):
    loaded.append(True)
    with torch.no_grad():
        for param in core.parameters():
            param.fill_(1 if param.dtype == torch.int8 else 0.01)


importer.load_kimi_weights = initialize
with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    (root / "config.json").write_text(json.dumps(config))
    core = importer.KimiAudioCore(config, "w8a16")
    spec = {
        "precision": "w8a16",
        "max_seq_len": 4,
        "max_cache_len": 32,
        "kv_cache": True,
        "weight_pack_panel": 64,
        "decode_gqa": True,
        "params_i8_size": sum(
            p.numel() for p in core.parameters() if p.dtype == torch.int8
        ),
        "params_size": sum(
            p.numel() for p in core.parameters() if p.dtype != torch.int8
        ),
    }
    path = root / "spec.json"
    path.write_text(json.dumps(spec))
    os.environ["KIMI_AUDIO_MODEL_PATH"] = str(root)
    output = root / "export"
    sys.argv = [
        str(source),
        "--spec",
        str(path),
        "--output-dir",
        str(output),
        "--reuse-existing-weights",
    ]
    importer.main()
    assert len(loaded) == 1
    packed = (output / "packed/arg1.data").read_bytes()
    graphs = [
        (output / name).read_text()
        for name in ("subgraph0.mlir", "decode_subgraph0.mlir")
    ]
    assert all("buddy.packed_panel = 64" in graph for graph in graphs)
    assert graphs[1].count("affine.parallel") == 2
    stamps = [(output / f"arg{i}.data").stat().st_mtime_ns for i in (0, 1)]
    importer.main()
    assert len(loaded) == 1
    assert (output / "packed/arg1.data").read_bytes() == packed
    assert [
        (output / f"arg{i}.data").stat().st_mtime_ns for i in (0, 1)
    ] == stamps
    assert [
        (output / name).read_text()
        for name in ("subgraph0.mlir", "decode_subgraph0.mlir")
    ] == graphs
    metadata = output / "weights-layout.json"
    data = json.loads(metadata.read_text())
    data["parameters"][0]["name"] = "invalid"
    metadata.write_text(json.dumps(data))
    try:
        importer.main()
    except RuntimeError as error:
        assert "parameter map" in str(error)
    else:
        raise AssertionError("stale parameter map accepted")
print("fresh import, cached rebuild and stale-cache rejection: PASS")
# CHECK: fresh import, cached rebuild and stale-cache rejection: PASS

# REQUIRES: transformers-qwen4
# RUN: %PYTHON %s 2>&1 | FileCheck %s

"""Check the opt-in graph export and its shared parameter layout."""

import json
import re
import sys
from filecmp import cmp
from pathlib import Path
from tempfile import TemporaryDirectory

FIXTURES = Path(__file__).resolve().parent / "Inputs/qwen4"
sys.path.insert(0, str(FIXTURES))
import toy  # noqa: E402

with TemporaryDirectory() as temp:
    work = Path(temp)
    baseline = toy.import_toy(work, "baseline")
    verify = toy.import_toy(work, "verify", 3)
    for name in (
        "arg0-w4g32-f32.data",
        "arg0-w4g32-q4.data",
        "ngram-q8.data",
        ".buddy_weights_manifest.json",
        ".qwen4_ngram_source.json",
        "forward_prefill-w4g32.mlir",
        "forward_decode-w4g32.mlir",
        "subgraph0_prefill-w4g32.mlir",
        "subgraph0_decode-w4g32.mlir",
    ):
        assert cmp(baseline / name, verify / name, shallow=False), name
    abi = json.loads((verify / "qwen4_abi.json").read_text())
    original = json.loads((baseline / "qwen4_abi.json").read_text())
    forward = abi.pop("forward_verify")
    commit = abi.pop("commit")
    assert abi == original
    assert set(forward["inputs"]) == {
        "input_ids",
        "cache_position",
        "ngram",
        *range(len(abi["states"])),
    }
    assert {-1, "hidden", 7, 8} <= set(forward["results"])
    assert set(commit["gdr"]) == {"1", "3", "6"}
    assert set(commit["conv"]) == {"0", "2", "4", "5"}
    mlir = (verify / "subgraph0_verify-w4g32.mlir").read_text()
    calls = re.findall(r"\bcall @(k3_\w+)", mlir)
    for kind, flag in (
        ("q4", "_few"),
        ("moe", "_few"),
        ("gdr", "_keep"),
        ("conv", "_keep"),
    ):
        matching = [name for name in calls if name.startswith(f"k3_{kind}_")]
        assert matching and all(flag in name for name in matching), matching
print(
    "verify import exports the new ABI and preserves the original graph and weights"
)

# CHECK: verify import exports the new ABI and preserves the original graph and weights

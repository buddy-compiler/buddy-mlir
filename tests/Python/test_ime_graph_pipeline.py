# RUN: %PYTHON %s | FileCheck %s
# CHECK: IME graph options passed
"""Only explicitly enabled graphs may request the K3 attention rewrites."""

import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "tools/buddy-codegen"))
from compile_pipeline import build_ime_graph_stages  # noqa: E402

spec = json.loads((root / "models/paddleocr/specs/f16_k3.json").read_text())
attrs = ["-mattr=+v,+zvl1024b", "-riscv-v-vector-bits-max=1024"]


def passes(options):
    stages = build_ime_graph_stages(options, 8, attrs)
    return [arg for tool, args in stages if tool == "buddy-opt" for arg in args]


prefill = passes(spec["ime_stages"]["prefill"])
decode = passes(spec["ime_stages"]["decode"])
assert (
    "-staticize-memref-layout" in prefill and "-affine-parallelize" in prefill
)
assert "-assume-tight-memref-layout" in decode
assert (
    "-staticize-memref-layout" not in decode
    and "-affine-parallelize" not in decode
)
for flag in ("fuse-attention=true", "patch-embedding=true"):
    assert flag in " ".join(prefill)
    assert flag not in " ".join(decode + passes({"layout": "static"}))
for invalid in (
    {},
    {"layout": "unknown"},
    {"layout": "tight", "affine_parallel": "false"},
):
    try:
        passes(invalid)
    except ValueError:
        continue
    raise AssertionError(f"accepted invalid options: {invalid}")
print("IME graph options passed")

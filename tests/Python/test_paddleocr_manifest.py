# RUN: %PYTHON %s

import json
import sys
from pathlib import Path
from types import SimpleNamespace

model = Path(__file__).resolve().parents[2] / "models" / "paddleocr"
sys.path.insert(0, str(model / "codegen"))
from gen_paddleocr_manifest import gen_manifest, kv_abi  # noqa: E402

spec = json.loads((model / "specs/f16_k3.json").read_text())
config = SimpleNamespace(**spec)
abi = kv_abi(spec, config)
gen_manifest(spec, "runner.so", exported_abi=abi)

# A stale spec must fail at import and when packaging existing graphs.
stale = {**spec, "num_hidden_layers": spec["num_hidden_layers"] + 1}
try:
    kv_abi(stale, config)
except ValueError as error:
    assert "num_hidden_layers" in str(error)
else:
    raise AssertionError("import accepted a different layer count")
try:
    gen_manifest(stale, "runner.so", exported_abi=abi)
except ValueError as error:
    assert "KV ABI mismatch" in str(error)
else:
    raise AssertionError("packaging accepted a different layer count")

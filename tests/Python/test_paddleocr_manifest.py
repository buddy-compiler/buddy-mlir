# RUN: %PYTHON %s | FileCheck %s
# CHECK: PaddleOCR packaging contracts passed

"""Exercise the same manifest options that buddy_add_model passes to Python."""

import json
import pathlib
import subprocess
import sys
import tempfile
from types import SimpleNamespace

model = pathlib.Path(__file__).resolve().parents[2] / "models" / "paddleocr"


sys.path.insert(0, str(model / "codegen"))
from kv_abi import kv_abi  # noqa: E402

spec = json.loads((model / "specs/f16_k3.json").read_text())
config = SimpleNamespace(**spec)
exported = kv_abi(spec, config)
for key in (
    "num_hidden_layers",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
):
    try:
        kv_abi({**spec, key: spec[key] + 1}, config)
    except ValueError as exc:
        assert key in str(exc)
    else:
        raise AssertionError(f"import accepted mismatched {key}")


def generate(variant, abi=None, reject=False):
    with tempfile.TemporaryDirectory() as tmp:
        output = pathlib.Path(tmp) / "manifest.mlir"
        extra = []
        if abi is not None:
            metadata = output.with_name("kv_abi.json")
            metadata.write_text(json.dumps(abi))
            extra = ["--import-abi", str(metadata)]
        process = subprocess.run(
            [
                sys.executable,
                str(model / "codegen" / "gen_paddleocr_manifest.py"),
                "--spec",
                str(model / "specs" / f"{variant}.json"),
                *extra,
                "--runner-library",
                "paddleocr_runner.so",
                "--version",
                "1.2.3",
                "--dep-shared-lib",
                "file:libomp.so",
                "--dep-shared-lib",
                "libmlir_c_runner_utils.so",
                "-o",
                str(output),
            ],
            check=not reject,
            stderr=subprocess.PIPE if reject else None,
        )
        if reject:
            assert process.returncode and b"KV ABI mismatch" in process.stderr
            assert not output.exists()
            return
        result = output.read_text()
    assert 'version = "1.2.3"' in result
    assert 'runner_library = "file:paddleocr_runner.so"' in result
    for dep in ("libomp.so", "libmlir_c_runner_utils.so"):
        assert result.count(f'uri = "file:{dep}"') == 1
    return result


generate("f16_k3", reject=True)
for key in ("num_hidden_layers", "max_cache_len", "max_seq_len"):
    generate("f16_k3", {**exported, key: spec[key] + 1}, reject=True)
kv = generate("f16_k3", exported)
for name, value in exported.items():
    assert f'{name} = "{value}"' in kv
single = generate("f32")
for asset in (
    "arg1.data",
    "input_ids.i64",
    "attention_mask.i64",
    "position_ids.i64",
):
    assert kv.count(f'uri = "file:{asset}"') == 1
    assert asset not in single
assert 'kv_cache = "true"' in kv and "kv_cache" not in single
assert "tensor<1x1x103424xf16>" in kv
assert "tensor<1x982x103424xf32>" in single
print("PaddleOCR packaging contracts passed")

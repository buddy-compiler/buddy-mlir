# RUN: %PYTHON %s | FileCheck %s
# CHECK: PaddleOCR packaging contracts passed

"""Exercise the same manifest options that buddy_add_model passes to Python."""

import pathlib
import subprocess
import sys
import tempfile

model = pathlib.Path(__file__).resolve().parents[2] / "models" / "paddleocr"


def generate(variant):
    with tempfile.TemporaryDirectory() as tmp:
        output = pathlib.Path(tmp) / "manifest.mlir"
        subprocess.run(
            [
                sys.executable,
                str(model / "codegen" / "gen_paddleocr_manifest.py"),
                "--spec",
                str(model / "specs" / f"{variant}.json"),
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
            check=True,
        )
        result = output.read_text()
    assert 'version = "1.2.3"' in result
    assert 'runner_library = "file:paddleocr_runner.so"' in result
    for dep in ("libomp.so", "libmlir_c_runner_utils.so"):
        assert result.count(f'uri = "file:{dep}"') == 1
    return result


kv = generate("f16_k3")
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

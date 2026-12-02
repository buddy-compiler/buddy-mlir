# RUN: %PYTHON %s

import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(
    0, os.path.join(os.environ["BUDDY_SRC_ROOT"], "tools", "buddy-codegen")
)
from compile_pipeline import run_pipeline  # noqa: E402

if len(sys.argv) == 2:
    stage = sys.argv[1]
    try:
        run_pipeline([("buddy-opt", [])], stage, os.devnull, sys.executable, "")
    except RuntimeError as error:
        assert str(error) == (
            f"Pipeline failed for {stage}:\nStage 0 (buddy-opt) exit 7:\n"
            + "x" * 2000
        )
    else:
        raise AssertionError("expected a failed pipeline")
else:
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "stage.py"
        stage.write_text(
            "import sys\nsys.stderr.write('x' * (1 << 20))\nsys.exit(7)\n"
        )
        subprocess.run(
            [sys.executable, __file__, str(stage)], timeout=10, check=True
        )

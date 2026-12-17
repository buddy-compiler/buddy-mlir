#!/usr/bin/env bash
# Creates a fresh venv with CUDA torch (brings Triton + Proton), hatchet (proton-viewer),
# HTA, perfetto (trace_processor Python API), matplotlib.
set -euo pipefail
cd "$(dirname "$0")"
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
TORCH_VER=${TORCH_VER:-2.11.0}
python3 -m venv venv
. venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install "torch==${TORCH_VER}" --index-url "$TORCH_INDEX"
python -m pip install HolisticTraceAnalysis==0.5.0 perfetto==0.59.1 llnl-hatchet==2026.2.0 matplotlib pandas numpy
python -m pip freeze > pip_freeze.txt
python - <<'P'
import torch, triton
print("torch", torch.__version__, "cuda", torch.version.cuda, "triton", triton.__version__)
P

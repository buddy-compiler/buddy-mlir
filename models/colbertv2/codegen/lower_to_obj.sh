#!/usr/bin/env bash
set -euo pipefail
codegen="$(dirname "$0")/../../../tools/buddy-codegen"
attrs=$("$PYTHON" -c '
import sys
sys.path.insert(0, sys.argv[1])
from compile_pipeline import a100_llc_args, rvv_enabled
args = sys.argv[2:]
if rvv_enabled(args):
    args += a100_llc_args(args)
print(" ".join(args))
' "$codegen" "${@:6}")
exec "$PYTHON" "$codegen/compile_pipeline.py" \
  --config "$(dirname "$3")/import.json" --pipeline subgraph \
  --buddy-opt "$1" --llvm-tools-dir "$2" --input "$3" --output "$4" --llc-attrs="$attrs"

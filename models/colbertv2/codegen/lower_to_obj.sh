#!/usr/bin/env bash
set -euo pipefail
codegen=$(cd "$(dirname "$0")/../../../tools/buddy-codegen" && pwd)
PYTHONPATH="$codegen${PYTHONPATH:+:$PYTHONPATH}" "${PYTHON:-python3}" - "$@" <<'PY'
import sys
from compile_pipeline import a100_llc_args, build_stages, run_pipeline, rvv_enabled

opt, llvm, source, output, threads, *attrs = sys.argv[1:]
if rvv_enabled(attrs):
    attrs.extend(a100_llc_args(attrs))
stages = build_stages("subgraph", int(threads), " ".join(attrs))
run_pipeline(stages, source, output, opt, llvm)
PY

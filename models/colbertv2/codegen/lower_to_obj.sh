#!/usr/bin/env bash
set -euo pipefail
# The importer supplies the packed argument count for the combined graph.
exec "$PYTHON" "$(dirname "$0")/../../../tools/buddy-codegen/compile_pipeline.py" \
  --config "$BUDDY_COLBERTV2_SPEC" --encoder-layout "$(dirname "$3")/arg0.layout.json" \
  --pipeline subgraph --buddy-opt "$1" --llvm-tools-dir "$2" \
  --input "$3" --output "$4" --llc-attrs="${*:6}"

#!/usr/bin/env bash
# Map the model's named graphs to shared compiler roles.
set -euo pipefail
case "$BUDDY_STAGE" in
  vision|decode|decode_short) role=$BUDDY_STAGE ;;
  text|text_short) role=prefill ;;
  *) echo "Unknown SmolVLM2 stage: $BUDDY_STAGE" >&2; exit 1 ;;
esac
# The shared configuration reads num_threads from the same spec as CMake.
exec "$PYTHON" "$(dirname "$0")/../../../tools/buddy-codegen/compile_pipeline.py" \
  --config "$BUDDY_SMOLVLM2_SPEC" --stage-role "$role" --pipeline "$BUDDY_GRAPH_KIND" \
  --buddy-opt "$1" --llvm-tools-dir "$2" --input "$3" --output "$4" \
  --llc-attrs="${*:6}"

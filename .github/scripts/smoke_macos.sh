#!/usr/bin/env bash
# Self-contained native requirements smoke; no release-series configuration.
set -euo pipefail

results="${1:?usage: smoke_macos.sh <empty-evidence-directory>}"
mkdir -p "$results"
if [ -n "$(ls -A "$results")" ]; then
  echo '::error::The native smoke evidence directory must be empty.'
  exit 2
fi
results="$(cd "$results" && pwd -P)"
temp_root="$(cd "${RUNNER_TEMP:?set RUNNER_TEMP for the disposable virtualenv}" && pwd -P)"
work="$(mktemp -d "$temp_root/buddy-native-smoke-XXXXXX")"

cleanup() {
  local status="$?"
  trap - EXIT
  case "$work" in
    "$temp_root"/buddy-native-smoke-*) rm -rf -- "$work" ;;
    *) echo '::error::Unexpected native smoke temporary directory.'; exit 2 ;;
  esac
  exit "$status"
}
trap cleanup EXIT

uv venv --python 3.12 "$work/venv" 2>&1 | tee "$results/bootstrap.log"
python="$work/venv/bin/python"
uv pip install --python "$python" --torch-backend cpu -r requirements.txt \
  2>&1 | tee "$results/install.log"
"$python" .github/scripts/verify_macos_torch.py --output "$results/torch.json" \
  2>&1 | tee "$results/verify.log"

#!/usr/bin/env bash
set -euo pipefail

sw_vers
uname -sm
if [ "$(uname -sm)" != "Darwin arm64" ]; then
  echo "::error::macOS CI requires a native Darwin arm64 runner."
  exit 1
fi
macos_version="$(sw_vers -productVersion)"
if (( ${macos_version%%.*} < 14 )); then
  echo "::error::macOS ARM64 CI requires macOS 14 or newer (found ${macos_version})."
  exit 1
fi

if [ "${RUNNER_ENVIRONMENT:-}" = "github-hosted" ]; then
  # Ephemeral hosted Macs have 3 vCPUs, 7 GB RAM, and ~14 GB free SSD.
  echo "CMAKE_BUILD_PARALLEL_LEVEL=3" >> "$GITHUB_ENV"
  echo "CCACHE_DISABLE=true" >> "$GITHUB_ENV"
  HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_INSTALL_CLEANUP=1 \
    brew install cmake ninja ccache libomp libpng flatbuffers
  xcrun --show-sdk-path
fi

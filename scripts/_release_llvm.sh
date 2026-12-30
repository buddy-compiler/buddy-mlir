#!/usr/bin/env bash
# Build, install, slim and package LLVM for release and CI.
#
# Host usage:
#   scripts/_release_llvm.sh <x86_64|riscv64>
#
# Runs inside the official manylinux container and writes the install archive
# to LLVM_TAR (default <repo>/.cache/llvm.tar.zst).
#
# Build usage (IN_DOCKER=1 or LLVM_BUILD_TREE set; used by scripts/release.sh
# and the macOS CI cache):
#   LLVM_SRC, LLVM_BUILD_TREE, LLVM_INSTALL_DIR, PYTHON, LLVM_TAR
#
# Optional environment:
#   LLVM_RUNTIMES_CMAKE_ARGS  OpenMP runtime CMake args; computed from the
#                             container GCC toolchain when unset
#   SKIP_ARCHIVE              default 0; pass 1 to skip archive creation
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPT_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
# shellcheck source=_release_common.sh
source "${REPO_ROOT}/scripts/_release_common.sh"

# -----------------------------------------------------------------------------
# Host mode: run the build inside the official manylinux container
# -----------------------------------------------------------------------------

if [ -z "${IN_DOCKER:-}" ] && [ -z "${LLVM_BUILD_TREE:-}" ]; then
  TARGET_ARCH="${1:-${TARGET_ARCH:-}}"
  set_manylinux_defaults

  HOST_BUILD_DIR="${HOST_BUILD_DIR:-$REPO_ROOT/build-docker-llvm}"
  HOST_LLVM_SRC="${HOST_LLVM_SRC:-$REPO_ROOT/llvm}"
  LLVM_TAR="${LLVM_TAR:-$REPO_ROOT/.cache/llvm.tar.zst}"

  LLVM_COMMIT="$(git -C "${REPO_ROOT}" ls-tree HEAD llvm | awk '{print $3}')"
  LLVM_BUILD_SUBDIR="llvm-build-${LLVM_COMMIT}"
  prepare_git_auth
  git -C "${REPO_ROOT}" submodule sync --recursive
  git -C "${HOST_LLVM_SRC}" "${GIT_AUTH_ARGS[@]}" fetch origin "${LLVM_COMMIT}"
  git -C "${HOST_LLVM_SRC}" checkout -f "${LLVM_COMMIT}"
  git -C "${HOST_LLVM_SRC}" reset --hard HEAD
  git -C "${HOST_LLVM_SRC}" clean -fdx
  "${REPO_ROOT}/scripts/_apply_llvm_patches.sh" "${HOST_LLVM_SRC}"

  prepare_docker_run

  # Create the mount directories as the runner user; the container root phase
  # only installs dependencies and then drops to this UID for the build.
  mkdir -p "${HOST_BUILD_DIR}/${LLVM_BUILD_SUBDIR}/dist" "$(dirname "${LLVM_TAR}")"
  LLVM_TAR_DIR="$(cd "$(dirname "${LLVM_TAR}")" && pwd)"
  LLVM_TAR_BASENAME="$(basename "${LLVM_TAR}")"

  docker "${DOCKER_RUN_ARGS[@]}" \
    "${DOCKER_ENV_ARGS[@]}" \
    -e IN_DOCKER=1 \
    -e TARGET_ARCH="${TARGET_ARCH}" \
    -e LLVM_SRC=/workspace/llvm \
    -e LLVM_BUILD_TREE="/workspace/build-docker-llvm/${LLVM_BUILD_SUBDIR}" \
    -e LLVM_INSTALL_DIR="/workspace/build-docker-llvm/${LLVM_BUILD_SUBDIR}/dist" \
    -e LLVM_TAR="/workspace/llvm-cache/${LLVM_TAR_BASENAME}" \
    -e HOST_UID="$(id -u)" \
    -e HOST_GID="$(id -g)" \
    -e HOME=/workspace \
    -v "${REPO_ROOT}:/workspace/buddy-mlir" \
    -v "${HOST_LLVM_SRC}:/workspace/llvm" \
    -v "${HOST_BUILD_DIR}:/workspace/build-docker-llvm" \
    -v "${LLVM_TAR_DIR}:/workspace/llvm-cache" \
    -w /workspace/buddy-mlir \
    "${MANYLINUX_IMAGE}" \
    /bin/bash /workspace/buddy-mlir/scripts/_release_llvm.sh

  test -f "${LLVM_TAR}" || { echo "error: LLVM build did not produce ${LLVM_TAR}" >&2; exit 1; }
  echo "LLVM archive: ${LLVM_TAR}"
else
  # ---------------------------------------------------------------------------
  # Build mode: reuse an existing install or build it, then package LLVM_TAR
  # ---------------------------------------------------------------------------

  TARGET_ARCH="${TARGET_ARCH:-$(uname -m)}"
  llvm_src="${LLVM_SRC:-}"
  build_tree="${LLVM_BUILD_TREE:?LLVM_BUILD_TREE is required}"
  install_dir="${LLVM_INSTALL_DIR:?LLVM_INSTALL_DIR is required}"
  llvm_tar="${LLVM_TAR:?LLVM_TAR is required}"

  install_llvm_lit() {
    local prefix="$1"
    local lit_src="${llvm_src}/llvm/utils/lit"
    local lit_packages="${prefix}/python-packages"

    mkdir -p "${prefix}/bin"
    test -d "${lit_src}/lit" || { echo "error: LLVM lit source not found: ${lit_src}" >&2; exit 1; }
    rm -rf "${lit_packages}"
    mkdir -p "${lit_packages}"
    cp -a "${lit_src}/lit" "${lit_packages}/lit"
    cat > "${prefix}/bin/lit" <<'EOF'
#!/usr/bin/env python3
import os
import sys

prefix = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(prefix, "python-packages"))

from lit.main import main

main()
EOF
    chmod +x "${prefix}/bin/lit"
    cp -a "${prefix}/bin/lit" "${prefix}/bin/llvm-lit"
  }

  # The install is packaged and downloaded by every downstream, and most of it is
  # developer tooling nobody links against. Strip it and drop the MLIR Python
  # bindings so the tarball fits in one release asset. Work on a copy: the install
  # directory is cached across release runs, and stripping it in place makes the
  # next run's RPATH install step fail.
  slim_llvm_copy() {
    local staging="$1"
    rm -rf "${staging}"
    cp -a "${install_dir}" "${staging}"
    find "${staging}/bin" -type f -perm -u+x ! -name lit ! -name llvm-lit \
      -exec strip --strip-all {} + 2>/dev/null || true
    find "${staging}/lib" -maxdepth 1 -name "*.so*" -type f \
      -exec strip --strip-unneeded {} + 2>/dev/null || true
    rm -rf "${staging}/python_packages"
  }

  package_llvm_tar() {
    local package_staging archive_tmp
    package_staging="${build_tree}/dist-slim"
    archive_tmp="$(dirname "${llvm_tar}")/.$(basename "${llvm_tar}").tmp.$$"
    slim_llvm_copy "${package_staging}"
    tar -C "${package_staging}" -cf - . \
      | zstd -q -19 --long=27 -T0 -o "${archive_tmp}"
    rm -rf "${package_staging}"
    mv -f "${archive_tmp}" "${llvm_tar}"
    echo "LLVM archive: ${llvm_tar}"
  }

  prepare_toolchain() {
    prepare_python_env "${PYTHON:-/opt/python/cp312-cp312/bin/python}"
    LLVM_RUNTIMES_CMAKE_ARGS_VALUE="${LLVM_RUNTIMES_CMAKE_ARGS:-}"
    prepare_gcc_env

    # Minimal dependencies for a fresh manylinux image. Release containers and
    # macOS runners already provide them.
    init_dnf_args
    if command -v dnf >/dev/null 2>&1 &&
        { ! command -v cmake >/dev/null 2>&1 || ! command -v perl >/dev/null 2>&1 ||
          ! command -v zstd >/dev/null 2>&1 || ! rpm -q zlib-devel >/dev/null 2>&1; }; then
      dnf "${DNF_INSTALL_ARGS[@]}" cmake zlib-devel perl zstd
    fi

    init_pip_index_args
    if ! command -v ninja >/dev/null 2>&1 ||
        ! "${PYBIN}" -c 'import nanobind' >/dev/null 2>&1 ||
        ! "${PYBIN}" -c 'import numpy' >/dev/null 2>&1; then
      "${PYBIN}" -m pip install --upgrade "${PIP_INDEX_ARGS[@]}" pip ninja numpy 'nanobind>=2.9,<3.0'
    fi
  }

  if [ "${IN_DOCKER:-}" = "1" ] && [ "$(id -u)" = "0" ] && \
      [ -n "${HOST_UID:-}" ] && [ -n "${HOST_GID:-}" ] &&
      [ "${RUN_AS_HOST_USER:-0}" != "1" ]; then
    prepare_toolchain
    run_as_host_user "${SCRIPT_PATH}" "$@"
  fi

  mkdir -p "${build_tree}" "${install_dir}" "$(dirname "${llvm_tar}")"
  if [ "${IN_DOCKER:-}" = "1" ]; then
    export HOME="${build_tree}/.home"
    mkdir -p "${HOME}"
  fi

  build_and_install_llvm() {
    test -f "${llvm_src}/llvm/CMakeLists.txt" ||
      { echo "error: LLVM source tree not found: ${llvm_src}" >&2; exit 1; }

    local cmake_args=(
      -DLLVM_ENABLE_PROJECTS="mlir;clang;lld"
      -DLLVM_ENABLE_RUNTIMES="openmp"
      -DLLVM_TARGETS_TO_BUILD="host;RISCV;NVPTX;AMDGPU"
      -DLLVM_ENABLE_ASSERTIONS=OFF
      -DLLVM_ENABLE_DUMP=ON
      -DLLVM_INSTALL_UTILS=ON
      -DCMAKE_BUILD_TYPE=RELEASE
      -DMLIR_ENABLE_BINDINGS_PYTHON=ON
      -DMLIR_ENABLE_PYTHON_STABLE_ABI=ON
      -DPython3_EXECUTABLE="${PYBIN}"
      -DPython_EXECUTABLE="${PYBIN}"
      -DCMAKE_INSTALL_PREFIX="${install_dir}"
    )
    if [ -n "${LLVM_RUNTIMES_CMAKE_ARGS_VALUE}" ]; then
      cmake_args+=("-DRUNTIMES_CMAKE_ARGS=${LLVM_RUNTIMES_CMAKE_ARGS_VALUE}")
    fi

    if [ -f "${build_tree}/CMakeCache.txt" ]; then
      local cached_cc current_cc
      cached_cc="$(sed -n 's/^CMAKE_C_COMPILER:[^=]*=//p' "${build_tree}/CMakeCache.txt" | head -n 1)"
      current_cc="$(command -v gcc)"
      if [ -n "${cached_cc}" ] && \
          [ "$(dirname "$(readlink -f "${cached_cc}")")" != "$(dirname "$(readlink -f "${current_cc}")")" ]; then
        rm -rf "${build_tree}"
      fi
    fi

    cmake -G Ninja -S "${llvm_src}/llvm" -B "${build_tree}" "${cmake_args[@]}"

    ninja -C "${build_tree}" check-clang check-mlir check-openmp

    cmake --build "${build_tree}" --target install --parallel "$(nproc)"
    install_llvm_lit "${install_dir}"

    # Buddy's CMake and lit tests look for libomp*.so directly in lib/.
    find "${install_dir}/lib" -mindepth 2 -maxdepth 3 -name 'libomp*.so*' \
      -exec cp -a {} "${install_dir}/lib/" \;
  }

  if [ -f "${install_dir}/lib/cmake/mlir/MLIRConfig.cmake" ]; then
    echo "Using existing LLVM install: ${install_dir}"
  else
    prepare_toolchain
    build_and_install_llvm
  fi

  if [ "${SKIP_ARCHIVE:-0}" = "1" ]; then
    echo "Skipping LLVM archive packaging (SKIP_ARCHIVE=1)"
  else
    package_llvm_tar
  fi
fi

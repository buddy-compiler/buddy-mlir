#!/usr/bin/env bash
# Build a manylinux wheel inside the official manylinux container.
# This script must be run on a host with Docker available.
#
# Usage:
#   ./scripts/release.sh [cp_tag] [version] [target_arch]
#
# LLVM is reused from LLVM_TAR (.cache/llvm.tar.zst) or an existing local
# install under HOST_BUILD_DIR; if neither exists it is built automatically with
# scripts/_release_llvm.sh.

set -euo pipefail

# -----------------------------------------------------------------------------
# Cli Inputs
# -----------------------------------------------------------------------------

PY_TAG="${1:?Error: Python tag (parameter 1, format \"cp312\") is required but not set.}"
VERSION="${2:?Error: VERSION (parameter 2, format \"0.0.0\") is required but not set.}"
TARGET_ARCH="${3:?Error: TARGET_ARCH (parameter 3, format \"x86_64|riscv64\") is required but not set.}"

if [[ ! "${PY_TAG}" =~ ^cp[0-9]+$ ]]; then
  echo "Error: Python tag must match cp312." >&2
  exit 1
fi

PYTHON_BUILD_TAG="${PY_TAG}-${PY_TAG}"
PYTHON_WHEEL_TAG="${PY_TAG}-abi3"

# -----------------------------------------------------------------------------
# Env Inputs
# -----------------------------------------------------------------------------

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
SCRIPT_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"

HOST_BUILD_DIR="${HOST_BUILD_DIR:-$REPO_ROOT/build-docker}"
HOST_LLVM_SRC="${HOST_LLVM_SRC:-$REPO_ROOT/llvm}"
LLVM_TAR="${LLVM_TAR:-$REPO_ROOT/.cache/llvm.tar.zst}"

# -----------------------------------------------------------------------------
# Container paths
# -----------------------------------------------------------------------------

WORKSPACE=/workspace/buddy-mlir
WORKSPACE_LLVM_SRC=/workspace/llvm
WORKSPACE_BUILD_DIR=/workspace/build-docker

# -----------------------------------------------------------------------------
# Target-specific defaults
# -----------------------------------------------------------------------------

case "${TARGET_ARCH}" in
  x86_64)
    MANYLINUX_IMAGE="${MANYLINUX_IMAGE:-quay.io/pypa/manylinux_2_28_x86_64}"
    MANYLINUX_TAG="${MANYLINUX_TAG:-manylinux_2_28_x86_64}"
    LLVM_RUNTIME_LIBDIR="x86_64-unknown-linux-gnu"
    DEFAULT_DOCKER_PLATFORM="linux/amd64"
    ;;
  riscv64)
    MANYLINUX_IMAGE="${MANYLINUX_IMAGE:-quay.io/pypa/manylinux_2_39_riscv64}"
    MANYLINUX_TAG="${MANYLINUX_TAG:-manylinux_2_39_riscv64}"
    LLVM_RUNTIME_LIBDIR="riscv64-unknown-linux-gnu"
    DEFAULT_DOCKER_PLATFORM="linux/riscv64"
    ;;
  *)
    echo "Unsupported target arch: ${TARGET_ARCH}" >&2
    exit 1
    ;;
esac

GIT_AUTH_ARGS=()
if [ -n "${GITHUB_TOKEN:-}" ]; then
  header="AUTHORIZATION: basic $(printf 'x-access-token:%s' "${GITHUB_TOKEN}" | base64 | tr -d '\n')"
  GIT_AUTH_ARGS=(-c "http.extraheader=${header}")
fi

run_as_host_user() {
  local script="$1"
  shift
  export RUN_AS_HOST_USER=1
  if command -v setpriv >/dev/null 2>&1; then
    exec setpriv --reuid="${HOST_UID}" --regid="${HOST_GID}" --clear-groups \
      /bin/bash "${script}" "$@"
  fi
  exec "${PYBIN:-/opt/python/cp312-cp312/bin/python}" -c '
import os, sys
os.setgroups([])
os.setgid(int(sys.argv[1]))
os.setuid(int(sys.argv[2]))
os.execv(sys.argv[3], sys.argv[3:])
' "${HOST_GID}" "${HOST_UID}" /bin/bash "${script}" "$@"
}

if [ -z "${IN_DOCKER:-}" ]; then
  # ---------------------------------------------------------------------------
  # Host side: validate mounts and re-enter inside the manylinux container
  # ---------------------------------------------------------------------------

  BUDDY_HASH="${BUDDY_HASH:-$(git -C "${REPO_ROOT}" rev-parse HEAD)}"
  LLVM_COMMIT="$(git -C "${REPO_ROOT}" ls-tree HEAD llvm | awk '{print $3}')"

  # Check llvm exist
  if [ ! -f "${HOST_LLVM_SRC}/llvm/CMakeLists.txt" ]; then
    echo "HOST_LLVM_SRC is invalid: ${HOST_LLVM_SRC}" >&2
    ls -ld "${HOST_LLVM_SRC}" "${HOST_LLVM_SRC}/llvm" 2>/dev/null || true
    exit 1
  fi

  DOCKER_RUN_ARGS=(run --rm -i --network host)
  if [ -t 0 ] && [ -t 1 ]; then
    DOCKER_RUN_ARGS+=(-t)
  fi
  host_arch=unknown
  case "$(uname -m)" in
    x86_64|amd64) host_arch=x86_64 ;;
    riscv64) host_arch=riscv64 ;;
  esac
  if [ "${host_arch}" = "${TARGET_ARCH}" ] && [ -z "${DOCKER_PLATFORM+x}" ]; then
    DOCKER_PLATFORM=""
  else
    DOCKER_PLATFORM="${DOCKER_PLATFORM:-${DEFAULT_DOCKER_PLATFORM}}"
  fi
  if [ -n "${DOCKER_PLATFORM}" ]; then
    DOCKER_RUN_ARGS+=(--platform "${DOCKER_PLATFORM}")
  fi
  if [ "${TARGET_ARCH}" = riscv64 ]; then
    DOCKER_RUN_ARGS+=(--security-opt seccomp=unconfined)
  fi
  DOCKER_RUN_ARGS+=(
    -v /tmp/buddy_mlir_docker_dnf_cache:/var/cache/dnf
    -v /tmp/buddy_mlir_docker_pip_cache:/workspace/.cache/pip
  )
  DOCKER_ENV_ARGS=()
  for proxy_var in http_proxy https_proxy ftp_proxy no_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY NO_PROXY ALL_PROXY all_proxy; do
    if [ -n "${!proxy_var:-}" ]; then
      DOCKER_ENV_ARGS+=(-e "${proxy_var}=${!proxy_var}")
    fi
  done

  DOCKER_LLVM_TAR_ARGS=()
  if [ -f "${LLVM_TAR}" ]; then
    LLVM_TAR_DIR="$(cd "$(dirname "${LLVM_TAR}")" && pwd)"
    LLVM_TAR_BASENAME="$(basename "${LLVM_TAR}")"
    DOCKER_LLVM_TAR_ARGS+=(
      -e "LLVM_TAR=/workspace/llvm-cache/${LLVM_TAR_BASENAME}"
      -v "${LLVM_TAR_DIR}:/workspace/llvm-cache:ro"
    )
  fi
  mkdir -p "${HOST_BUILD_DIR}"

  docker "${DOCKER_RUN_ARGS[@]}" \
    "${DOCKER_ENV_ARGS[@]}" \
    -e IN_DOCKER=1 \
    \
    -e WORKSPACE="${WORKSPACE}" \
    -e TARGET_ARCH="${TARGET_ARCH}" \
    -e PY_TAG="${PY_TAG}" \
    -e BUDDY_PACKAGE_VERSION="${VERSION}" \
    -e SKIP_ARCHIVE="${SKIP_ARCHIVE:-0}" \
    -e BUDDY_HASH="${BUDDY_HASH}" \
    -e LLVM_COMMIT="${LLVM_COMMIT}" \
    -e MANYLINUX_TAG="${MANYLINUX_TAG}" \
    -e GITHUB_TOKEN \
    "${DOCKER_LLVM_TAR_ARGS[@]}" \
    \
    -v "${REPO_ROOT}:${WORKSPACE}" \
    -v "${HOST_LLVM_SRC}:${WORKSPACE_LLVM_SRC}" \
    -v "${HOST_BUILD_DIR}:${WORKSPACE_BUILD_DIR}" \
    \
    -e HOST_UID="$(id -u)" \
    -e HOST_GID="$(id -g)" \
    -e HOME=/workspace \
    -w "${WORKSPACE}" \
    "${MANYLINUX_IMAGE}" \
    /bin/bash "${WORKSPACE}/scripts/release.sh" "$@"
else
  # ---------------------------------------------------------------------------
  # Container side: root installs dependencies, then build as host UID
  # ---------------------------------------------------------------------------

  ARTIFACT_SUFFIX="${PYTHON_WHEEL_TAG}-${MANYLINUX_TAG}"
  PYBIN=/opt/python/${PYTHON_BUILD_TAG}/bin/python

  if [ "${RUN_AS_HOST_USER:-0}" != "1" ] && [ "$(id -u)" = "0" ] && \
      [ -n "${HOST_UID:-}" ] && [ -n "${HOST_GID:-}" ]; then
    set -x
    if [ ! -f "${WORKSPACE_LLVM_SRC}/llvm/CMakeLists.txt" ]; then
      echo "Container LLVM source is invalid: ${WORKSPACE_LLVM_SRC}" >&2
      ls -ld "${WORKSPACE_LLVM_SRC}" "${WORKSPACE_LLVM_SRC}/llvm" 2>/dev/null || true
      exit 1
    fi

    DNF_INSTALL_ARGS=(--setopt=keepcache=1 install -y)
    if [ "${TARGET_ARCH}" = riscv64 ]; then
      DNF_INSTALL_ARGS+=(--nobest)
    fi

    dnf "${DNF_INSTALL_ARGS[@]}" \
      gcc-toolset-15 \
      cmake \
      libpng-devel \
      libjpeg-turbo-devel \
      zlib-devel \
      perl \
      zstd
    if [ "${TARGET_ARCH}" = riscv64 ]; then
      # soundfile ships no riscv64 wheel, so pip installs its pure-Python wheel,
      # which loads the system libsndfile.so. Only libsndfile-devel provides the
      # unversioned .so symlink soundfile looks for, and the import tests need it.
      dnf "${DNF_INSTALL_ARGS[@]}" libsndfile-devel
    fi

    case "${TARGET_ARCH}" in
      x86_64)
        dnf "${DNF_INSTALL_ARGS[@]}" ccache
        CCACHE_BIN="/usr/bin/ccache"
        ;;
      riscv64)
        CCACHE_VERSION="4.13.6"
        CCACHE_ARCHIVE="ccache-${CCACHE_VERSION}-linux-riscv64-musl-static.tar.gz"
        CCACHE_URL="https://github.com/ccache/ccache/releases/download/v${CCACHE_VERSION}/${CCACHE_ARCHIVE}"
        curl -L --fail -o "/tmp/${CCACHE_ARCHIVE}" "${CCACHE_URL}"
        tar -xzf "/tmp/${CCACHE_ARCHIVE}" -C /tmp
        CCACHE_BIN="/tmp/ccache-${CCACHE_VERSION}-linux-riscv64-musl-static/ccache"
        ;;
    esac
    CCACHE_LINK_DIR="/usr/lib64/ccache"
    mkdir -p "${CCACHE_LINK_DIR}"
    CCACHE_COMPILERS=(gcc g++ cc c++)
    case "${TARGET_ARCH}" in
      x86_64)
        CCACHE_COMPILERS+=(x86_64-redhat-linux-gcc x86_64-redhat-linux-g++)
        ;;
      riscv64)
        CCACHE_COMPILERS+=(riscv64-redhat-linux-gcc riscv64-redhat-linux-g++)
        ;;
    esac
    for cmd in "${CCACHE_COMPILERS[@]}"; do
      ln -sf "${CCACHE_BIN}" "${CCACHE_LINK_DIR}/${cmd}"
    done
    ln -sf "${CCACHE_BIN}" "${CCACHE_LINK_DIR}/ccache"

    # Flatbuffer doesn't exist in riscv image.
    FLATBUFFERS_VERSION="25.12.19"
    set +x
    git "${GIT_AUTH_ARGS[@]}" clone --depth 1 --branch "v${FLATBUFFERS_VERSION}" https://github.com/google/flatbuffers.git /tmp/flatbuffers
    set -x
    pushd /tmp/flatbuffers
      mkdir build && cd build
      CCACHE_DIR=/tmp/ccache-root cmake .. \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER_LAUNCHER="${CCACHE_BIN}" \
        -DCMAKE_CXX_COMPILER_LAUNCHER="${CCACHE_BIN}" \
        -DFLATBUFFERS_BUILD_TESTS=OFF \
        -DFLATBUFFERS_INSTALL=ON \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON
      CCACHE_DIR=/tmp/ccache-root make -j$(nproc)
      make install
    popd

    # This is necessary, old pip versions fail to resolve the torch package correctly.
    "${PYBIN}" -m pip install --upgrade pip
    "${PYBIN}" -m pip --version
    PIP_INDEX_ARGS=()
    if [ "${TARGET_ARCH}" = riscv64 ]; then
      # PyPI has no riscv64 wheels of torch, tokenizers and others; the Ruyi
      # index has them. requirements.txt used to list it, but x64 and arm64 must
      # not resolve through it (the proxy 404s files PyPI serves), and release.sh
      # reads requirements.txt directly, so pass it here for riscv64 only.
      PIP_INDEX_ARGS=(
        --extra-index-url https://ruyirepo.ruyicommunity.cn/pypi/simple/
        --extra-index-url https://pypi.riseproject.dev/simple/
      )
      # build transformers need rust toolchain.
      dnf "${DNF_INSTALL_ARGS[@]}" rust cargo
    fi
    "${PYBIN}" -m pip install \
      "${PIP_INDEX_ARGS[@]}" \
      build \
      auditwheel \
      ninja \
      -r requirements.txt
    run_as_host_user "${SCRIPT_PATH}" "$@"
  fi

  # ---------------------------------------------------------------------------
  # Runner build phase
  # ---------------------------------------------------------------------------

  cleanup_workspace_staging() {
    shopt -s globstar nullglob
    rm -rf "${WORKSPACE}"/**/__pycache__ "${WORKSPACE}"/**/*.py[co]
    shopt -u globstar nullglob
  }
  trap cleanup_workspace_staging EXIT

  # Don't create __pyccache__ in tree
  export PYTHONDONTWRITEBYTECODE=1

  # Build trees are split by arch + Python ABI tag + source commit to avoid stale CMake cache reuse.
  export BUDDY_BUILD_ROOT="${WORKSPACE_BUILD_DIR}/${TARGET_ARCH}"
  export BUDDY_BUILD_DIR="${BUDDY_BUILD_ROOT}/buddy/${PYTHON_WHEEL_TAG}/${BUDDY_HASH}"
  export BUDDY_INSTALL_DIR="${BUDDY_BUILD_DIR}/dist"
  export ARTIFACT_DIR="${BUDDY_BUILD_DIR}/target"
  export LLVM_BUILD_DIR="${BUDDY_BUILD_ROOT}/llvm/${PYTHON_WHEEL_TAG}/${LLVM_COMMIT}"
  export LLVM_INSTALL_DIR="${LLVM_BUILD_DIR}/dist"
  export PYTHONPYCACHEPREFIX="${BUDDY_BUILD_ROOT}/.pycache"
  export HOME="${BUDDY_BUILD_ROOT}/.home"
  export PIP_CACHE_DIR="${BUDDY_BUILD_ROOT}/.cache/pip"
  mkdir -p "${PYTHONPYCACHEPREFIX}" "${ARTIFACT_DIR}" "${HOME}" "${PIP_CACHE_DIR}"

  set -x

  if [ -f /opt/rh/gcc-toolset-15/enable ]; then
    # shellcheck disable=SC1091
    source /opt/rh/gcc-toolset-15/enable
  fi
  gcc_root=/opt/rh/gcc-toolset-15/root/usr
  test -x "${gcc_root}/bin/gcc" || {
    echo "error: gcc-toolset-15 is required (GCC 15)" >&2
    exit 1
  }
  export PATH="/usr/lib64/ccache:${gcc_root}/bin:$(dirname "${PYBIN}"):${PATH}"
  LLVM_RUNTIMES_CMAKE_ARGS_VALUE="${LLVM_RUNTIMES_CMAKE_ARGS:-}"
  gcc_flags="--gcc-toolchain=${gcc_root} --gcc-triple=$(gcc -dumpmachine)"
  if [ -z "${LLVM_RUNTIMES_CMAKE_ARGS_VALUE}" ]; then
    LLVM_RUNTIMES_CMAKE_ARGS_VALUE="-DCMAKE_C_FLAGS=${gcc_flags};-DCMAKE_CXX_FLAGS=${gcc_flags}"
    LLVM_RUNTIMES_CMAKE_ARGS_VALUE="${LLVM_RUNTIMES_CMAKE_ARGS_VALUE};-DOPENMP_TEST_FLAGS=${gcc_flags}"
  fi
  export CCACHE_DIR="${BUDDY_BUILD_ROOT}/.ccache"
  ccache -M 50G
  PYTHON_SOABI="$("$PYBIN" -c 'import sysconfig; print(sysconfig.get_config_var("SOABI") or "")')"

  # ---------------------------------------------------------------------------
  # LLVM setup: reuse cached archive/install or build with _release_llvm.sh
  # ---------------------------------------------------------------------------

  build_llvm() {
    env \
      LLVM_SRC="${WORKSPACE_LLVM_SRC}" \
      LLVM_BUILD_TREE="${LLVM_BUILD_DIR}" \
      LLVM_INSTALL_DIR="${LLVM_INSTALL_DIR}" \
      PYTHON="${PYBIN}" \
      LLVM_RUNTIMES_CMAKE_ARGS="${LLVM_RUNTIMES_CMAKE_ARGS_VALUE}" \
      "$@" \
      bash "${WORKSPACE}/scripts/_release_llvm.sh"
  }

  LLVM_SOURCE_TAR=""
  if [ -n "${LLVM_TAR:-}" ] && [ -f "${LLVM_TAR}" ]; then
    echo "Using cached LLVM archive: ${LLVM_TAR}"
    rm -rf "${LLVM_INSTALL_DIR}"
    mkdir -p "${LLVM_INSTALL_DIR}"
    tar --use-compress-program=zstd -xf "${LLVM_TAR}" -C "${LLVM_INSTALL_DIR}"
    test -f "${LLVM_INSTALL_DIR}/lib/cmake/mlir/MLIRConfig.cmake"
    LLVM_SOURCE_TAR="${LLVM_TAR}"
  else
    # _release_llvm.sh reuses an existing local install or builds LLVM.
    if [ "${SKIP_ARCHIVE:-0}" = "1" ]; then
      build_llvm SKIP_ARCHIVE=1 LLVM_TAR="${ARTIFACT_DIR}/llvm.tar.zst"
    else
      build_llvm LLVM_TAR="${ARTIFACT_DIR}/llvm.tar.zst"
    fi
  fi

  # ---------------------------------------------------------------------------
  # buddy-mlir configure/build/install/package
  # ---------------------------------------------------------------------------

  if [ -f "${BUDDY_BUILD_DIR}/CMakeCache.txt" ] && [ -n "${PYTHON_SOABI}" ] &&
      grep -q '^NB_SUFFIX:INTERNAL=' "${BUDDY_BUILD_DIR}/CMakeCache.txt" &&
      ! grep -q "^NB_SUFFIX:INTERNAL=.*${PYTHON_SOABI}" "${BUDDY_BUILD_DIR}/CMakeCache.txt"; then
    echo "Buddy build Python SOABI mismatch, clearing stale build: ${BUDDY_BUILD_DIR}" >&2
    rm -rf "${BUDDY_BUILD_DIR}"
  fi

  # Build buddy-mlir with Python packages enabled.
  # DeepSeek R1 stays OFF: gen_config.py needs HF config/transformers; wheel images do not provide them.
  cmake -G Ninja -S "${WORKSPACE}" -B "${BUDDY_BUILD_DIR}" \
    -DLLVM_DIR="${LLVM_INSTALL_DIR}/lib/cmake/llvm" \
    -DMLIR_DIR="${LLVM_INSTALL_DIR}/lib/cmake/mlir" \
    -DLLVM_MAIN_SRC_DIR="${WORKSPACE_LLVM_SRC}/llvm" \
    -DMLIR_MAIN_SRC_DIR="${WORKSPACE_LLVM_SRC}/mlir" \
    -DLLVM_ENABLE_ASSERTIONS=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUDDY_ENABLE_TESTS=ON \
    -DMLIR_ENABLE_BINDINGS_PYTHON=ON \
    -DMLIR_ENABLE_PYTHON_STABLE_ABI=ON \
    -DBUDDY_MLIR_ENABLE_PYTHON_PACKAGES=ON \
    -DBUDDY_MLIR_ENABLE_DIP_LIB=ON \
    -DBUDDY_BUILD_DEEPSEEK_R1_MODEL=OFF \
    -DPython3_EXECUTABLE="${PYBIN}" \
    -DPython_EXECUTABLE="${PYBIN}" \
    -DBUDDY_PACKAGE_VERSION="${BUDDY_PACKAGE_VERSION}" \
    -DCMAKE_INSTALL_PREFIX="${BUDDY_INSTALL_DIR}"
  ccache -z || true
  ninja -C "${BUDDY_BUILD_DIR}"
  ninja -C "${BUDDY_BUILD_DIR}" check-buddy
  ccache -s || true
  cmake --build "${BUDDY_BUILD_DIR}" --target install -j

  # Make the buddy bundle self-contained, so that user won't have to include llvm bundle.
  cp -a "${LLVM_INSTALL_DIR}/lib"/libmlir*.so* "${BUDDY_INSTALL_DIR}/lib/"
  cp -a "${LLVM_INSTALL_DIR}/lib/${LLVM_RUNTIME_LIBDIR}"/libomp*.so* "${BUDDY_INSTALL_DIR}/lib/"

  ${BUDDY_BUILD_DIR}/bin/buddy-opt --version

  export PYTHONPATH="${BUDDY_BUILD_DIR}/python_packages${PYTHONPATH:+:${PYTHONPATH}}"
  export BUDDY_PY_LIMITED_API="${PY_TAG}"
  "$PYBIN" -m build --wheel --outdir "${ARTIFACT_DIR}" $PWD
  auditwheel repair "${ARTIFACT_DIR}"/buddy-${BUDDY_PACKAGE_VERSION}-${PYTHON_WHEEL_TAG}-linux_*.whl -w "${ARTIFACT_DIR}"

  if [ "${SKIP_ARCHIVE:-0}" = "1" ]; then
    echo "Skipping LLVM and Buddy archive packaging (SKIP_ARCHIVE=1)"
  else
    LLVM_VERSION_FILE="$(find "${LLVM_INSTALL_DIR}" -path '*/cmake/llvm/LLVMConfigVersion.cmake' | head -n 1)"
    LLVM_PACKAGE_VERSION="$(sed -nE 's/^[[:space:]]*set\(PACKAGE_VERSION[[:space:]]+"([^"]+)".*/\1/p' "${LLVM_VERSION_FILE}" | head -n 1)"
    LLVM_PACKAGE_VERSION="${LLVM_PACKAGE_VERSION:-unknown}"
    LLVM_TAR_NAME="llvm-${LLVM_PACKAGE_VERSION}-${ARTIFACT_SUFFIX}.tar.zst"
    if [ -n "${LLVM_SOURCE_TAR}" ]; then
      cp -a "${LLVM_SOURCE_TAR}" "${ARTIFACT_DIR}/${LLVM_TAR_NAME}"
    else
      mv -f "${ARTIFACT_DIR}/llvm.tar.zst" "${ARTIFACT_DIR}/${LLVM_TAR_NAME}"
    fi

    BUDDY_TAR_NAME="buddy-${BUDDY_PACKAGE_VERSION}-${ARTIFACT_SUFFIX}.tar.zst"
    BUDDY_TAR_TMP="${BUDDY_BUILD_DIR}/${BUDDY_TAR_NAME}"
    tar -C "${BUDDY_INSTALL_DIR}" -cf - . | zstd -q -19 --long=27 -T0 -o "${BUDDY_TAR_TMP}"
    mv -f "${BUDDY_TAR_TMP}" "${ARTIFACT_DIR}/${BUDDY_TAR_NAME}"
  fi

  # ---------------------------------------------------------------------------
  # Cache pruning and final summary
  # ---------------------------------------------------------------------------

  KEEP=2
  BUDDY_CACHE_DIR="${BUDDY_BUILD_ROOT}/buddy/${PYTHON_WHEEL_TAG}"
  if [ -d "${BUDDY_CACHE_DIR}" ]; then
    (
      cd "${BUDDY_CACHE_DIR}"
      ls -1dt */ | tail -n +$((KEEP+1)) | xargs -r rm -rf
    )
  fi

  echo "Artifacts are in ${ARTIFACT_DIR}"
  echo "Python build dirs:"
  echo "  ${BUDDY_BUILD_DIR}"
  echo "  ${LLVM_INSTALL_DIR}"
fi

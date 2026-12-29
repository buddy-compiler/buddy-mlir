#!/usr/bin/env bash
# Build a manylinux wheel inside the official manylinux container.
# This script must be run on a host with Docker available.
#
# Usage:
#   ./scripts/release.sh [cp_tag] [version] [target_arch]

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
PYTHON_CACHE_TAG="${PYTHON_WHEEL_TAG}"

# -----------------------------------------------------------------------------
# Env Inputs
# -----------------------------------------------------------------------------

LLVM_CACHE_MODE="${LLVM_CACHE_MODE:-incremental}"

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
HOST_BUILD_DIR="${HOST_BUILD_DIR:-$REPO_ROOT/build-docker}"
HOST_LLVM_SRC="${HOST_LLVM_SRC:-$REPO_ROOT/llvm}"

# -----------------------------------------------------------------------------
# Container paths
# -----------------------------------------------------------------------------

WORKSPACE=/workspace/buddy-mlir
WORKSPACE_LLVM_SRC=/workspace/llvm
WORKSPACE_BUILD_DIR=/workspace/build-docker

# -----------------------------------------------------------------------------
# LLVM build configuration
# -----------------------------------------------------------------------------

# The released LLVM is consumed by downstream projects as well as buddy-mlir, so
# it must cover every target they need: RISCV for buddy-mlir itself, plus the
# NVPTX and AMDGPU backends and lld that upstream Triton links against
# unconditionally. These values participate in the LLVM cache key below, so
# changing them rebuilds an install cached with different settings.
LLVM_PROJECTS="mlir;clang;lld"
LLVM_RUNTIMES="openmp"
LLVM_TARGETS="host;RISCV;NVPTX;AMDGPU"

# -----------------------------------------------------------------------------
# Target-specific defaults
# -----------------------------------------------------------------------------

case "${TARGET_ARCH}" in
  x86_64)
    DEFAULT_MANYLINUX_IMAGE="quay.io/pypa/manylinux_2_28_x86_64"
    DEFAULT_DOCKER_PLATFORM="linux/amd64"
    DEFAULT_MANYLINUX_TAG="manylinux_2_28_x86_64"
    LLVM_RUNTIME_LIBDIR="x86_64-unknown-linux-gnu"
    ;;
  riscv64)
    DEFAULT_MANYLINUX_IMAGE="quay.io/pypa/manylinux_2_39_riscv64"
    DEFAULT_DOCKER_PLATFORM="linux/riscv64"
    DEFAULT_MANYLINUX_TAG="manylinux_2_39_riscv64"
    LLVM_RUNTIME_LIBDIR="riscv64-unknown-linux-gnu"
    ;;
  *)
    echo "Unsupported target arch: ${TARGET_ARCH}" >&2
    exit 1
    ;;
esac

MANYLINUX_IMAGE="${MANYLINUX_IMAGE:-${DEFAULT_MANYLINUX_IMAGE}}"

MANYLINUX_TAG="${MANYLINUX_TAG:-${DEFAULT_MANYLINUX_TAG}}"

GIT_AUTH_ARGS=()
if [ -n "${GITHUB_TOKEN:-}" ]; then
  GIT_AUTH_HEADER="AUTHORIZATION: basic $(printf 'x-access-token:%s' "${GITHUB_TOKEN}" | base64 | tr -d '\n')"
  GIT_AUTH_ARGS=(-c "http.extraheader=${GIT_AUTH_HEADER}")
fi

if [ -z "${IN_DOCKER:-}" ]; then
  # ---------------------------------------------------------------------------
  # Host side: validate mounts and re-enter inside the manylinux container
  # ---------------------------------------------------------------------------

  # Hash = pinned LLVM submodule commit + LLVM patches + LLVM build config.
  BUDDY_HASH="${BUDDY_HASH:-$(git -C "${REPO_ROOT}" rev-parse HEAD)}"
  LLVM_COMMIT="$(git -C "${REPO_ROOT}" ls-tree HEAD llvm | awk '{print $3}')"
  LLVM_PATCH_HASH=""
  if [ -d "${REPO_ROOT}/patches/llvm" ] &&
     find "${REPO_ROOT}/patches/llvm" -name '*.patch' -type f | grep -q .; then
    LLVM_PATCH_HASH="$(
      find "${REPO_ROOT}/patches/llvm" -name '*.patch' -type f -print |
        sort |
        xargs sha256sum |
        sha256sum |
        awk '{print substr($1, 1, 12)}'
    )"
  fi
  LLVM_CONFIG_HASH="$(
    printf 'projects=%s\nruntimes=%s\ntargets=%s\n' \
      "${LLVM_PROJECTS}" "${LLVM_RUNTIMES}" "${LLVM_TARGETS}" |
      sha256sum |
      awk '{print substr($1, 1, 12)}'
  )"
  LLVM_HASH="${LLVM_COMMIT}${LLVM_PATCH_HASH:+-${LLVM_PATCH_HASH}}-${LLVM_CONFIG_HASH}"

  # Sync git remote and latest commit
  git submodule sync --recursive
  git -C "${HOST_LLVM_SRC}" "${GIT_AUTH_ARGS[@]}" fetch origin "${LLVM_COMMIT}"
  # Reset to specific commit
  git -C "${HOST_LLVM_SRC}" checkout -f "${LLVM_COMMIT}"
  git -C "${HOST_LLVM_SRC}" reset --hard HEAD
  git -C "${HOST_LLVM_SRC}" clean -fdx
  "${REPO_ROOT}/scripts/_apply_llvm_patches.sh" "${HOST_LLVM_SRC}"

  # Containers on the default bridge cannot resolve mirrors.almalinux.org
  # (dnf fails with "Couldn't resolve host name"): on the x64 runner host,
  # Calico NOTRACKs all UDP in the raw table, which disables conntrack and
  # stops Docker from masquerading the container's DNS queries. Share the
  # host network namespace so the build avoids the bridge NAT entirely.
  DOCKER_RUN_ARGS=(run --rm -i --network host)

  # Prepare proxy
  DOCKER_ENV_ARGS=()
  for proxy_var in http_proxy https_proxy ftp_proxy no_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY NO_PROXY ALL_PROXY all_proxy; do
    if [ -n "${!proxy_var:-}" ]; then
      DOCKER_ENV_ARGS+=(-e "${proxy_var}=${!proxy_var}")
    fi
  done

  # Prepare stdout
  if [ -t 0 ] && [ -t 1 ]; then
    DOCKER_RUN_ARGS+=(-t)
  fi

  # Prepare cross compile
  HOST_ARCH_RAW="$(uname -m)"
  case "${HOST_ARCH_RAW}" in
    x86_64|amd64)
      HOST_ARCH="x86_64"
      ;;
    riscv64)
      HOST_ARCH="riscv64"
      ;;
    *)
      HOST_ARCH="${HOST_ARCH_RAW}"
      ;;
  esac

  if [ "${HOST_ARCH}" = "${TARGET_ARCH}" ] && [ -z "${DOCKER_PLATFORM+x}" ]; then
    DOCKER_PLATFORM=""
  else
    DOCKER_PLATFORM="${DOCKER_PLATFORM:-${DEFAULT_DOCKER_PLATFORM}}"
  fi
  if [ -n "${DOCKER_PLATFORM}" ]; then
    DOCKER_RUN_ARGS+=(--platform "${DOCKER_PLATFORM}")
  fi

  # Allow riscv_hwprobe in the container so LLVM can detect host CPU features
  # such as F/D/V. Otherwise MLIR JIT may fall back to rv64i and emit soft-float
  # libcalls that are unavailable in the manylinux image.
  if [ "${TARGET_ARCH}" = "riscv64" ]; then
    DOCKER_RUN_ARGS+=(--security-opt seccomp=unconfined)
  fi

  # Check llvm exist
  if [ ! -f "${HOST_LLVM_SRC}/llvm/CMakeLists.txt" ]; then
    echo "HOST_LLVM_SRC is invalid: ${HOST_LLVM_SRC}" >&2
    ls -ld "${HOST_LLVM_SRC}" "${HOST_LLVM_SRC}/llvm" 2>/dev/null || true
    exit 1
  fi

  docker "${DOCKER_RUN_ARGS[@]}" \
    "${DOCKER_ENV_ARGS[@]}" \
    -e IN_DOCKER=1 \
    \
    -e WORKSPACE="${WORKSPACE}" \
    -e TARGET_ARCH="${TARGET_ARCH}" \
    -e PY_TAG="${PY_TAG}" \
    -e BUDDY_PACKAGE_VERSION="${VERSION}" \
    -e LLVM_CACHE_MODE="${LLVM_CACHE_MODE}" \
    -e SKIP_ARCHIVE="${SKIP_ARCHIVE:-0}" \
    -e BUDDY_HASH="${BUDDY_HASH}" \
    -e LLVM_HASH="${LLVM_HASH}" \
    -e MANYLINUX_TAG="${MANYLINUX_TAG}" \
    -e GITHUB_TOKEN \
    \
    -v "${REPO_ROOT}:${WORKSPACE}" \
    -v "${HOST_LLVM_SRC}:${WORKSPACE_LLVM_SRC}:ro" \
    -v "${HOST_BUILD_DIR}:${WORKSPACE_BUILD_DIR}" \
    -v /tmp/buddy_mlir_docker_dnf_cache:/var/cache/dnf \
    -v /tmp/buddy_mlir_docker_pip_cache:/workspace/.cache/pip \
    \
    -e HOST_UID="$(id -u)" \
    -e HOST_GID="$(id -g)" \
    -e HOME=/workspace \
    -w "${WORKSPACE}" \
    "${MANYLINUX_IMAGE}" \
    /bin/bash $0 $@
else
  # ---------------------------------------------------------------------------
  # Container side: build layout and exit cleanup
  # ---------------------------------------------------------------------------

  ARTIFACT_SUFFIX="${PYTHON_WHEEL_TAG}-${MANYLINUX_TAG}"

  cleanup_workspace_staging() {
    shopt -s globstar nullglob
    rm -rf "${WORKSPACE}"/**/__pycache__ "${WORKSPACE}"/**/*.py[co]
    shopt -u globstar nullglob
    [ -e "${BUDDY_BUILD_ROOT}" ] && chown -R "$HOST_UID":"$HOST_GID" "${BUDDY_BUILD_ROOT}"
    [ -e "${LLVM_BUILD_ROOT}" ] && chown -R "$HOST_UID":"$HOST_GID" "${LLVM_BUILD_ROOT}"
  }
  trap cleanup_workspace_staging EXIT

  # Don't create __pyccache__ in tree
  export PYTHONDONTWRITEBYTECODE=1

  # Note: build trees are split by arch + Python ABI tag + source hash to avoid stale CMake cache reuse.
  export BUDDY_BUILD_ROOT="${WORKSPACE_BUILD_DIR}/${TARGET_ARCH}"
  export LLVM_BUILD_ROOT="${WORKSPACE_BUILD_DIR}/${TARGET_ARCH}"
  export BUDDY_BUILD_DIR="${BUDDY_BUILD_ROOT}/buddy/${PYTHON_CACHE_TAG}/${BUDDY_HASH}"
  export LLVM_BUILD_DIR="${LLVM_BUILD_ROOT}/llvm/${PYTHON_CACHE_TAG}/${LLVM_HASH}"
  export PYTHONPYCACHEPREFIX="${LLVM_BUILD_DIR}/.pycache"
  mkdir -p "${PYTHONPYCACHEPREFIX}"

  set -euo pipefail
  set -x

  # ---------------------------------------------------------------------------
  # Python toolchain and compiler setup
  # ---------------------------------------------------------------------------

  # manylinux stores multiple Python versions under /opt/python; PATH does not
  # select a version by default, so we choose explicitly.
  # Docs: https://github.com/pypa/manylinux#docker-images
  PYBIN=/opt/python/${PYTHON_BUILD_TAG}/bin/python
  if [ ! -x "$PYBIN" ]; then
    echo "Python tag ${PYTHON_BUILD_TAG} not found under /opt/python" >&2
    ls /opt/python >&2
    exit 1
  fi
  if [ ! -f "${WORKSPACE_LLVM_SRC}/llvm/CMakeLists.txt" ]; then
    echo "Container LLVM source is invalid: ${WORKSPACE_LLVM_SRC}" >&2
    ls -ld "${WORKSPACE_LLVM_SRC}" "${WORKSPACE_LLVM_SRC}/llvm" 2>/dev/null || true
    exit 1
  fi
  export PATH="/opt/python/${PYTHON_BUILD_TAG}/bin:$PATH"

  # x86_64 image uses gcc-toolset, riscv64 image uses system GCC under /usr.
  GCC_TOOLCHAIN_ROOT=""
  GCC_TRIPLE=""
  GCC_TOOLCHAIN_FLAGS=""
  LLVM_RUNTIMES_CMAKE_ARGS_VALUE=""
  case "${TARGET_ARCH}" in
    x86_64)
      source /opt/rh/gcc-toolset-14/enable
      GCC_TOOLCHAIN_ROOT="/opt/rh/gcc-toolset-14/root/usr"
      ;;
    riscv64)
      GCC_TOOLCHAIN_ROOT="/usr"
      ;;
  esac
  if [ -n "${GCC_TOOLCHAIN_ROOT}" ]; then
    GCC_TRIPLE="$(gcc -dumpmachine)"
    GCC_TOOLCHAIN_FLAGS="--gcc-toolchain=${GCC_TOOLCHAIN_ROOT} --gcc-triple=${GCC_TRIPLE}"
    LLVM_RUNTIMES_CMAKE_ARGS_VALUE="-DCMAKE_C_FLAGS=${GCC_TOOLCHAIN_FLAGS};-DCMAKE_CXX_FLAGS=${GCC_TOOLCHAIN_FLAGS}"
    LLVM_RUNTIMES_CMAKE_ARGS_VALUE="${LLVM_RUNTIMES_CMAKE_ARGS_VALUE};-DOPENMP_TEST_FLAGS=${GCC_TOOLCHAIN_FLAGS}"
  fi

  # ---------------------------------------------------------------------------
  # System and Python dependencies inside the manylinux image
  # ---------------------------------------------------------------------------

  # Install image deps via dnf.
  DNF_INSTALL_ARGS=(--setopt=keepcache=1 install -y)
  if [ "${TARGET_ARCH}" = "riscv64" ]; then
    # Rocky 10 riscv64 metadata can briefly prefer a libpng-devel build before
    # every mirror has the matching libpng runtime package. --nobest lets dnf
    # resolve to an installable package set instead of failing the release build.
    DNF_INSTALL_ARGS+=(--nobest)
  fi

  # Prepare serval necessary package for buddy-mlir
  dnf "${DNF_INSTALL_ARGS[@]}" cmake libpng-devel libjpeg-turbo-devel zlib-devel perl zstd

  # soundfile ships no riscv64 wheel, so pip installs its pure-Python wheel,
  # which loads the system libsndfile.so. Only libsndfile-devel provides the
  # unversioned .so symlink soundfile looks for, and the import tests need it.
  if [ "${TARGET_ARCH}" = "riscv64" ]; then
    dnf "${DNF_INSTALL_ARGS[@]}" libsndfile-devel
  fi

  # Prepare ccache.
  case "${TARGET_ARCH}" in
    x86_64)
      dnf "${DNF_INSTALL_ARGS[@]}" ccache
      export CCACHE_BIN="/usr/bin/ccache"
      ;;
    riscv64)
      CCACHE_VERSION="4.13.6"
      CCACHE_ARCHIVE="ccache-${CCACHE_VERSION}-linux-riscv64-musl-static.tar.gz"
      CCACHE_URL="https://github.com/ccache/ccache/releases/download/v${CCACHE_VERSION}/${CCACHE_ARCHIVE}"
      curl -L --fail -o "/tmp/${CCACHE_ARCHIVE}" "${CCACHE_URL}"
      tar -xzf "/tmp/${CCACHE_ARCHIVE}" -C /tmp
      export CCACHE_BIN="/tmp/ccache-${CCACHE_VERSION}-linux-riscv64-musl-static/ccache"
      ;;
  esac
  CCACHE_LINK_DIR="/usr/lib64/ccache"
  mkdir -p "$CCACHE_LINK_DIR"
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
    ln -sf "$CCACHE_BIN" "$CCACHE_LINK_DIR/$cmd"
  done
  ln -sf "$CCACHE_BIN" "$CCACHE_LINK_DIR/ccache"
  export PATH="$CCACHE_LINK_DIR:$PATH"
  export CCACHE_DIR="${WORKSPACE_BUILD_DIR}/.ccache"
  ccache -M 50G

  # Flatbuffer doesn't exist in riscv image.
  FLATBUFFERS_VERSION="25.12.19"
  set +x
  git "${GIT_AUTH_ARGS[@]}" clone --depth 1 --branch "v${FLATBUFFERS_VERSION}" https://github.com/google/flatbuffers.git /tmp/flatbuffers
  set -x
  pushd /tmp/flatbuffers
    mkdir build && cd build
    cmake .. \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER_LAUNCHER=ccache \
      -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      -DFLATBUFFERS_BUILD_TESTS=OFF \
      -DFLATBUFFERS_INSTALL=ON \
      -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    make -j$(nproc)
    make install
  popd

  # This is necessary, old pip versions fail to resolve the torch package correctly.
  "$PYBIN" -m pip install --upgrade pip
  "$PYBIN" -m pip --version
  # PyPI has no riscv64 wheels of torch, tokenizers and others; the Ruyi
  # index has them. requirements.txt used to list it, but x64 and arm64 must
  # not resolve through it (the proxy 404s files PyPI serves), and release.sh
  # reads requirements.txt directly, so pass it here for riscv64 only.
  PIP_INDEX_ARGS=()
  if [ "${TARGET_ARCH}" = "riscv64" ]; then
    # build transformers need rust toolchain.
    dnf "${DNF_INSTALL_ARGS[@]}" rust cargo
    # Ruyi has the riscv64 wheels PyPI lacks; RISE's torch bundles OpenBLAS.
    PIP_INDEX_ARGS+=(
      --extra-index-url https://ruyirepo.ruyicommunity.cn/pypi/simple/
      --extra-index-url https://pypi.riseproject.dev/simple/
    )
  fi
  "$PYBIN" -m pip install build auditwheel ninja "${PIP_INDEX_ARGS[@]}" -r requirements.txt
  PYTHON_SOABI="$("$PYBIN" -c 'import sysconfig; print(sysconfig.get_config_var("SOABI") or "")')"

  LLVM_STAMP_FILE="${LLVM_BUILD_DIR}/.manylinux-llvm-ready"
  LLVM_INSTALL_DIR="${LLVM_BUILD_DIR}/dist"
  BUDDY_INSTALL_DIR="${BUDDY_BUILD_DIR}/dist"
  ARTIFACT_DIR="${BUDDY_BUILD_DIR}/target"
  mkdir -p "${ARTIFACT_DIR}"

  # ---------------------------------------------------------------------------
  # LLVM configure/build/install
  # ---------------------------------------------------------------------------


  # necessary for triton-riscv
  install_llvm_lit() {
    local prefix="$1"
    local lit_src="${WORKSPACE_LLVM_SRC}/llvm/utils/lit"
    local lit_build_src="/tmp/llvm-lit-src"
    local lit_packages="${prefix}/python-packages"

    mkdir -p "${prefix}/bin"
    test -d "${lit_src}" || {
      echo "error: LLVM lit source package not found: ${lit_src}" >&2
      exit 1
    }
    rm -rf "${lit_packages}"
    rm -rf "${lit_build_src}"
    cp -a "${lit_src}" "${lit_build_src}"
    "$PYBIN" -m pip install --no-deps --no-compile --target "${lit_packages}" "${lit_build_src}"
    test -d "${lit_packages}/lit" || {
      echo "error: installed lit package not found: ${lit_packages}/lit" >&2
      exit 1
    }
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

  # The install is packaged and downloaded by every downstream, and most of it
  # is developer tooling nobody links against. Drop those and strip the rest so
  # the tarball fits in one release asset: unstripped, the riscv64 one is over
  # GitHub's 2 GiB limit. Keep every tool the build or the tests reach for.
  # Downstream links against the libraries and headers, so the archive only
  # needs the gathered binaries stripped and the MLIR Python bindings left out.
  # Work on a copy: the install directory is cached across runs, and stripping it
  # in place makes the next run's RPATH install step fail on the stripped files.
  slim_llvm_copy() {
    local staging="$1"
    rm -rf "${staging}"
    cp -a "${LLVM_INSTALL_DIR}" "${staging}"
    find "${staging}/bin" -type f -perm -u+x \
      -exec strip --strip-all {} + 2>/dev/null || true
    find "${staging}/lib" -maxdepth 1 -name "*.so*" -type f \
      -exec strip --strip-unneeded {} + 2>/dev/null || true
    rm -rf "${staging}/python_packages"
  }

  package_llvm_install() {
    LLVM_VERSION_FILE="$(find "${LLVM_INSTALL_DIR}" -path '*/cmake/llvm/LLVMConfigVersion.cmake' | head -n 1)"
    LLVM_PACKAGE_VERSION="$(sed -nE 's/^[[:space:]]*set\(PACKAGE_VERSION[[:space:]]+"([^"]+)".*/\1/p' "${LLVM_VERSION_FILE}" | head -n 1)"
    LLVM_PACKAGE_VERSION="${LLVM_PACKAGE_VERSION:-unknown}"
    LLVM_TAR_NAME="llvm-${LLVM_PACKAGE_VERSION}-${ARTIFACT_SUFFIX}.tar.zst"
    LLVM_TAR_TMP="${BUDDY_BUILD_DIR}/${LLVM_TAR_NAME}"
    slim_llvm_copy "${LLVM_BUILD_DIR}/dist-slim"
    tar -C "${LLVM_BUILD_DIR}/dist-slim" -cf - . \
      | zstd -q -19 --long=27 -T0 -o "${LLVM_TAR_TMP}"
    rm -rf "${LLVM_BUILD_DIR}/dist-slim"
    mv -f "${LLVM_TAR_TMP}" "${ARTIFACT_DIR}/${LLVM_TAR_NAME}"
  }

  stage_llvm_runtime_libs_for_tests() {
    mkdir -p "${LLVM_BUILD_DIR}/lib"
    cp -a "${LLVM_INSTALL_DIR}/lib/${LLVM_RUNTIME_LIBDIR}"/libomp*.so* "${LLVM_BUILD_DIR}/lib/"
  }

  build_llvm() {
    LLVM_RUNTIMES_CMAKE_ARGS=()
    if [ -n "${LLVM_RUNTIMES_CMAKE_ARGS_VALUE}" ]; then
      LLVM_RUNTIMES_CMAKE_ARGS+=("-DRUNTIMES_CMAKE_ARGS=${LLVM_RUNTIMES_CMAKE_ARGS_VALUE}")
    fi
    cmake -G Ninja -S "${WORKSPACE_LLVM_SRC}/llvm" -B "${LLVM_BUILD_DIR}" \
      -DLLVM_ENABLE_PROJECTS="${LLVM_PROJECTS}" \
      -DLLVM_ENABLE_RUNTIMES="${LLVM_RUNTIMES}" \
      "${LLVM_RUNTIMES_CMAKE_ARGS[@]}" \
      -DLLVM_TARGETS_TO_BUILD="${LLVM_TARGETS}" \
      -DLLVM_ENABLE_ASSERTIONS=OFF \
      -DLLVM_ENABLE_DUMP=ON \
      -DCMAKE_BUILD_TYPE=RELEASE \
      -DMLIR_ENABLE_BINDINGS_PYTHON=ON \
      -DMLIR_ENABLE_PYTHON_STABLE_ABI=ON \
      -DLLVM_INSTALL_UTILS=ON \
      -DPython3_EXECUTABLE="$PYBIN" \
      -DPython_EXECUTABLE="$PYBIN" \
      -DCMAKE_INSTALL_PREFIX="${LLVM_INSTALL_DIR}"
    ccache -z || true
    ninja -C "${LLVM_BUILD_DIR}" check-clang check-mlir check-openmp || true
    ccache -s || true
    cmake --build "${LLVM_BUILD_DIR}" --target install -j
    install_llvm_lit "${LLVM_INSTALL_DIR}"
    if [ "${SKIP_ARCHIVE:-0}" = "1" ]; then
      echo "Skipping LLVM archive packaging (SKIP_ARCHIVE=1)"
    else
      package_llvm_install
    fi
    printf 'ready\n' > "${LLVM_STAMP_FILE}"
  }

  case "${LLVM_CACHE_MODE}" in
    cache)
      if [ -f "${LLVM_STAMP_FILE}" ]; then
        echo "Using cached LLVM install: ${LLVM_INSTALL_DIR}"
      else
        echo "LLVM cache stamp missing, falling back to incremental build: ${LLVM_STAMP_FILE}" >&2
        build_llvm
      fi
      ;;
    incremental)
      build_llvm
      ;;
    clean)
      rm -rf "${LLVM_BUILD_DIR}"
      build_llvm
      ;;
    *)
      echo "error: unsupported LLVM_CACHE_MODE=${LLVM_CACHE_MODE} (expected cache, incremental, or clean)" >&2
      exit 1
      ;;
  esac

  stage_llvm_runtime_libs_for_tests

  KEEP=2
  LLVM_CACHE_DIR="${LLVM_BUILD_ROOT}/llvm/${PYTHON_CACHE_TAG}"
  if [ -d "${LLVM_CACHE_DIR}" ]; then
    (
      cd "${LLVM_CACHE_DIR}"
      ls -1dt */ | tail -n +$((KEEP+1)) | xargs -r rm -rf
    )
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
    -DLLVM_DIR="${LLVM_BUILD_DIR}/lib/cmake/llvm" \
    -DMLIR_DIR="${LLVM_BUILD_DIR}/lib/cmake/mlir" \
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
    echo "Skipping Buddy archive packaging (SKIP_ARCHIVE=1)"
  else
    BUDDY_TAR_NAME="buddy-${BUDDY_PACKAGE_VERSION}-${ARTIFACT_SUFFIX}.tar.zst"
    BUDDY_TAR_TMP="${BUDDY_BUILD_DIR}/${BUDDY_TAR_NAME}"
    tar -C "${BUDDY_INSTALL_DIR}" -cf - . | zstd -q -19 --long=27 -T0 -o "${BUDDY_TAR_TMP}"
    mv -f "${BUDDY_TAR_TMP}" "${ARTIFACT_DIR}/${BUDDY_TAR_NAME}"
  fi

  # ---------------------------------------------------------------------------
  # Cache pruning and final summary
  # ---------------------------------------------------------------------------

  BUDDY_CACHE_DIR="${BUDDY_BUILD_ROOT}/buddy/${PYTHON_CACHE_TAG}"
  if [ -d "${BUDDY_CACHE_DIR}" ]; then
    (
      cd "${BUDDY_CACHE_DIR}"
      ls -1dt */ | tail -n +$((KEEP+1)) | xargs -r rm -rf
    )
  fi

  echo "Artifacts are in ${ARTIFACT_DIR}"
  echo "Python build dirs:"
  echo "  ${BUDDY_BUILD_DIR}"
  echo "  ${LLVM_BUILD_DIR}"
fi

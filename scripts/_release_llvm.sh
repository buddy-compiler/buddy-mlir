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
  exec "${PYBIN:-${PYTHON:-/opt/python/cp312-cp312/bin/python}}" -c '
import os, sys
os.setgroups([])
os.setgid(int(sys.argv[1]))
os.setuid(int(sys.argv[2]))
os.execv(sys.argv[3], sys.argv[3:])
' "${HOST_GID}" "${HOST_UID}" /bin/bash "${script}" "$@"
}

# -----------------------------------------------------------------------------
# Host mode: run the build inside the official manylinux container
# -----------------------------------------------------------------------------

if [ -z "${IN_DOCKER:-}" ] && [ -z "${LLVM_BUILD_TREE:-}" ]; then
  TARGET_ARCH="${1:-${TARGET_ARCH:-}}"
  case "${TARGET_ARCH}" in
    x86_64)
      MANYLINUX_IMAGE="${MANYLINUX_IMAGE:-quay.io/pypa/manylinux_2_28_x86_64}"
      DEFAULT_DOCKER_PLATFORM="linux/amd64"
      ;;
    riscv64)
      MANYLINUX_IMAGE="${MANYLINUX_IMAGE:-quay.io/pypa/manylinux_2_39_riscv64}"
      DEFAULT_DOCKER_PLATFORM="linux/riscv64"
      ;;
    *)
      echo "Unsupported target arch: ${TARGET_ARCH}" >&2
      exit 1
      ;;
  esac

  HOST_BUILD_DIR="${HOST_BUILD_DIR:-$REPO_ROOT/build-docker-llvm}"
  HOST_LLVM_SRC="${HOST_LLVM_SRC:-$REPO_ROOT/llvm}"
  LLVM_TAR="${LLVM_TAR:-$REPO_ROOT/.cache/llvm.tar.zst}"

  LLVM_COMMIT="$(git -C "${REPO_ROOT}" ls-tree HEAD llvm | awk '{print $3}')"
  LLVM_BUILD_SUBDIR="llvm-build-${LLVM_COMMIT}"
  git -C "${REPO_ROOT}" submodule sync --recursive
  if ! git -C "${HOST_LLVM_SRC}" cat-file -e "${LLVM_COMMIT}^{commit}" 2>/dev/null; then
    git -C "${HOST_LLVM_SRC}" "${GIT_AUTH_ARGS[@]}" fetch origin "${LLVM_COMMIT}"
  fi
  git -C "${HOST_LLVM_SRC}" checkout -f "${LLVM_COMMIT}"
  git -C "${HOST_LLVM_SRC}" reset --hard HEAD
  git -C "${HOST_LLVM_SRC}" clean -fdx
  "${REPO_ROOT}/scripts/_apply_llvm_patches.sh" "${HOST_LLVM_SRC}"

  # Create the mount directories as the runner user; the container root phase
  # only installs dependencies and then drops to this UID for the build.
  mkdir -p "${HOST_BUILD_DIR}/${LLVM_BUILD_SUBDIR}/dist" "$(dirname "${LLVM_TAR}")"
  LLVM_TAR_DIR="$(cd "$(dirname "${LLVM_TAR}")" && pwd)"
  LLVM_TAR_BASENAME="$(basename "${LLVM_TAR}")"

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

  docker "${DOCKER_RUN_ARGS[@]}" \
    "${DOCKER_ENV_ARGS[@]}" \
    -e IN_DOCKER=1 \
    \
    -e TARGET_ARCH="${TARGET_ARCH}" \
    -e LLVM_SRC=/workspace/llvm \
    -e LLVM_BUILD_TREE="/workspace/build-docker-llvm/${LLVM_BUILD_SUBDIR}" \
    -e LLVM_INSTALL_DIR="/workspace/build-docker-llvm/${LLVM_BUILD_SUBDIR}/dist" \
    -e LLVM_TAR="/workspace/llvm-cache/${LLVM_TAR_BASENAME}" \
    \
    -e HOST_UID="$(id -u)" \
    -e HOST_GID="$(id -g)" \
    -e HOME=/workspace \
    \
    -v "${REPO_ROOT}:/workspace/buddy-mlir" \
    -v "${HOST_LLVM_SRC}:/workspace/llvm" \
    -v "${HOST_BUILD_DIR}:/workspace/build-docker-llvm" \
    -v "${LLVM_TAR_DIR}:/workspace/llvm-cache" \
    \
    -w /workspace/buddy-mlir \
    "${MANYLINUX_IMAGE}" \
    /bin/bash /workspace/buddy-mlir/scripts/_release_llvm.sh

  test -f "${LLVM_TAR}" || { echo "error: LLVM build did not produce ${LLVM_TAR}" >&2; exit 1; }
  echo "LLVM archive: ${LLVM_TAR}"
else
  # ---------------------------------------------------------------------------
  # Build mode: root installs dependencies, then the runner user builds LLVM
  # ---------------------------------------------------------------------------

  TARGET_ARCH="${TARGET_ARCH:-$(uname -m)}"
  llvm_src="${LLVM_SRC:-}"
  build_tree="${LLVM_BUILD_TREE:?LLVM_BUILD_TREE is required}"
  install_dir="${LLVM_INSTALL_DIR:?LLVM_INSTALL_DIR is required}"
  llvm_tar="${LLVM_TAR:?LLVM_TAR is required}"
  PYBIN="${PYTHON:-/opt/python/cp312-cp312/bin/python}"

  if [ "${RUN_AS_HOST_USER:-0}" != "1" ] && [ "${IN_DOCKER:-}" = "1" ] && \
      [ "$(id -u)" = "0" ] && [ -n "${HOST_UID:-}" ] && [ -n "${HOST_GID:-}" ]; then
    DNF_INSTALL_ARGS=(--setopt=keepcache=1 install -y)
    if [ "${TARGET_ARCH}" = riscv64 ]; then
      DNF_INSTALL_ARGS+=(--nobest)
    fi
    dnf "${DNF_INSTALL_ARGS[@]}" \
      gcc-toolset-15 \
      cmake \
      zlib-devel \
      perl \
      zstd
    PIP_INDEX_ARGS=()
    if [ "${TARGET_ARCH}" = riscv64 ]; then
      PIP_INDEX_ARGS=(
        --extra-index-url https://ruyirepo.ruyicommunity.cn/pypi/simple/
        --extra-index-url https://pypi.riseproject.dev/simple/
      )
    fi
    "${PYBIN}" -m pip install --upgrade \
      "${PIP_INDEX_ARGS[@]}" \
      pip \
      ninja \
      numpy \
      'nanobind>=2.9,<3.0'
    run_as_host_user "${SCRIPT_PATH}" "$@"
  fi

  # ---------------------------------------------------------------------------
  # Runner environment
  # ---------------------------------------------------------------------------

  test -x "${PYBIN}" || { echo "error: Python interpreter not found: ${PYBIN}" >&2; exit 1; }
  export PATH="$(dirname "${PYBIN}"):${PATH}"
  LLVM_RUNTIMES_CMAKE_ARGS_VALUE="${LLVM_RUNTIMES_CMAKE_ARGS:-}"
  case "${TARGET_ARCH}" in
    x86_64|riscv64)
      gcc_root=/opt/rh/gcc-toolset-15/root/usr
      test -x "${gcc_root}/bin/gcc" || {
        echo "error: gcc-toolset-15 is required (GCC 15)" >&2
        exit 1
      }
      if [ -f /opt/rh/gcc-toolset-15/enable ]; then
        # shellcheck disable=SC1091
        source /opt/rh/gcc-toolset-15/enable
      fi
      export PATH="${gcc_root}/bin:${PATH}"
      gcc_flags="--gcc-toolchain=${gcc_root} --gcc-triple=$(gcc -dumpmachine)"
      if [ -z "${LLVM_RUNTIMES_CMAKE_ARGS_VALUE}" ]; then
        LLVM_RUNTIMES_CMAKE_ARGS_VALUE="-DCMAKE_C_FLAGS=${gcc_flags};-DCMAKE_CXX_FLAGS=${gcc_flags}"
        LLVM_RUNTIMES_CMAKE_ARGS_VALUE="${LLVM_RUNTIMES_CMAKE_ARGS_VALUE};-DOPENMP_TEST_FLAGS=${gcc_flags}"
      fi
      ;;
  esac

  mkdir -p "${build_tree}" "${install_dir}" "$(dirname "${llvm_tar}")"
  if [ "${IN_DOCKER:-}" = "1" ]; then
    export HOME="${build_tree}/.home"
    mkdir -p "${HOME}"
  fi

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
    build_and_install_llvm
  fi

  if [ "${SKIP_ARCHIVE:-0}" = "1" ]; then
    echo "Skipping LLVM archive packaging (SKIP_ARCHIVE=1)"
  else
    package_llvm_tar
  fi
fi

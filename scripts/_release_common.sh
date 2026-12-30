#!/usr/bin/env bash
# Shared manylinux helpers for scripts/release.sh and scripts/_release_llvm.sh.

set_manylinux_defaults() {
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
}

prepare_git_auth() {
  GIT_AUTH_ARGS=()
  if [ -n "${GITHUB_TOKEN:-}" ]; then
    local header
    header="AUTHORIZATION: basic $(printf 'x-access-token:%s' "${GITHUB_TOKEN}" | base64 | tr -d '\n')"
    GIT_AUTH_ARGS=(-c "http.extraheader=${header}")
  fi
}

prepare_docker_run() {
  # Containers on the default bridge cannot resolve mirrors.almalinux.org
  # (dnf fails with "Couldn't resolve host name"): on the x64 runner host,
  # Calico NOTRACKs all UDP in the raw table, which disables conntrack and
  # stops Docker from masquerading the container's DNS queries. Share the
  # host network namespace so the build avoids the bridge NAT entirely.
  DOCKER_RUN_ARGS=(run --rm -i --network host)
  DOCKER_ENV_ARGS=()
  for proxy_var in http_proxy https_proxy ftp_proxy no_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY NO_PROXY ALL_PROXY all_proxy; do
    if [ -n "${!proxy_var:-}" ]; then
      DOCKER_ENV_ARGS+=(-e "${proxy_var}=${!proxy_var}")
    fi
  done
  if [ -t 0 ] && [ -t 1 ]; then
    DOCKER_RUN_ARGS+=(-t)
  fi

  local host_arch
  case "$(uname -m)" in
    x86_64|amd64) host_arch="x86_64" ;;
    riscv64) host_arch="riscv64" ;;
    *) host_arch="$(uname -m)" ;;
  esac
  if [ "${host_arch}" = "${TARGET_ARCH}" ] && [ -z "${DOCKER_PLATFORM+x}" ]; then
    DOCKER_PLATFORM=""
  else
    DOCKER_PLATFORM="${DOCKER_PLATFORM:-${DEFAULT_DOCKER_PLATFORM}}"
  fi
  if [ -n "${DOCKER_PLATFORM}" ]; then
    DOCKER_RUN_ARGS+=(--platform "${DOCKER_PLATFORM}")
  fi
  if [ "${TARGET_ARCH}" = "riscv64" ]; then
    DOCKER_RUN_ARGS+=(--security-opt seccomp=unconfined)
  fi
  DOCKER_RUN_ARGS+=(
    -v /tmp/buddy_mlir_docker_dnf_cache:/var/cache/dnf
    -v /tmp/buddy_mlir_docker_pip_cache:/workspace/.cache/pip
  )
}

prepare_python_env() {
  local python="${1:-/opt/python/cp312-cp312/bin/python}"
  [ -x "${python}" ] || { echo "error: Python interpreter not found: ${python}" >&2; exit 1; }
  export PATH="$(dirname "${python}"):$PATH"
  PYBIN="${python}"
}

prepare_gcc_env() {
  local gcc_root=""
  local gcc_flags=""
  case "${TARGET_ARCH}" in
    x86_64|riscv64)
      local toolset="/opt/rh/gcc-toolset-15"
      if [ ! -x "${toolset}/root/usr/bin/gcc" ]; then
        if command -v dnf >/dev/null 2>&1; then
          init_dnf_args
          dnf "${DNF_INSTALL_ARGS[@]}" gcc-toolset-15
        fi
      fi
      [ -x "${toolset}/root/usr/bin/gcc" ] || {
        echo "error: gcc-toolset-15 is required (GCC 15)" >&2
        exit 1
      }
      if [ -f "${toolset}/enable" ]; then
        # shellcheck disable=SC1091
        source "${toolset}/enable"
      fi
      export PATH="${toolset}/root/usr/bin:${PATH}"
      gcc_root="${toolset}/root/usr"
      ;;
  esac
  if [ -n "${gcc_root}" ]; then
    gcc_flags="--gcc-toolchain=${gcc_root} --gcc-triple=$(gcc -dumpmachine)"
    if [ -z "${LLVM_RUNTIMES_CMAKE_ARGS_VALUE:-}" ]; then
      LLVM_RUNTIMES_CMAKE_ARGS_VALUE="-DCMAKE_C_FLAGS=${gcc_flags};-DCMAKE_CXX_FLAGS=${gcc_flags}"
      LLVM_RUNTIMES_CMAKE_ARGS_VALUE="${LLVM_RUNTIMES_CMAKE_ARGS_VALUE};-DOPENMP_TEST_FLAGS=${gcc_flags}"
    fi
  fi
}

init_dnf_args() {
  DNF_INSTALL_ARGS=(--setopt=keepcache=1 install -y)
  if [ "${TARGET_ARCH}" = "riscv64" ]; then
    DNF_INSTALL_ARGS+=(--nobest)
  fi
}

init_pip_index_args() {
  PIP_INDEX_ARGS=()
  if [ "${TARGET_ARCH}" = "riscv64" ]; then
    PIP_INDEX_ARGS=(
      --extra-index-url https://ruyirepo.ruyicommunity.cn/pypi/simple/
      --extra-index-url https://pypi.riseproject.dev/simple/
    )
  fi
}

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

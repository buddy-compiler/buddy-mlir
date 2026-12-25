#!/usr/bin/env bash
# Build, install, slim and package LLVM.
#
# Usage:
#   scripts/build_llvm.sh <release|ci-cache>
#
# Shared environment:
#   LLVM_SRC          llvm-project checkout (contains llvm/)
#   LLVM_BUILD_TREE   CMake build directory
#   LLVM_INSTALL_DIR  install prefix
#   PYTHON            Python interpreter for the MLIR Python bindings and lit
#   LLVM_ARCHIVE_DIR  directory for the packaged .tar.zst
#
# release profile:
#   Packages the install for GitHub releases (assertions off, extra targets,
#   stable ABI, drops MLIR Python packages) and writes the stamp used by
#   scripts/release.sh's LLVM_CACHE_MODE cache.
#   Extra env:
#     LLVM_ARTIFACT_SUFFIX  suffix used in llvm-<version>-<suffix>.tar.zst
#     LLVM_RUNTIMES_CMAKE_ARGS  optional OpenMP runtime CMake args
#
# ci-cache profile:
#   Packages the install for the ephemeral CI LLVM cache (assertions on, CI
#   targets, keeps MLIR Python packages and libomp where Buddy expects them),
#   and writes LLVM_ARCHIVE_DIR/llvm.tar.zst.
set -euo pipefail

mode="${1:?usage: scripts/build_llvm.sh <release|ci-cache>}"

llvm_src="${LLVM_SRC:?LLVM_SRC is required}"
build_tree="${LLVM_BUILD_TREE:?LLVM_BUILD_TREE is required}"
install_dir="${LLVM_INSTALL_DIR:?LLVM_INSTALL_DIR is required}"
python="${PYTHON:?PYTHON is required}"
archive_dir="${LLVM_ARCHIVE_DIR:?LLVM_ARCHIVE_DIR is required}"

case "${mode}" in
  release)
    projects="mlir;clang;lld"
    targets="host;RISCV;NVPTX;AMDGPU"
    assertions=OFF
    stable_abi=ON
    checks_required=0
    ccache_launcher=0
    clean=0
    keep_python_packages=0
    stage_python_packages=0
    copy_libomp=0
    archive_name=""
    artifact_suffix="${LLVM_ARTIFACT_SUFFIX:?LLVM_ARTIFACT_SUFFIX is required for release}"
    runtimes_cmake_args_value="${LLVM_RUNTIMES_CMAKE_ARGS:-}"
    ready_stamp="${build_tree}/.manylinux-llvm-ready"
    ;;
  ci-cache)
    projects="mlir;clang"
    targets="host;RISCV"
    assertions=ON
    stable_abi=OFF
    checks_required=1
    ccache_launcher=1
    clean=1
    keep_python_packages=1
    stage_python_packages=1
    copy_libomp=1
    archive_name="llvm.tar.zst"
    artifact_suffix=""
    runtimes_cmake_args_value=""
    if [ "$(uname -m)" = "riscv64" ]; then
      gcc_install_dir="$(dirname "$(g++ -print-libgcc-file-name)")"
      runtimes_cmake_args_value="-DCMAKE_C_FLAGS=--gcc-install-dir=${gcc_install_dir}"
      runtimes_cmake_args_value="${runtimes_cmake_args_value};-DCMAKE_CXX_FLAGS=--gcc-install-dir=${gcc_install_dir}"
      runtimes_cmake_args_value="${runtimes_cmake_args_value};-DCMAKE_HAVE_LIBC_PTHREAD=TRUE"
      runtimes_cmake_args_value="${runtimes_cmake_args_value};-DCMAKE_USE_PTHREADS_INIT=TRUE"
      runtimes_cmake_args_value="${runtimes_cmake_args_value};-DCMAKE_THREAD_LIBS_INIT="
    fi
    ready_stamp=""
    ;;
  *)
    echo "error: unsupported mode '${mode}' (expected release or ci-cache)" >&2
    exit 1
    ;;
esac

if [ "${clean}" = "1" ]; then
  rm -rf "${build_tree}" "${install_dir}"
fi
mkdir -p "${build_tree}" "${install_dir}" "${archive_dir}"

cmake_args=(
  -DLLVM_ENABLE_PROJECTS="${projects}"
  -DLLVM_ENABLE_RUNTIMES="openmp"
  -DLLVM_TARGETS_TO_BUILD="${targets}"
  -DLLVM_ENABLE_ASSERTIONS="${assertions}"
  -DLLVM_ENABLE_DUMP=ON
  -DLLVM_INSTALL_UTILS=ON
  -DCMAKE_BUILD_TYPE=RELEASE
  -DMLIR_ENABLE_BINDINGS_PYTHON=ON
  -DMLIR_ENABLE_PYTHON_STABLE_ABI="${stable_abi}"
  -DPython3_EXECUTABLE="${python}"
  -DPython_EXECUTABLE="${python}"
  -DCMAKE_INSTALL_PREFIX="${install_dir}"
)
if [ -n "${runtimes_cmake_args_value}" ]; then
  cmake_args+=("-DRUNTIMES_CMAKE_ARGS=${runtimes_cmake_args_value}")
fi
if [ "${ccache_launcher}" = "1" ] && command -v ccache >/dev/null 2>&1; then
  cmake_args+=(
    -DCMAKE_C_COMPILER_LAUNCHER=ccache
    -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
  )
fi

cmake -G Ninja -S "${llvm_src}/llvm" -B "${build_tree}" "${cmake_args[@]}"

check_targets=(check-clang check-mlir check-openmp)
if command -v ccache >/dev/null 2>&1; then
  ccache -z || true
fi
if [ "${checks_required}" = "1" ]; then
  ninja -C "${build_tree}" "${check_targets[@]}"
else
  ninja -C "${build_tree}" "${check_targets[@]}" || true
fi
if command -v ccache >/dev/null 2>&1; then
  ccache -s || true
fi

cmake --build "${build_tree}" --target install --parallel "$(nproc)"

install_llvm_lit() {
  local prefix="$1"
  local lit_src="${llvm_src}/llvm/utils/lit"
  local lit_build_src="${build_tree}/llvm-lit-src"
  local lit_packages="${prefix}/python-packages"

  mkdir -p "${prefix}/bin"
  test -d "${lit_src}" || {
    echo "error: LLVM lit source package not found: ${lit_src}" >&2
    exit 1
  }
  rm -rf "${lit_packages}" "${lit_build_src}"
  cp -a "${lit_src}" "${lit_build_src}"
  "${python}" -m pip install --no-deps --no-compile --target "${lit_packages}" "${lit_build_src}"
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

install_llvm_lit "${install_dir}"

if [ "${stage_python_packages}" = "1" ]; then
  # Buddy's CMake/lit configuration looks for the MLIR Python packages under
  # LLVM_BINARY_DIR/tools/mlir/python_packages/mlir_core.
  mlir_py_src="${install_dir}/python_packages/mlir_core"
  if [ ! -d "${mlir_py_src}" ]; then
    mlir_py_src="${build_tree}/tools/mlir/python_packages/mlir_core"
  fi
  if [ -d "${mlir_py_src}" ]; then
    mkdir -p "${install_dir}/tools/mlir/python_packages"
    rm -rf "${install_dir}/tools/mlir/python_packages/mlir_core"
    cp -a "${mlir_py_src}" "${install_dir}/tools/mlir/python_packages/mlir_core"
  fi
fi

if [ "${copy_libomp}" = "1" ]; then
  # Buddy's CMake and lit tests look for libomp*.so directly in lib/.
  while IFS= read -r -d '' lib; do
    cp -a "${lib}" "${install_dir}/lib/"
  done < <(find "${install_dir}/lib" -mindepth 2 -maxdepth 3 -name 'libomp*.so*' -print0)
fi

# The install is packaged and downloaded by every downstream, and most of it is
# developer tooling nobody links against. Strip it and drop the MLIR Python
# bindings for release packaging so the tarball fits in one release asset.
# Work on a copy: the install directory is cached across release runs, and
# stripping it in place makes the next run's RPATH install step fail.
slim_llvm_copy() {
  local staging="$1"
  rm -rf "${staging}"
  cp -a "${install_dir}" "${staging}"
  find "${staging}/bin" -type f -perm -u+x ! -name lit ! -name llvm-lit \
    -exec strip --strip-all {} + 2>/dev/null || true
  find "${staging}/lib" -maxdepth 1 -name "*.so*" -type f \
    -exec strip --strip-unneeded {} + 2>/dev/null || true
  if [ "${keep_python_packages}" != "1" ]; then
    rm -rf "${staging}/python_packages"
  fi
}

package_llvm_install() {
  local version_file package_version out_name package_staging archive_tmp
  version_file="$(find "${install_dir}" -path '*/cmake/llvm/LLVMConfigVersion.cmake' | head -n 1)"
  package_version="$(sed -nE 's/^[[:space:]]*set\(PACKAGE_VERSION[[:space:]]+"([^"]+)".*/\1/p' "${version_file}" | head -n 1)"
  package_version="${package_version:-unknown}"
  if [ "${mode}" = "release" ]; then
    out_name="llvm-${package_version}-${artifact_suffix}.tar.zst"
  else
    out_name="${archive_name}"
  fi
  package_staging="${build_tree}/dist-slim"
  archive_tmp="${archive_dir}/.${out_name}.tmp.$$"
  slim_llvm_copy "${package_staging}"
  tar -C "${package_staging}" -cf - . \
    | zstd -q -19 --long=27 -T0 -o "${archive_tmp}"
  rm -rf "${package_staging}"
  mv -f "${archive_tmp}" "${archive_dir}/${out_name}"
  echo "LLVM archive: ${archive_dir}/${out_name}"
}

package_llvm_install

if [ -n "${ready_stamp}" ]; then
  mkdir -p "$(dirname "${ready_stamp}")"
  printf 'ready\n' > "${ready_stamp}"
fi

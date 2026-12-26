#!/usr/bin/env bash
# Build, install, slim and package LLVM for both the release containers
# (scripts/release.sh) and the PR CI cache (ci-common).
#
# Both use the same release LLVM configuration: mlir/clang/lld, host/RISCV/
# NVPTX/AMDGPU targets, assertions off and the MLIR stable Python ABI.
#
# Required environment:
#   LLVM_SRC, LLVM_BUILD_TREE, LLVM_INSTALL_DIR, PYTHON, LLVM_ARCHIVE_DIR
#
# Optional environment:
#   LLVM_ARCHIVE_NAME       exact archive file name (otherwise
#                           llvm-<version>-<LLVM_ARTIFACT_SUFFIX>.tar.zst)
#   LLVM_ARTIFACT_SUFFIX    suffix used with the default archive name
#   LLVM_RUNTIMES_CMAKE_ARGS  OpenMP runtime CMake args; riscv64 defaults to
#                           the gcc-install-dir workaround when unset
#   LLVM_CHECK_REQUIRED     default 1; release.sh passes 0 to ignore LLVM test
#                           failures
#   LLVM_CLEAN              default 0; pass 1 to remove build/install dirs first
#   SKIP_ARCHIVE            default 0; pass 1 to install without packaging the tar
set -euo pipefail

llvm_src="${LLVM_SRC:?LLVM_SRC is required}"
build_tree="${LLVM_BUILD_TREE:?LLVM_BUILD_TREE is required}"
install_dir="${LLVM_INSTALL_DIR:?LLVM_INSTALL_DIR is required}"
python="${PYTHON:?PYTHON is required}"
archive_dir="${LLVM_ARCHIVE_DIR:?LLVM_ARCHIVE_DIR is required}"
checks_required="${LLVM_CHECK_REQUIRED:-1}"
clean="${LLVM_CLEAN:-0}"
skip_archive="${SKIP_ARCHIVE:-0}"
archive_name="${LLVM_ARCHIVE_NAME:-}"
artifact_suffix="${LLVM_ARTIFACT_SUFFIX:-}"
runtimes_cmake_args_value="${LLVM_RUNTIMES_CMAKE_ARGS:-}"

if [ -z "${runtimes_cmake_args_value}" ] && [ "$(uname -m)" = "riscv64" ]; then
  gcc_install_dir="$(dirname "$(g++ -print-libgcc-file-name)")"
  runtimes_cmake_args_value="-DCMAKE_C_FLAGS=--gcc-install-dir=${gcc_install_dir}"
  runtimes_cmake_args_value="${runtimes_cmake_args_value};-DCMAKE_CXX_FLAGS=--gcc-install-dir=${gcc_install_dir}"
  runtimes_cmake_args_value="${runtimes_cmake_args_value};-DCMAKE_HAVE_LIBC_PTHREAD=TRUE"
  runtimes_cmake_args_value="${runtimes_cmake_args_value};-DCMAKE_USE_PTHREADS_INIT=TRUE"
  runtimes_cmake_args_value="${runtimes_cmake_args_value};-DCMAKE_THREAD_LIBS_INIT="
fi

if [ "${clean}" = "1" ]; then
  rm -rf "${build_tree}" "${install_dir}"
fi
mkdir -p "${build_tree}" "${install_dir}" "${archive_dir}"

cmake_args=(
  -DLLVM_ENABLE_PROJECTS="mlir;clang;lld"
  -DLLVM_ENABLE_RUNTIMES="openmp"
  -DLLVM_TARGETS_TO_BUILD="host;RISCV;NVPTX;AMDGPU"
  -DLLVM_ENABLE_ASSERTIONS=OFF
  -DLLVM_ENABLE_DUMP=ON
  -DLLVM_INSTALL_UTILS=ON
  -DCMAKE_BUILD_TYPE=RELEASE
  -DMLIR_ENABLE_BINDINGS_PYTHON=ON
  -DMLIR_ENABLE_PYTHON_STABLE_ABI=ON
  -DPython3_EXECUTABLE="${python}"
  -DPython_EXECUTABLE="${python}"
  -DCMAKE_INSTALL_PREFIX="${install_dir}"
)
if [ -n "${runtimes_cmake_args_value}" ]; then
  cmake_args+=("-DRUNTIMES_CMAKE_ARGS=${runtimes_cmake_args_value}")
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
  local lit_packages="${prefix}/python-packages"

  mkdir -p "${prefix}/bin"
  test -d "${lit_src}/lit" || {
    echo "error: LLVM lit source package not found: ${lit_src}" >&2
    exit 1
  }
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

install_llvm_lit "${install_dir}"

# Buddy's CMake and lit tests look for libomp*.so directly in lib/.
while IFS= read -r -d '' lib; do
  cp -a "${lib}" "${install_dir}/lib/"
done < <(find "${install_dir}/lib" -mindepth 2 -maxdepth 3 -name 'libomp*.so*' -print0)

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

package_llvm_install() {
  local version_file package_version out_name package_staging archive_tmp
  version_file="$(find "${install_dir}" -path '*/cmake/llvm/LLVMConfigVersion.cmake' | head -n 1)"
  package_version="$(sed -nE 's/^[[:space:]]*set\(PACKAGE_VERSION[[:space:]]+"([^"]+)".*/\1/p' "${version_file}" | head -n 1)"
  package_version="${package_version:-unknown}"
  if [ -n "${archive_name}" ]; then
    out_name="${archive_name}"
  else
    out_name="llvm-${package_version}-${artifact_suffix:?LLVM_ARTIFACT_SUFFIX or LLVM_ARCHIVE_NAME is required}.tar.zst"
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

if [ "${skip_archive}" = "1" ]; then
  echo "Skipping LLVM archive packaging (SKIP_ARCHIVE=1)"
else
  package_llvm_install
fi

printf 'ready\n' > "${build_tree}/.manylinux-llvm-ready"

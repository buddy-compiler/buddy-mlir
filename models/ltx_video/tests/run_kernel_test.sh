#!/usr/bin/env bash
# Build kernel_test for riscv64 and run it under qemu: the RVV kernels at VLEN
# 128 to 1024, the kernels for the matrix engine at VLEN 1024 with a function
# in place of its instruction, without a TCM, with one, and with threads that
# lose it at times.
# Usage: run_kernel_test.sh <buddy build dir> <llvm bin dir> <riscv gnu toolchain> <work dir>
set -euo pipefail
B="$1"; L="$2"; TC="$3"; S="$4"
H="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$S"
X=(--target=riscv64-unknown-linux-gnu "--sysroot=$TC/sysroot" "--gcc-toolchain=$TC")
"$L/clang" "${X[@]}" -O2 -fPIC -c "$H/../../../runtime/threadpool/BuddyThreadPool.c" -o "$S/tp.o"

# build <name> <threads> <gen_kernel_test.py args> -- <llc args> -- <clang++ args>
build() {
  local name="$1" threads="$2" gen=() llc=(); shift 2
  while [ "$1" != -- ]; do gen+=("$1"); shift; done; shift
  while [ "$1" != -- ]; do llc+=("$1"); shift; done; shift
  PYTHONPATH="$B/python_packages" "${PYTHON:-python3}" "$H/gen_kernel_test.py" "$S/$name.mlir" "${gen[@]}"
  bash "$H/../codegen/lower_kernels.sh" "$B/bin/buddy-opt" "$L" "$S/$name.mlir" "$S/$name.ll" "$threads"
  "$L/llc" -mtriple=riscv64 -target-abi=lp64d -mattr=+m,+a,+f,+d,+c,+v "${llc[@]}" \
    -O3 -filetype=obj -relocation-model=pic "$S/$name.ll" -o "$S/$name.o"
  # The buffers of the kernels end at a page that cannot be accessed.
  "$L/llvm-objcopy" --redefine-sym malloc=guardedMalloc --redefine-sym free=guardedFree "$S/$name.o"
  "$L/clang++" "${X[@]}" -O2 "$@" -c "$H/kernel_test.cpp" -o "$S/$name.t.o"
  "$L/clang++" "${X[@]}" -static "$S/$name.t.o" "$S/$name.o" "$S/tp.o" -o "$S/$name" -lpthread
}
pids=(); logs=(); status=0
build rvv 4 -- -- -march=rv64gc & pids+=($!)
build ime 8 --ime -- -mattr=+zfh,+zvfh,+zvl1024b -riscv-v-vector-bits-max=1024 -- \
  -march=rv64gcv_zfh_zvfh_zvl1024b -DLTX_IME & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

pids=()
run() { # run <log> <vlen> <program> [args]
  local log="$S/$1.txt" v="$2"; shift 2
  timeout 120 "$TC/bin/qemu-riscv64" \
    -cpu "rv64,v=true,vlen=$v,elen=64,vext_spec=v1.0,zfh=true,zvfh=true" "$@" > "$log" 2>&1 &
  pids+=($!); logs+=("$log")
}
for v in 128 256 512 1024; do run "rvv-vlen$v" "$v" "$S/rvv"; done
for tcm in none all some; do run "ime-tcm-$tcm" 1024 "$S/ime" "$tcm"; done
for i in "${!pids[@]}"; do
  code=0; wait "${pids[$i]}" || code=$?
  echo "== $(basename "${logs[$i]}" .txt): exit $code"; cat "${logs[$i]}"
  [ "$code" = 0 ] || status=1
done
exit $status

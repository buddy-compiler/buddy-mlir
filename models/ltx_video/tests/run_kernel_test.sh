#!/usr/bin/env bash
# Build kernel_test for riscv64 and run it under qemu at VLEN 128 to 1024.
# Usage: run_kernel_test.sh <buddy build dir> <llvm bin dir> <riscv gnu toolchain> <work dir>
set -euo pipefail
B="$1"; L="$2"; TC="$3"; S="$4"
H="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$S"
X=(--target=riscv64-unknown-linux-gnu "--sysroot=$TC/sysroot" "--gcc-toolchain=$TC")
python3 "$H/gen_kernel_test.py" "$S/k.mlir"
bash "$H/../codegen/lower_kernels.sh" "$B/bin/buddy-opt" "$L" "$S/k.mlir" "$S/k.ll" 4
"$L/llc" -mtriple=riscv64 -target-abi=lp64d -mattr=+m,+a,+f,+d,+c,+v -O3 \
  -filetype=obj -relocation-model=pic "$S/k.ll" -o "$S/k.o"
"$L/clang" "${X[@]}" -O2 -fPIC -c "$H/../../../runtime/threadpool/BuddyThreadPool.c" -o "$S/tp.o"
"$L/clang++" "${X[@]}" -O2 -march=rv64gc -c "$H/kernel_test.cpp" -o "$S/t.o"
"$L/clang++" "${X[@]}" -static "$S/t.o" "$S/k.o" "$S/tp.o" -o "$S/kernel_test" -lpthread
pids=(); status=0
for v in 128 256 512 1024; do
  timeout 120 "$TC/bin/qemu-riscv64" -cpu "rv64,v=true,vlen=$v,elen=64,vext_spec=v1.0" \
    "$S/kernel_test" > "$S/vlen$v.txt" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || status=1; done
for v in 128 256 512 1024; do echo "== VLEN $v"; cat "$S/vlen$v.txt"; done
exit $status

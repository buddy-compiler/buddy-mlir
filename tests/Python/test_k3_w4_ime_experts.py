# RUN: %PYTHON %s 2>&1 | FileCheck %s
#
# Exact integer A100 IME prefill MoE expert tiles:
# runtime/spacemit/K3ExpertDot.s, runtime/spacemit/K3ExpertTile.cpp,
# and frontend/Python/graph/transform/k3_w4.py (ime_experts=True).

import os
import shutil
import subprocess
import tempfile

from buddy.compiler.graph.transform import k3_w4

SRC = os.environ["BUDDY_SRC_ROOT"]

# 1. Opt-in IR generation: only prefill MoE (m >= 5, threads <= 8) emits
#    calls to @buddy_k3_ime_expert_tile (gate, up, down = 3 calls). Decode
#    (m = 1) and default (ime_experts = False) remain purely inline RVV.
tile_call = "@" + k3_w4.IME_EXPERT_TILE + "("
for rows, enabled, expected_calls in [
    (64, True, 3),
    (1, True, 0),
    (64, False, 0),
]:
    spec = k3_w4.moe_spec(rows, 2048, 768, 128, 8, 8)
    module = k3_w4.gen_kernels([spec], ime_experts=enabled)
    assert module.count("call " + tile_call) == expected_calls, (
        rows,
        enabled,
        module.count("call " + tile_call),
    )
    if expected_calls:
        assert f"func.func private @{k3_w4.IME_EXPERT_TILE}(" in module
        assert "scf.for" in module
print("exact IME expert tile IR selection: ok")
# CHECK: exact IME expert tile IR selection: ok

# 2. Verify runtime/spacemit/K3ExpertDot.s assembles for spacemit-a100.
llvm_mc = shutil.which("llvm-mc")
assert llvm_mc, "llvm-mc not found on PATH"
dot_s = os.path.join(SRC, "runtime", "spacemit", "K3ExpertDot.s")
with tempfile.TemporaryDirectory() as tmp:
    obj = os.path.join(tmp, "K3ExpertDot.o")
    subprocess.run(
        [
            llvm_mc,
            "-triple=riscv64",
            "-mcpu=spacemit-a100",
            "-filetype=obj",
            dot_s,
            "-o",
            obj,
        ],
        check=True,
    )
    assert os.path.getsize(obj) > 0
print("K3ExpertDot.s spacemit-a100 assembly: ok")
# CHECK: K3ExpertDot.s spacemit-a100 assembly: ok

# 3. Verify runtime/spacemit/K3ExpertTile.cpp passes C++17 layout checks.
cxx = shutil.which("clang++") or shutil.which("c++") or shutil.which("g++")
assert cxx, "C++ compiler not found on PATH"
tile_cpp = os.path.join(SRC, "runtime", "spacemit", "K3ExpertTile.cpp")
subprocess.run(
    [cxx, "-std=c++17", "-fsyntax-only", "-Wall", "-Wextra", tile_cpp],
    check=True,
)
print("K3ExpertTile.cpp C++17 syntax and layout: ok")
# CHECK: K3ExpertTile.cpp C++17 syntax and layout: ok

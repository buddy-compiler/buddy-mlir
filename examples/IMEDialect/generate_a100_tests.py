# RUN: %PYTHON %s %t
# RUN: buddy-translate -buddy-to-llvmir %t/a100-kernels.mlir | buddy-llc -mtriple=riscv64 -mcpu=spacemit-a100 -verify-machineinstrs -o /dev/null

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Generate A100 SSA kernels and the scalar hardware regression's dispatch table.

All 21 non-window instructions, supported pack SEWs and immediate values are
covered. Dot kernels chain two SSA accumulations without an intermediate store.
The generated pointer ABI permits linking with a baseline scalar C runner.
"""

import argparse
from pathlib import Path

from buddy_mlir import ir
from buddy_mlir.dialects import ime, llvm


def vector(lanes, element):
    return ir.VectorType.get([lanes], element, scalable=[True])


def generate(directory):
    """Write a100-kernels.mlir and a100-kernels.h to the directory."""
    directory.mkdir(parents=True, exist_ok=True)
    module = ir.Module.create()
    pointer = llvm.PointerType.get()
    signature = ir.TypeAttr.parse("!llvm.func<void (ptr, ptr, ptr, ptr)>")
    declarations = []
    entries = []

    def kernel(op, kind, sign, sew, imm, a_type, b_type, c_type, p_type=None):
        name = f"a100_{op.replace('.', '_')}_{sew}_{imm}"
        # ime.intr.vmadot.hp is ime.intr_vmadot_hp(type, c, a, b, p, group).
        build = getattr(ime, f"intr_{op.replace('.', '_')}")
        with ir.InsertionPoint(module.body):
            function = llvm.func(name, signature)
        entry = function.regions[0].blocks.append(
            *[pointer] * 4, arg_locs=[ir.Location.unknown()] * 4
        )
        with ir.InsertionPoint(entry):
            out, ap, bp, pp = entry.arguments
            a, b = llvm.load(a_type, ap), llvm.load(b_type, bp)
            if kind == "PACK":
                result = build(c_type, a, b, block=imm)
            else:
                result = llvm.load(c_type, out)
                extra = [llvm.load(p_type, pp), imm] if p_type else []
                for _ in range(2):
                    result = build(c_type, result, a, b, *extra)
            llvm.store(result, out)
            llvm.return_()
        declarations.append(
            f"extern void {name}(void *, const void *, const void *, const void *);"
        )
        entries.append(f'  {{"{op}", {kind}, {sign}, {sew}, {imm}, {name}}},')

    integer = ir.IntegerType.get_signless
    i8, i8_pair = vector(8, integer(8)), vector(16, integer(8))
    i32 = vector(4, integer(32))
    f16, f32 = vector(4, ir.F16Type.get()), vector(4, ir.F32Type.get())
    for sign, suffix in enumerate(("", "u", "su", "us")):
        kernel(f"vmadot{suffix}", "DOT", sign, 8, 0, i8, i8, i32)
        for imm in range(8):
            kernel(f"vmadot{suffix}.hp", "HP", sign, 8, imm, i8, i8, f16, f16)
        for imm in range(4):
            kernel(
                f"vmadot{suffix}.sp", "SP", sign, 8, imm, i8_pair, i8, i32, i8
            )
    kernel("vfmadot", "FP", 0, 16, 0, f16, f16, f32)
    for op in ("vpack", "vupack", "vnpack", "vnspack", "vnpack4", "vnspack4"):
        widths = (8, 16, 32, 64) if op in ("vpack", "vupack") else (8, 16, 32)
        if op.endswith("4"):
            widths = (8,)
        for sew in widths:
            wide = op in ("vpack", "vupack")
            a_type = vector(64 // sew, integer(sew))
            c_type = vector(128 // sew, integer(sew))
            if not wide:
                a_type = vector(32 // sew, integer(2 * sew))
                c_type = vector(64 // sew, integer(sew))
            if op.endswith("4"):
                a_type = c_type = i8
            for imm in range(4):
                kernel(op, "PACK", 0, sew, imm, a_type, a_type, c_type)
    module.operation.verify()
    (directory / "a100-kernels.mlir").write_text(str(module))
    header = "\n".join(declarations)
    header += "\nstatic const struct Entry tests[] = {\n"
    header += "\n".join(entries) + "\n};\n"
    (directory / "a100-kernels.h").write_text(header)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    with ir.Context(), ir.Location.unknown():
        generate(parser.parse_args().directory)

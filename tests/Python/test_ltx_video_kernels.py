# RUN: %PYTHON %s 2>&1 | FileCheck %s

# LTX-Video: packing of the weights and lowering of the kernels. Their results
# are checked under qemu by models/ltx_video/tests/run_kernel_test.sh.

import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
CODEGEN = os.path.join(ROOT, "models/ltx_video/codegen")
sys.path.insert(0, CODEGEN)
import ltx_ime  # noqa: E402
from import_ltx_video import _with_buffers  # noqa: E402
from ltx_kernels import KernelSet, pack_matrix  # noqa: E402


def lower(kernels):
    """The return code of lower_kernels.sh and the LLVM IR."""
    bins = os.path.dirname(shutil.which("buddy-opt"))
    script = os.path.join(CODEGEN, "lower_kernels.sh")
    with tempfile.TemporaryDirectory() as d:
        with open(f"{d}/k.mlir", "w") as f:
            f.write(kernels.module())
        r = subprocess.run(
            ["bash", script, f"{bins}/buddy-opt", bins]
            + [f"{d}/k.mlir", f"{d}/k.ll", "8"],
        )
        with open(f"{d}/k.ll") as f:
            return r.returncode, f.read()


kernels = KernelSet("t")
kernels.get("linear", 7, 4, 128)
kernels.get("conv3d", 2, 2, 2, 128, 48)
kernels.get("attn_bias", 6, 100, 128, 2)
kernels.get("attn_pair", 6, 100, 128, 2)
rc, ir = lower(kernels)
# Each has a C interface; gemm_block, which two of them call, has too.
# CHECK: kernels: 0 True
names = [f"@_mlir_ciface_{name}(" for name in kernels.parts]
print("kernels:", rc, len(names) == 5 and all(n in ir for n in names))

# Shapes the kernels do not take are errors.
bad = [("attn", 6, 100, 129, 2), ("attn", 6, 100, 128, 0)]
bad += [("conv3d", 2, 2, 2, 100, 48), ("linear", 7, 3, 128)]
bad += [("linear", 7, 0, 128), ("linear", -7, 128, 128)]
bad += [("attn", 16, 0, 256, 4), ("conv3d", 1, 1, 0, 128, 8)]


def rejected(ime, *args):
    try:
        KernelSet("b", ime).get(*args)
    except ValueError:
        return True
    return False


# CHECK: bad shapes: True True
print("bad shapes:", *(all(rejected(i, *b) for b in bad) for i in (0, 1)))

# Two rows of bf16 weights share a word: 1.0 = 0x3F80, -2.0 = 0xC000.
w = numpy.zeros((2, 128), numpy.float32)
w[0, 0], w[1, 0] = 1.0, -2.0
# CHECK: packed: 0x3f80c000
print("packed:", hex(pack_matrix(w).view(numpy.uint32)[0, 0, 0]))

# The kernels for the matrix engine of the K3 A100 cores.
kernels = KernelSet("i", ime=True)
kernels.get("linear", 7, 128, 128)
kernels.get("conv3d", 2, 2, 2, 128, 48)
# The smallest block of these does not fit the TCM: they do without.
kernels.get("conv3d", 1, 1, 1, 2048, 32)
kernels.get("conv3d", 3, 8, 96, 1024, 1024)
kernels.get("attn", 6, 48, 256, 4)
kernels.get("attn_bias", 6, 48, 256, 4)
kernels.get("attn_pair", 16, 48, 256, 4)
rc, ir = lower(kernels)
# CHECK: ime kernels: 0 True
print("ime kernels:", rc, "@llvm.riscv.ime.vfmadot" in ir)

# fp16 for the matrix engine, times 2^12: 4096 = 0x6C00, -8192 = 0xF000.
w = numpy.zeros((16, 32), numpy.float32)
w[0, 0], w[1, 0] = 1.0, -2.0
# CHECK: packed fp16: 0xf0006c00
print("packed fp16:", hex(ltx_ime.pack_matrix(w).view(numpy.uint32)[0, 0, 0]))

# A concatenation is written in place and passed to a kernel. On tensors, one-shot
# bufferization assumes that the result of a kernel may be any argument, thus
# that %6 and %arg1 may be one buffer, and copies %6. On buffers
# (_with_buffers) it does not.
CONCATENATION = """
func.func private @ltx_f(tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32> attributes {llvm.emit_c_interface}
func.func @subgraph(%arg0: tensor<4xf32>, %arg1: tensor<8xf32>) -> tensor<8xf32> {
  %0 = bufferization.alloc_tensor() : tensor<8xf32>
  %1 = tensor.extract_slice %0[0] [4] [1] : tensor<8xf32> to tensor<4xf32>
  %2 = linalg.copy ins(%arg0 : tensor<4xf32>) outs(%1 : tensor<4xf32>) -> tensor<4xf32>
  %3 = tensor.insert_slice %2 into %0[0] [4] [1] : tensor<4xf32> into tensor<8xf32>
  %4 = tensor.extract_slice %3[4] [4] [1] : tensor<8xf32> to tensor<4xf32>
  %5 = linalg.copy ins(%arg0 : tensor<4xf32>) outs(%4 : tensor<4xf32>) -> tensor<4xf32>
  %6 = tensor.insert_slice %5 into %3[4] [4] [1] : tensor<4xf32> into tensor<8xf32>
  %7 = call @ltx_f(%6, %arg1) : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %7 : tensor<8xf32>
}
"""


def run_passes(module, *passes):
    r = subprocess.run(
        ["buddy-opt", *passes],
        input=module,
        capture_output=True,
        text=True,
        check=True,
    )
    return r.stdout


def bufferized(module):
    options = "bufferize-function-boundaries "
    options += "function-boundary-type-conversion=identity-layout-map"
    return run_passes(module, f"-one-shot-bufferize={options}", "-canonicalize")


# Two copies are the concatenation.
# CHECK: copies: 3 2
tensors, buffers = CONCATENATION, _with_buffers(CONCATENATION)
print(
    "copies:", *(bufferized(m).count("memref.copy") for m in (tensors, buffers))
)

# The kernels take contiguous buffers: rows of a matrix are passed as they are,
# columns are an error.
SLICE = """
func.func private @ltx_f(tensor<2x128xf32>) -> tensor<2x128xf32> attributes {llvm.emit_c_interface}
func.func @subgraph(%arg0: tensor<SOURCExf32>) -> tensor<2x128xf32> {
  %0 = tensor.extract_slice %arg0[OFFSET] [2, 128] [1, 1] : tensor<SOURCExf32> to tensor<2x128xf32>
  %1 = call @ltx_f(%0) : (tensor<2x128xf32>) -> tensor<2x128xf32>
  return %1 : tensor<2x128xf32>
}
"""


def slice_of(source, offset):
    text = SLICE.replace("SOURCE", source).replace("OFFSET", offset)
    try:
        text = bufferized(_with_buffers(text))
    except subprocess.CalledProcessError:
        return "error"
    return "passed" if "memref.copy" not in text else "copied"


# CHECK: rows: passed columns: error
print(
    "rows:", slice_of("8x128", "3, 0"), "columns:", slice_of("2x256", "0, 64")
)

# The passes of lower_to_obj.sh free the result of a kernel after its last use,
# not at the end of the function.
CHAIN = """
func.func private @ltx_f(tensor<8xf32>) -> tensor<8xf32> attributes {llvm.emit_c_interface}
func.func @subgraph(%arg0: tensor<8xf32>) -> tensor<8xf32> {
  %0 = call @ltx_f(%arg0) : (tensor<8xf32>) -> tensor<8xf32>
  %1 = call @ltx_f(%0) : (tensor<8xf32>) -> tensor<8xf32>
  %2 = call @ltx_f(%1) : (tensor<8xf32>) -> tensor<8xf32>
  return %2 : tensor<8xf32>
}
"""
with open(os.path.join(CODEGEN, "lower_to_obj.sh")) as f:
    passes = re.search(r"DEALLOCATE=\((.*?)\)", f.read(), re.S)[1].split()
text = run_passes(bufferized(_with_buffers(CHAIN)), *passes)
steps = re.findall(r"memref\.alloc\(|call @ltx_f|memref\.dealloc|return", text)
# CHECK: buffers: alloc call alloc call dealloc alloc call dealloc return
short = {"memref.alloc(": "alloc", "call @ltx_f": "call"}
short["memref.dealloc"] = "dealloc"
print("buffers:", *(short.get(s, s) for s in steps))

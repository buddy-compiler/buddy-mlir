#!/usr/bin/env python3
# ===- gen_kernel_test.py - The kernels of kernel_test.cpp ----------------===//
#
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
#
# ===----------------------------------------------------------------------===//
#
# Writes the kernels of kernel_test.cpp: small shapes that cover the full tiles,
# the remainders and the paddings. With --ime those of ltx_ime.py, which call
# the function `vfmadot` of kernel_test.cpp in place of the instruction.
# Usage: gen_kernel_test.py <out.mlir> [--ime]
#
# ===----------------------------------------------------------------------===//

import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../codegen")
)
from ltx_kernels import KernelSet  # noqa: E402

ime = "--ime" in sys.argv
ks = KernelSet("t", ime)
ks.get("conv3d", 3, 4, 7, 128, 48)
ks.get("conv3d", 2, 3, 5, 128, 256)
if ime:
    # Less TCM, for a small convolution in several blocks: 8 + 2 rows of two
    # tiles by 2 + 1 panels; 3 + 3 + 3 + 1 rows by 1 panel, 12 units for the 8
    # threads; no block fits, without the TCM.
    for tcm in (32 * 1024, 12 * 1024, 4 * 1024):
        ks.get("conv3d", 2, 5, 17, 128, 96, tcm=tcm)
    ks.get("linear", 13, 128, 128)
    ks.get("linear", 36, 640, 320)
    ks.get("attn", 23, 144, 256, 4)
    ks.get("attn_bias", 7, 128, 256, 4)
    ks.get("attn_pair", 16, 48, 256, 4)
else:
    ks.get("linear", 13, 6, 128)
    ks.get("linear", 164, 2100, 256)
    ks.get("attn", 23, 140, 128, 2)
    ks.get("attn_bias", 7, 128, 128, 2)
    ks.get("attn_pair", 7, 132, 128, 2)
text = ks.module()
if ime:
    a, c = "vector<[4]xf16>", "vector<[4]xf32>"
    call = "func.call @vfmadot("
    text = text.replace('"ime.intr.vfmadot"(', call).replace(
        "module {",
        f"module {{\nfunc.func private @vfmadot({c}, {a}, {a}) -> {c}",
    )
    assert "ime.intr" not in text and call in text
with open(sys.argv[1], "w") as f:
    f.write(text)

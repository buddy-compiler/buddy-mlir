#!/usr/bin/env python3
# Writes the kernels of kernel_test.cpp (kernels.mlir): small shapes that
# cover the full tiles, the remainders and the paddings.
import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../codegen")
)
from ltx_kernels import KernelSet  # noqa: E402

ks = KernelSet("t")
ks.get("linear", 13, 6, 128)
ks.get("linear", 164, 2100, 256)
ks.get("conv3d", 3, 4, 7, 128, 48)
ks.get("conv3d", 2, 3, 5, 128, 256)
ks.get("attn", 23, 140, 128, 2)
ks.get("attn_bias", 7, 128, 128, 2)
ks.get("attn_pair", 7, 132, 128, 2)
with open(sys.argv[1], "w") as f:
    f.write(ks.module())

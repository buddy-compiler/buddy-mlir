# RUN: %PYTHON %s

import os
import sys

import numpy

sys.path.insert(
    0,
    os.path.join(
        os.environ["BUDDY_SRC_ROOT"], "models", "embeddinggemma", "codegen"
    ),
)
from embeddinggemma_ime import pack_weight  # noqa: E402

# Two K steps and two N tiles exercise both packed dimensions. The residual
# fits within half of an FP16 ULP at the scaled high component.
k, n = 16, 128
row, col = numpy.indices((k, n))
index = row * n + col
high = 16384.0 + 16.0 * (index % 257)
high[1::2] *= -1
low = 16.0 * (index % 509 - 254)
weight = ((high + low / 2048.0) / 8.0).astype(numpy.float32)

# This entry rounds to a high FP16 subnormal, flushed to negative zero.
weight[0, 0] = -(2.0**-20)
high[0, 0], low[0, 0] = -0.0, -(2.0**-6)

packed, exponent = pack_weight(weight)
assert exponent == 3
assert packed.dtype == numpy.float32 and packed.shape == weight.shape
assert packed.nbytes == weight.nbytes and packed.flags.c_contiguous

# An A100 B operand stores eight consecutive K lanes per column, then
# advances through the K steps before moving to the next 64-column tile.
tile = (col // 64) * (k // 8) + row // 8
offset = (tile * 64 + col % 64) * 8 + row % 8
actual = packed.view(numpy.uint16).reshape(2, -1)[:, offset]
expected = numpy.stack((high, low)).astype(numpy.float16).view(numpy.uint16)
numpy.testing.assert_array_equal(actual, expected)

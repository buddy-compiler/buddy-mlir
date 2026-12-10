"""Lower the static CPU INTER_AREA resize with separable coefficient tables."""

import math

import buddy_mlir.ir as ir
import numpy as np
from buddy_mlir.dialects import tensor

from ._lanczos2d import _resize_axis, _zero_tensor
from .utils import _argument, _index, _loops


def _area_row(index, input_size, ratio):
    left = index * ratio
    right = left + ratio
    width = min(ratio, input_size - left)
    last = min(math.floor(right), input_size - 1)
    first = min(math.ceil(left), last)
    weights = []
    start = first
    if first - left > 1e-3:
        start -= 1
        weights.append((first - left) / width)
    weights.extend([1 / width] * (last - first))
    if right - last > 1e-3:
        weights.append(min(right - last, 1, width) / width)
    return start, weights


def _linear_row(index, input_size, ratio, scale):
    start = math.floor(index * ratio)
    if start >= input_size - 1:
        return input_size - 1, [1]
    fraction = np.float32((index + 1) - (start + 1) * scale)
    fraction = (
        np.float32(0)
        if fraction <= 0
        else fraction - np.float32(math.floor(fraction))
    )
    return start, [np.float32(1) - fraction, fraction]


def _axis_tables(input_size, output_size, scale, linear, dtype):
    ratio = 1 / scale
    starts = np.empty(output_size, dtype=np.int64)
    sizes = np.empty(output_size, dtype=np.int64)
    weights = np.zeros(
        (output_size, 2 if linear else math.ceil(ratio) + 1), dtype=dtype
    )
    for index in range(output_size):
        start, row = (
            _linear_row(index, input_size, ratio, scale)
            if linear
            else _area_row(index, input_size, ratio)
        )
        if not row:
            raise NotImplementedError("area resize produced an empty footprint")
        starts[index], sizes[index] = start, len(row)
        # ATen stores the weights in float precision even for double input.
        weights[index, : len(row)] = np.asarray(row, dtype=np.float32)
    return starts, sizes, weights


def _fixed_point_table(table):
    starts, sizes, weights = table
    maximum = float(weights.max())
    precision = next(
        (
            bits
            for bits in range(22)
            if int(0.5 + maximum * (1 << (bits + 1))) >= (1 << 15)
        ),
        22,
    )
    fixed = np.floor(0.5 + weights * (1 << precision)).astype(np.int32)
    return (starts, sizes, fixed), precision


def upsample_inter_area2d(node, symbol_table):
    source = symbol_table[(str(node.args[0]), 0)]
    ty = ir.RankedTensorType(source.type)
    shape, dtype = list(ty.shape), ty.element_type
    if str(dtype) not in ("f32", "f64", "ui8"):
        raise NotImplementedError(
            "CPU area resize requires float32/float64/uint8"
        )
    output = list(node.tensor_meta["shape"])
    if len(output) != 4 or output[:2] != shape[:2] or min(output[2:]) <= 0:
        raise ValueError("invalid area resize output shape")
    supplied = [_argument(node, 2, "scales_h"), _argument(node, 3, "scales_w")]
    scales = [
        new / old if value is None or value <= 0 else float(value)
        for old, new, value in zip(shape[2:], output[2:], supplied, strict=True)
    ]
    for old, new, value in zip(shape[2:], output[2:], supplied, strict=True):
        if value is not None and value > 0 and math.floor(old * value) != new:
            raise ValueError("area resize output size disagrees with the scale")
    if shape == output:
        return _copy_tensor(source, shape, dtype)
    # An expanding axis selects the two-tap weights for both axes.
    linear = any(scale > 1 for scale in scales)
    cast = np.float32 if str(dtype) == "f32" else np.float64
    result = source
    for axis in (3, 2):
        scale = scales[axis - 2]
        if shape[axis] == output[axis] and (not linear or scale == 1):
            continue
        table = _axis_tables(shape[axis], output[axis], scale, linear, cast)
        precision = None
        if str(dtype) == "ui8":
            table, precision = _fixed_point_table(table)
        result, shape = _resize_axis(
            result, shape, axis, output[axis], table, dtype, precision=precision
        )
    return result


def _copy_tensor(source, shape, dtype):
    # Interpolation with no filtering still returns independent storage.
    zero, one = _index(0), _index(1)
    initial = (
        tensor.EmptyOp(shape, dtype).result
        if isinstance(dtype, ir.IntegerType)
        else _zero_tensor(shape, dtype)
    )

    def copy(indices, states):
        value = tensor.ExtractOp(source, list(indices)).result
        return [tensor.InsertOp(value, states[0], list(indices)).result]

    return _loops(
        [(zero, _index(size), one) for size in shape], [initial], copy
    )[0]

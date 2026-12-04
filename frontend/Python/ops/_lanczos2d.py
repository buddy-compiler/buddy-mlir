"""Lower ATen Lanczos-3 antialiased resampling with separable CPU weights."""

import math

import buddy_mlir.ir as ir
import numpy as np
from buddy_mlir.dialects import arith, tensor

from .utils import _argument, _index, _integer_sign_cast, _loops


def _zero_tensor(shape, element_type):
    if 0 in shape:
        return tensor.EmptyOp(shape, element_type).result
    result_type = ir.RankedTensorType.get(shape, element_type)
    value = ir.DenseElementsAttr.get_splat(
        result_type, ir.FloatAttr.get(element_type, 0.0)
    )
    return arith.ConstantOp(result_type, value).result


def _filter(value, cast):
    value = cast(abs(value))
    if value >= 3:
        return cast(0)

    if value == 0:
        return cast(1)
    angle = cast(value * cast(math.pi))
    first = cast(np.sin(angle) / angle)
    # The C++ x / 3.0 expression promotes this sinc to double, even for f32.
    second_angle = (float(value) / 3.0) * math.pi
    second = math.sin(second_angle) / second_angle
    return cast(float(first) * second)


def axis_weights(
    input_size,
    output_size,
    align_corners,
    scale,
    dtype,
    *,
    backward=False,
):
    """Return compact weights, preserving the CPU kernel's scalar precision."""
    cast = np.float32 if dtype == "f32" else np.float64
    if min(input_size, output_size) <= 0:
        raise ValueError("antialias spatial sizes must be positive")
    if input_size == output_size and not backward:
        return (
            np.arange(input_size, dtype=np.int64),
            np.ones(input_size, dtype=np.int64),
            np.ones((input_size, 1), dtype=cast),
        )
    if align_corners:
        ratio = (
            cast(cast(input_size - 1) / cast(output_size - 1))
            if output_size > 1
            else cast(0)
        )
    elif scale is not None and scale > 0:
        ratio = cast(1.0 / scale)
    else:
        ratio = cast(cast(input_size) / cast(output_size))
    if not np.isfinite(ratio):
        raise NotImplementedError(
            "antialias scale must have a finite reciprocal"
        )
    radius = 3
    support = cast(float(ratio) * radius if ratio >= 1 else radius)
    maximum = (
        math.ceil(float(np.float32(support) if backward else support)) * 2 + 1
    )
    starts = []
    sizes = []
    weights = np.zeros((output_size, maximum), dtype=cast)
    reciprocal = cast(1.0 / float(ratio)) if ratio >= 1 else cast(1)
    for output in range(output_size):
        center = cast(float(ratio) * (output + 0.5))
        start = max(int(float(cast(center - support)) + 0.5), 0)
        end = min(int(float(cast(center + support)) + 0.5), input_size)
        count = max(0, min(end - start, maximum))
        if count == 0 and not backward:
            raise NotImplementedError(
                "antialias scale produces an empty input footprint"
            )
        total = cast(0)
        for tap in range(count):
            distance = cast(
                (float(cast(cast(tap + start) - center)) + 0.5)
                * float(reciprocal)
            )
            weight = _filter(distance, cast)
            weights[output, tap] = weight
            total = cast(total + weight)
        if total != 0:
            for tap in range(count):
                weights[output, tap] = cast(weights[output, tap] / total)
        starts.append(start)
        sizes.append(count)
    return (
        np.asarray(starts, dtype=np.int64),
        np.asarray(sizes, dtype=np.int64),
        weights,
    )


def _constant(data, element_type):
    kind = ir.RankedTensorType.get(data.shape, element_type)
    attr = ir.DenseElementsAttr.get(memoryview(data), type=kind)
    return arith.ConstantOp(kind, attr).result


def _resize_axis(
    source, shape, dimension, output_size, tables, dtype, *, precision=None
):
    starts, sizes, weights = tables
    i64 = ir.IntegerType.get_signless(64)
    start_table = _constant(starts, i64)
    size_table = _constant(sizes, i64)
    fixed = precision is not None
    coefficient_type = ir.IntegerType.get_signless(32) if fixed else dtype
    weight_table = _constant(weights, coefficient_type)
    shape = list(shape)
    shape[dimension] = output_size
    zero, one = _index(0), _index(1)
    index_type = ir.IndexType.get()
    initial = (
        tensor.EmptyOp(shape, dtype).result
        if fixed
        else _zero_tensor(shape, dtype)
    )

    def pixel(indices, states):
        output = indices[dimension]
        start = arith.IndexCastOp(
            index_type, tensor.ExtractOp(start_table, [output]).result
        ).result
        count = arith.IndexCastOp(
            index_type, tensor.ExtractOp(size_table, [output]).result
        ).result

        def product(tap):
            position = list(indices)
            position[dimension] = arith.AddIOp(start, tap).result
            value = tensor.ExtractOp(source, position).result
            coefficient = tensor.ExtractOp(weight_table, [output, tap]).result
            if fixed:
                extended = arith.ExtUIOp(
                    coefficient_type,
                    _integer_sign_cast(value, ir.IntegerType.get_signless(8)),
                ).result
                return arith.MulIOp(extended, coefficient).result
            return arith.MulFOp(value, coefficient).result

        first = product(zero)
        add = arith.AddIOp if fixed else arith.AddFOp

        def reduce_taps(taps, scalar):
            return [add(scalar[0], product(taps[0])).result]

        value = _loops([(one, count, one)], [first], reduce_taps)[0]
        if fixed:
            rounding = arith.ConstantOp(
                coefficient_type, 1 << (precision - 1)
            ).result
            shift = arith.ConstantOp(coefficient_type, precision).result
            maximum = arith.ConstantOp(coefficient_type, 255).result
            rounded = arith.ShRUIOp(
                arith.AddIOp(value, rounding).result, shift
            ).result
            value = _integer_sign_cast(
                arith.TruncIOp(
                    ir.IntegerType.get_signless(8),
                    arith.MinUIOp(rounded, maximum).result,
                ).result,
                dtype,
            )
        return [tensor.InsertOp(value, states[0], list(indices)).result]

    result = _loops(
        [(zero, _index(size), one) for size in shape], [initial], pixel
    )[0]
    return result, shape


def upsample_lanczos2d(node, symbol_table):
    source = symbol_table.get((str(node.args[0]), 0))
    source_type = ir.RankedTensorType(source.type)
    shape = list(source_type.shape)
    dtype = source_type.element_type
    if (
        len(shape) != 4
        or any(size < 0 for size in shape)
        or min(shape[1:]) <= 0
    ):
        raise NotImplementedError(
            "antialias upsampling requires a static nonempty NCHW tensor"
        )
    if str(dtype) not in ("f32", "f64"):
        raise NotImplementedError(
            "antialias upsampling currently requires float32/float64"
        )
    output_shape = list(node.tensor_meta["shape"])
    if (
        len(output_shape) != 4
        or output_shape[:2] != shape[:2]
        or min(output_shape[2:]) <= 0
    ):
        raise ValueError("invalid antialias output shape")
    align_corners = bool(_argument(node, 2, "align_corners", False))
    scales = [_argument(node, 3, "scales_h"), _argument(node, 4, "scales_w")]
    result = source
    for dimension in (3, 2):
        if shape[dimension] == output_shape[dimension]:
            continue
        table = axis_weights(
            shape[dimension],
            output_shape[dimension],
            align_corners,
            scales[dimension - 2],
            str(dtype),
        )
        result, shape = _resize_axis(
            result, shape, dimension, output_shape[dimension], table, dtype
        )
    if result is source:
        # Tensor value equality does not permit an observable new alias to input.
        zero, one = _index(0), _index(1)
        initial = _zero_tensor(shape, dtype)

        def copy(indices, states):
            value = tensor.ExtractOp(source, list(indices)).result
            return [tensor.InsertOp(value, states[0], list(indices)).result]

        result = _loops(
            [(zero, _index(size), one) for size in shape], [initial], copy
        )[0]
    return result


def upsample_lanczos2d_backward(node, symbol_table):
    gradient = symbol_table.get((str(node.args[0]), 0))
    kind = ir.RankedTensorType(gradient.type)
    grad_shape = list(kind.shape)
    dtype = kind.element_type
    shape = list(_argument(node, 2, "input_size"))
    output_size = list(_argument(node, 1, "output_size"))
    if str(dtype) not in ("f32", "f64"):
        raise NotImplementedError("AA backward requires float32/float64")
    if (
        len(shape) != 4
        or len(grad_shape) != 4
        or any(size < 0 for size in [*shape, *grad_shape])
        or min(shape[1:]) <= 0
    ):
        raise NotImplementedError(
            "AA backward requires static nonempty NCHW spatial dimensions"
        )
    if (
        len(output_size) != 2
        or min(output_size) <= 0
        or grad_shape != [*shape[:2], *output_size]
    ):
        raise ValueError("grad_output does not match input_size/output_size")
    if list(node.tensor_meta["shape"]) != shape:
        raise ValueError(
            "AA backward output metadata disagrees with input_size"
        )
    align = bool(_argument(node, 3, "align_corners", False))
    scales = [_argument(node, 4, "scales_h"), _argument(node, 5, "scales_w")]
    zero, one = _index(0), _index(1)
    i64 = ir.IntegerType.get_signless(64)
    index_type = ir.IndexType.get()
    tables = []
    for dimension in range(2):
        start, size, weights = axis_weights(
            shape[dimension + 2],
            output_size[dimension],
            align,
            scales[dimension],
            str(dtype),
            backward=True,
        )
        tables.append(
            (
                _constant(start, i64),
                _constant(size, i64),
                _constant(weights, dtype),
            )
        )
    initial = _zero_tensor(shape, dtype)

    def distribute(indices, states):
        n, channel, oh, ow = indices
        value = tensor.ExtractOp(gradient, [n, channel, oh, ow]).result
        ranges = []
        for output, (starts, sizes, _) in zip((oh, ow), tables):
            start = arith.IndexCastOp(
                index_type, tensor.ExtractOp(starts, [output]).result
            ).result
            size = arith.IndexCastOp(
                index_type, tensor.ExtractOp(sizes, [output]).result
            ).result
            ranges.append((start, size))

        def accumulate(taps, tensors):
            y, x = taps
            ih = arith.AddIOp(ranges[0][0], y).result
            iw = arith.AddIOp(ranges[1][0], x).result
            wy = tensor.ExtractOp(tables[0][2], [oh, y]).result
            wx = tensor.ExtractOp(tables[1][2], [ow, x]).result
            # Match the native kernel: (wx * wy) * gradient, then add.
            coefficient = arith.MulFOp(wx, wy).result
            delta = arith.MulFOp(coefficient, value).result
            position = [n, channel, ih, iw]
            previous = tensor.ExtractOp(tensors[0], position).result
            total = arith.AddFOp(previous, delta).result
            return [tensor.InsertOp(total, tensors[0], position).result]

        return _loops(
            [(zero, ranges[0][1], one), (zero, ranges[1][1], one)],
            states,
            accumulate,
        )

    extents = [*shape[:2], *output_size]
    return _loops(
        [(zero, _index(size), one) for size in extents], [initial], distribute
    )[0]

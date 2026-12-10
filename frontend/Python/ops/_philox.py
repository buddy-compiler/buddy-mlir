"""Stateless Philox-4x32-10 key derivation for the CPU ATen schemas."""

import math

import buddy_mlir.ir as ir
from buddy_mlir.dialects import arith, tensor
from buddy_mlir.dialects import math as math_dialect

from .utils import _argument, _index, _integer_sign_cast, _loops


def _constant(kind, value):
    # Signless integer attributes can spell a bit pattern as signed.
    cutoff = 1 << (kind.width - 1)
    signed = value if value < cutoff else value - 2 * cutoff
    return arith.ConstantOp(kind, ir.IntegerAttr.get(kind, signed)).result


def _split(value, i32, i64):
    shift = _constant(i64, 32)
    return (
        arith.TruncIOp(i32, value).result,
        arith.TruncIOp(i32, arith.ShRUIOp(value, shift).result).result,
    )


def _rounds(seed, offset, i32, i64):
    key_a, key_b = _split(seed, i32, i64)
    low, high = _split(offset, i32, i64)
    zero = _constant(i32, 0)
    c0, c1, c2, c3 = low, high, zero, zero
    m0, m1 = (_constant(i64, val) for val in (0xD2511F53, 0xCD9E8D57))
    k0, k1 = (_constant(i32, val) for val in (0x9E3779B9, 0xBB67AE85))
    for round_index in range(10):
        r0 = arith.MulIOp(m0, arith.ExtUIOp(i64, c0).result).result
        r1 = arith.MulIOp(m1, arith.ExtUIOp(i64, c2).result).result
        lo0, hi0 = _split(r0, i32, i64)
        lo1, hi1 = _split(r1, i32, i64)
        c0, c1, c2, c3 = (
            arith.XOrIOp(arith.XOrIOp(hi1, c1).result, key_a).result,
            lo1,
            arith.XOrIOp(arith.XOrIOp(hi0, c3).result, key_b).result,
            lo0,
        )
        if round_index < 9:
            key_a = arith.AddIOp(key_a, k0).result
            key_b = arith.AddIOp(key_b, k1).result
    return c0, c1, c2, c3


def _key_bits(words, i64):
    def join(low, high):
        shifted = arith.ShLIOp(
            arith.ExtUIOp(i64, high).result, _constant(i64, 32)
        ).result
        return arith.OrIOp(arith.ExtUIOp(i64, low).result, shifted).result

    return join(words[0], words[1]), join(words[2], words[3])


def philox_key_split(node, symbol_table):
    key = symbol_table[(str(node.args[0]), 0)]
    return _derive_keys(key, tuple(node.tensor_meta["shape"]))


def _derive_keys(key, output_shape, folded=None):
    key_type = ir.RankedTensorType(key.type)
    shape = tuple(key_type.shape)
    dtype = key_type.element_type
    if str(dtype) != "ui64" or not shape or shape[-1] != 2:
        raise ValueError("Philox key must be uint64 with trailing extent two")
    if any(n < 0 for n in shape):
        raise NotImplementedError("Philox key needs static shapes")
    output = tensor.EmptyOp(output_shape, dtype).result
    if 0 in output_shape:
        return output
    i32, i64 = [ir.IntegerType.get_signless(width) for width in (32, 64)]

    def derive(positions, states):
        key_positions = positions[1:-1] if folded is None else positions[:-1]
        seed, offset = (
            _integer_sign_cast(
                tensor.ExtractOp(key, [*key_positions, _index(axis)]).result,
                i64,
            )
            for axis in (0, 1)
        )
        step = (
            arith.IndexCastOp(i64, positions[0]).result
            if folded is None
            else folded
        )
        offset = arith.AddIOp(offset, step).result
        left, right = _key_bits(_rounds(seed, offset, i32, i64), i64)
        first = arith.CmpIOp(
            arith.CmpIPredicate.eq, positions[-1], _index(0)
        ).result
        selected = _integer_sign_cast(
            arith.SelectOp(first, left, right).result, dtype
        )
        return [tensor.InsertOp(selected, states[0], list(positions)).result]

    bounds = [(_index(0), _index(extent), _index(1)) for extent in output_shape]
    return _loops(bounds, [output], derive)[0]


def philox_key_fold(node, symbol_table):
    key = symbol_table[(str(node.args[0]), 0)]
    data = node.args[1] if len(node.args) > 1 else node.kwargs["data"]
    if not isinstance(data, int):
        raise NotImplementedError(
            "Philox scalar fold requires a static integer"
        )
    folded = _constant(ir.IntegerType.get_signless(64), data % (1 << 64))
    return _derive_keys(key, tuple(node.tensor_meta["shape"]), folded)


def philox_key_fold_tensor(node, symbol_table):
    key = symbol_table[(str(node.args[0]), 0)]
    arg = node.args[1] if len(node.args) > 1 else node.kwargs["data"]
    data = symbol_table[(str(arg), 0)]
    ty = ir.RankedTensorType(data.type)
    if str(ty.element_type) != "ui64" or any(size != 1 for size in ty.shape):
        raise ValueError("Philox fold-in data must contain one uint64 value")
    value = tensor.ExtractOp(data, [_index(0)] * ty.rank).result
    return _derive_keys(
        key,
        tuple(node.tensor_meta["shape"]),
        _integer_sign_cast(value, ir.IntegerType.get_signless(64)),
    )


def _lane_value(words, lane, width, i64):
    if width == 64:

        def join(high, low):
            shifted = arith.ShLIOp(
                arith.ExtUIOp(i64, high).result, _constant(i64, 32)
            ).result
            return arith.OrIOp(shifted, arith.ExtUIOp(i64, low).result).result

        words = (join(words[0], words[1]), join(words[2], words[3]))
    value = words[0]
    for number, word in enumerate(words[1:], 1):
        selected = arith.CmpIOp(
            arith.CmpIPredicate.eq, lane, _constant(i64, number)
        ).result
        value = arith.SelectOp(selected, word, value).result
    return value


def _generate_samples(shape, dtype, key, lanes, sample):
    key_type = ir.RankedTensorType(key.type)
    key_shape = tuple(key_type.shape)
    if any(n < 0 for n in (*shape, *key_shape)):
        raise NotImplementedError("CPU Philox needs static shapes")
    if (
        str(key_type.element_type) != "ui64"
        or not key_shape
        or key_shape[-1] != 2
    ):
        raise ValueError("Philox key must be uint64 with trailing extent two")
    batched = len(key_shape) != 1
    if batched and (
        len(key_shape) != len(shape) + 1
        or any(k != 1 and k != n for k, n in zip(key_shape, shape))
    ):
        raise ValueError("Philox key batch must broadcast to the output")
    output = tensor.EmptyOp(shape, dtype).result
    if 0 in shape:
        return output

    suffix = 0 if not batched else len(shape)
    if batched:
        while suffix > 0 and key_shape[suffix - 1] == 1:
            suffix -= 1
    i64 = ir.IntegerType.get_signless(64)
    i32 = ir.IntegerType.get_signless(32)

    def generate(positions, states):
        key_coords = (
            [
                _index(0) if extent == 1 else pos
                for extent, pos in zip(key_shape, positions)
            ]
            if batched
            else []
        )
        seed, offset = (
            _integer_sign_cast(
                tensor.ExtractOp(key, [*key_coords, _index(selector)]).result,
                i64,
            )
            for selector in (0, 1)
        )
        within = _constant(i64, 0)
        for position, stride in zip(
            positions[suffix:],
            (
                math.prod(shape[axis + 1 :])
                for axis in range(suffix, len(shape))
            ),
            strict=True,
        ):
            part = arith.IndexCastOp(i64, position).result
            if stride != 1:
                part = arith.MulIOp(part, _constant(i64, stride)).result
            within = arith.AddIOp(within, part).result
        count = _constant(i64, lanes)
        chunk = arith.DivUIOp(within, count).result
        lane = arith.RemUIOp(within, count).result
        words = _rounds(seed, arith.AddIOp(offset, chunk).result, i32, i64)
        value = sample(words, lane, positions, i64)
        return [tensor.InsertOp(value, states[0], list(positions)).result]

    bounds = [(_index(0), _index(extent), _index(1)) for extent in shape]
    return _loops(bounds, [output], generate)[0]


def _float(dtype, value):
    return arith.ConstantOp(dtype, ir.FloatAttr.get(dtype, float(value))).result


def _scaled(word, kind, shift):
    return arith.MulFOp(
        arith.UIToFPOp(kind, word).result, _float(kind, math.ldexp(1.0, shift))
    ).result


def _bound(value, positions, output_shape, dtype):
    value_type = ir.RankedTensorType(value.type)
    shape = tuple(value_type.shape)
    trailing = positions[len(positions) - len(shape) :]
    reference = output_shape[len(output_shape) - len(shape) :]
    if len(shape) > len(output_shape) or any(
        size != 1 and size != extent for size, extent in zip(shape, reference)
    ):
        raise ValueError("Philox tensor bound does not broadcast to the output")
    indices = [
        _index(0) if size == 1 else position
        for size, position in zip(shape, trailing)
    ]
    element = tensor.ExtractOp(value, indices).result
    if element.type == dtype:
        return element
    if str(element.type) in ("f16", "bf16") and str(dtype) in ("f16", "bf16"):
        return arith.TruncFOp(
            dtype, arith.ExtFOp(ir.F32Type.get(), element).result
        ).result
    widths = {"f16": 16, "bf16": 16, "f32": 32, "f64": 64}
    if widths[str(element.type)] > widths[str(dtype)]:
        return arith.TruncFOp(dtype, element).result
    return arith.ExtFOp(dtype, element).result


def _uniform_sample(node, symbol_table, dtype, shape):
    digits = {"f16": 11, "bf16": 8, "f32": 24, "f64": 53}[str(dtype)]
    lanes = 2 if str(dtype) == "f64" else 4
    compute = ir.F64Type.get() if lanes == 2 else ir.F32Type.get()
    tensor_bounds = node._torch_op.endswith(".Tensor")
    if tensor_bounds:
        low = symbol_table[(str(_argument(node, 2, "low")), 0)]
        high = symbol_table[(str(_argument(node, 3, "high")), 0)]
    else:
        low = _float(dtype, _argument(node, 2, "low", 0.0))
        high = _float(dtype, _argument(node, 3, "high", 1.0))

    def sample(words, lane, positions, i64):
        word = _lane_value(words, lane, 64 if lanes == 2 else 32, i64)
        mantissa = arith.AndIOp(
            word, _constant(word.type, (1 << digits) - 1)
        ).result
        unit = _scaled(mantissa, compute, -digits)
        left = _bound(low, positions, shape, dtype) if tensor_bounds else low
        right = _bound(high, positions, shape, dtype) if tensor_bounds else high
        if compute != dtype:
            left = arith.ExtFOp(compute, left).result
            right = arith.ExtFOp(compute, right).result
        width = arith.SubFOp(right, left).result
        if compute != dtype:
            width = arith.ExtFOp(
                compute, arith.TruncFOp(dtype, width).result
            ).result
        value = math_dialect.FmaOp(unit, width, left).result
        return (
            arith.TruncFOp(dtype, value).result if compute != dtype else value
        )

    return lanes, sample


def philox_uniform(node, symbol_table):
    source = symbol_table[(str(node.args[0]), 0)]
    key = symbol_table[(str(node.args[1]), 0)]
    output = ir.RankedTensorType(source.type)
    lanes, sample = _uniform_sample(
        node, symbol_table, output.element_type, tuple(output.shape)
    )
    return _generate_samples(
        tuple(output.shape), output.element_type, key, lanes, sample
    )


def _normal_sample(node, dtype):
    lanes = 2 if str(dtype) == "f64" else 4
    compute = ir.F64Type.get() if lanes == 2 else ir.F32Type.get()
    mean = _float(compute, _argument(node, 2, "mean", 0.0))
    stddev = _float(compute, _argument(node, 3, "std", 1.0))
    scale = _float(compute, math.ldexp(1.0, -32))
    float_center = _float(compute, math.ldexp(1.0, -33))
    double_center = _float(compute, math.ldexp(1.0, -65))
    tau = _float(compute, math.tau)
    negative_two = _float(compute, -2.0)

    def pair(first, second):
        radius = math_dialect.SqrtOp(
            arith.MulFOp(negative_two, math_dialect.LogOp(first).result).result
        ).result
        phase = arith.MulFOp(second, tau).result
        return (
            arith.MulFOp(radius, math_dialect.CosOp(phase).result).result,
            arith.MulFOp(radius, math_dialect.SinOp(phase).result).result,
        )

    def sample(words, lane, positions, i64):
        if lanes == 2:

            def interval(high, low):
                frac = arith.AddFOp(
                    _scaled(low, compute, -64), double_center
                ).result
                return math_dialect.FmaOp(
                    arith.UIToFPOp(compute, high).result, scale, frac
                ).result

            values = pair(
                interval(words[0], words[1]), interval(words[2], words[3])
            )
        else:
            samples = [
                math_dialect.FmaOp(
                    arith.UIToFPOp(compute, word).result, scale, float_center
                ).result
                for word in words
            ]
            values = (*pair(*samples[:2]), *pair(*samples[2:]))
        result = math_dialect.FmaOp(
            _lane_value(values, lane, 32, i64), stddev, mean
        ).result
        return (
            arith.TruncFOp(dtype, result).result if compute != dtype else result
        )

    return lanes, sample


def philox_normal(node, symbol_table):
    source = symbol_table[(str(node.args[0]), 0)]
    key = symbol_table[(str(node.args[1]), 0)]
    output = ir.RankedTensorType(source.type)
    lanes, sample = _normal_sample(node, output.element_type)
    return _generate_samples(
        tuple(output.shape), output.element_type, key, lanes, sample
    )


def _integer_sample(node, dtype):
    width = ir.IntegerType(dtype).width
    lanes = 2 if width == 64 else 4
    sample_width = 64 if width == 64 else 32
    unsigned = str(dtype).startswith("ui")
    lower_limit = 0 if unsigned else -(1 << (width - 1))
    upper_limit = (1 << width) if unsigned else (1 << (width - 1))
    low = _argument(node, 2, "low")
    high = _argument(node, 3, "high")
    lo = lower_limit if low is None else int(low)
    hi = upper_limit if high is None else int(high)
    full = lo == lower_limit and high is None
    # The CPU kernel subtracts in the unsigned sample type. Only the
    # unbounded-high fast path uses the raw word when the range wraps to zero.
    count = (hi - lo) % (1 << sample_width)
    if not full and count == 0:
        raise ValueError("Philox randint requires a nonempty sample interval")
    if sample_width == 32 and count >= 2**28 and 2**32 % count:
        raise ValueError(
            "Philox randint interval is too large for its sample size"
        )
    result_type = ir.IntegerType.get_signless(width)

    def sample(words, lane, positions, i64):
        word = _lane_value(words, lane, sample_width, i64)
        if not full:
            reduced = arith.RemUIOp(word, _constant(word.type, count)).result
            word = arith.AddIOp(
                reduced, _constant(word.type, lo % 2**sample_width)
            ).result
        if word.type != result_type:
            word = arith.TruncIOp(result_type, word).result
        return _integer_sign_cast(word, dtype) if unsigned else word

    return lanes, sample


def philox_randint(node, symbol_table):
    source = symbol_table[(str(node.args[0]), 0)]
    key = symbol_table[(str(node.args[1]), 0)]
    output = ir.RankedTensorType(source.type)
    lanes, sample = _integer_sample(node, output.element_type)
    return _generate_samples(
        tuple(output.shape), output.element_type, key, lanes, sample
    )

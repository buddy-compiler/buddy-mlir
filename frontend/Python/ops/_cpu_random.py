"""CPU generator entropy for JIT-compiled floating-point distributions."""

import ctypes
import math
import threading

import numpy as np
import torch
from buddy_mlir import ir
from buddy_mlir.dialects import arith, memref, tensor

from ._lapack import _call_kernel
from .utils import _index, _loops

_errors = threading.local()


@ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t)
def _fill_bits(address, size, bits):
    """Acquire random integers from the same locked CPU generator as eager."""
    if not size:
        return
    try:
        array = (ctypes.c_int64 * size).from_address(address)
        torch.from_numpy(np.ctypeslib.as_array(array)).random_(0, 1 << bits)
    except Exception as error:
        _errors.value = error


@ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t)
def _normal_cb(address, size, is_f64):
    """Sample standard normals from the same locked CPU generator as eager."""
    if not size:
        return
    try:
        torch.from_numpy(_c_float_array(address, size, is_f64)).normal_(
            0.0, 1.0
        )
    except Exception as error:
        _errors.value = error


def register(engine):
    engine.register_runtime("buddy_cpu_uniform_bits", _fill_bits)
    engine.register_runtime("buddy_cpu_normal_f32", _normal_cb)
    engine.register_runtime("buddy_cpu_normal_f64", _normal_cb)
    engine.register_runtime("buddy_cpu_permutation_words", _permutation_words)


def check_errors():
    error = getattr(_errors, "value", None)
    if error is not None:
        del _errors.value
        raise RuntimeError("CPU random generator failed") from error


def uniform(shape, dtype):
    bits = 24 if str(dtype) == "f32" else 53
    count = math.prod(shape)
    ty = ir.IntegerType.get_signless(64)
    raw = memref.AllocOp(ir.MemRefType.get([count], ty), [], []).result
    address = memref.ExtractAlignedPointerAsIndexOp(raw).result
    _call_kernel(
        "buddy_cpu_uniform_bits", [address, _index(count), _index(bits)]
    )
    output = tensor.EmptyOp(shape, dtype).result
    scale = arith.ConstantOp(dtype, 2.0**-bits).result
    first, step = _index(0), _index(1)

    def convert(indices, state):
        offset = first
        for dim, pos in zip(shape, indices):
            offset = arith.AddIOp(
                arith.MulIOp(offset, _index(dim)).result, pos
            ).result
        word = memref.LoadOp(raw, [offset]).result
        number = arith.UIToFPOp(dtype, word).result
        value = arith.MulFOp(number, scale).result
        return [tensor.InsertOp(value, state[0], list(indices)).result]

    return _loops(
        [(first, _index(dim), step) for dim in shape], [output], convert
    )[0]


@ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t)
def _permutation_words(address, count, wide):
    if not count:
        return
    try:
        output = np.ctypeslib.as_array(
            (ctypes.c_int64 * count).from_address(address)
        )
        if wide:
            torch.from_numpy(output).random_(-(1 << 63), None)
            return
        pairs = count // 2
        packed = (
            torch.empty(pairs, dtype=torch.int64)
            .random_(-(1 << 63), None)
            .numpy()
        )
        output[: 2 * pairs : 2] = (packed >> 32) & 0xFFFFFFFF
        output[1 : 2 * pairs : 2] = packed & 0xFFFFFFFF
        if count % 2:
            # The final swap has exactly two possible positions.
            torch.from_numpy(output[-1:]).random_(0, 2)
    except Exception as error:
        _errors.value = error


def permutation(n, dtype):
    # PyTorch uses inside-out Fisher-Yates for very large permutations.
    wide = n >= (2**32 - 1) // 20
    count = n if wide else max(0, n - 1)
    ty = ir.IntegerType.get_signless(64)
    raw = memref.AllocOp(ir.MemRefType.get([count], ty), [], []).result
    address = memref.ExtractAlignedPointerAsIndexOp(raw).result
    _call_kernel(
        "buddy_cpu_permutation_words",
        [address, _index(count), _index(int(wide))],
    )
    output = tensor.EmptyOp([n], dtype).result
    first, step = _index(0), _index(1)

    def initialize(indices, state):
        (i,) = indices
        if isinstance(dtype, ir.IntegerType):
            value = arith.IndexCastOp(dtype, i).result
        else:
            value = arith.UIToFPOp(
                dtype, arith.IndexCastOp(ty, i).result
            ).result
        return [tensor.InsertOp(value, state[0], [i]).result]

    (output,) = _loops([(first, _index(n), step)], [output], initialize)

    def swap(indices, state):
        (i,) = indices
        word = memref.LoadOp(raw, [i]).result
        choices = arith.AddIOp(i, step) if wide else arith.SubIOp(_index(n), i)
        offset = arith.RemUIOp(
            word, arith.IndexCastOp(ty, choices.result).result
        ).result
        j = arith.IndexCastOp(ir.IndexType.get(), offset).result
        if not wide:
            j = arith.AddIOp(i, j).result
        a = tensor.ExtractOp(state[0], [i]).result
        b = tensor.ExtractOp(state[0], [j]).result
        updated = tensor.InsertOp(b, state[0], [i]).result
        return [tensor.InsertOp(a, updated, [j]).result]

    return _loops([(first, _index(count), step)], [output], swap)[0]


def normal(shape, dtype):
    from buddy_mlir.dialects import bufferization

    output = memref.AllocOp(ir.MemRefType.get(shape, dtype), [], []).result
    address = memref.ExtractAlignedPointerAsIndexOp(output).result
    _call_kernel(
        "buddy_cpu_normal_" + str(dtype),
        [address, _index(math.prod(shape)), _index(int(str(dtype) == "f64"))],
        keep_alive=[output],
    )
    return bufferization.ToTensorOp(
        ir.RankedTensorType.get(shape, dtype), output, restrict=True
    )

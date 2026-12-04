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


def register(engine):
    engine.register_runtime("buddy_cpu_uniform_bits", _fill_bits)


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

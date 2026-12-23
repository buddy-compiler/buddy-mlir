"""CPU LAPACK calls for statically shaped tensors."""

import math

import buddy_mlir.ir as ir
from buddy_mlir.dialects import arith, bufferization, func, memref


def matrix_sqrth(node, symbol_table):
    x = symbol_table[(str(node.args[0]), 0)]
    tensor_type = ir.RankedTensorType(x.type)
    shape = list(tensor_type.shape)
    elem = tensor_type.element_type
    if str(elem) not in ("f32", "f64", "complex<f32>", "complex<f64>"):
        raise NotImplementedError(
            "matrix_sqrth requires float32/64 or complex64/128"
        )
    if len(shape) < 2 or shape[-1] != shape[-2] or any(n < 0 for n in shape):
        raise ValueError("matrix_sqrth needs statically shaped square matrices")
    if all(shape) and 1 + 6 * shape[-1] + 2 * shape[-1] ** 2 > 2**31 - 1:
        raise NotImplementedError(
            "matrix exceeds the LP64 syevd work array limit"
        )
    storage = ir.MemRefType.get(shape, elem)
    source = bufferization.ToBufferOp(storage, x).result
    output = memref.AllocOp(storage, [], []).result
    ptrs = [
        memref.ExtractAlignedPointerAsIndexOp(m).result
        for m in (source, output)
    ]
    index = ir.IndexType.get()
    dims = [
        arith.ConstantOp(index, ir.IntegerAttr.get(index, n)).result
        for n in (math.prod(shape[:-2]), shape[-1])
    ]
    name = "buddy_sqrth_" + {"complex<f32>": "c64", "complex<f64>": "c128"}.get(
        str(elem), str(elem)
    )
    _call_kernel(name, ptrs + dims)
    return bufferization.ToTensorOp(tensor_type, output, restrict=True)


def _call_kernel(name, args):
    index = ir.IndexType.get()
    parent = ir.InsertionPoint.current.block.owner.operation
    while parent.name != "builtin.module":
        parent = parent.parent
    symbols = ir.SymbolTable(parent)
    if name not in symbols:
        with ir.InsertionPoint(parent.regions[0].blocks[0]):
            func.FuncOp(
                name,
                ir.FunctionType.get([index] * len(args), []),
                visibility="private",
            )
    func.call([], name, args)


def polar(node, symbol_table):
    x = symbol_table[(str(node.args[0]), 0)]
    tensor_type = ir.RankedTensorType(x.type)
    shape = list(tensor_type.shape)
    elem = tensor_type.element_type
    if str(elem) not in ("f32", "f64", "complex<f32>", "complex<f64>"):
        raise NotImplementedError("polar requires float32/64 or complex64/128")
    if len(shape) < 2 or shape[-2] < shape[-1] or any(n < 0 for n in shape):
        raise ValueError("polar requires static matrices with rows >= columns")
    rows, cols = shape[-2:]
    # GESDD with JOBZ='S' uses quadratic work arrays. Complex GESDD also
    # partitions a real work array using LAPACK INTEGER offsets.
    if str(elem).startswith("complex"):
        work = cols * max(5 * cols + 7, 2 * rows + 2 * cols + 1)
    else:
        work = 4 * cols * cols + 7 * cols
    if all(shape) and max(rows * cols, work) > 2**31 - 1:
        raise NotImplementedError(
            "polar exceeds the LP64 GESDD workspace limit"
        )
    hshape = [*shape[:-2], cols, cols]
    utype = ir.MemRefType.get(shape, elem)
    source = bufferization.ToBufferOp(utype, x).result
    u = memref.AllocOp(utype, [], []).result
    h = memref.AllocOp(ir.MemRefType.get(hshape, elem), [], []).result
    args = [
        memref.ExtractAlignedPointerAsIndexOp(v).result for v in (source, u, h)
    ]
    index = ir.IndexType.get()
    args.extend(
        arith.ConstantOp(index, ir.IntegerAttr.get(index, n)).result
        for n in (math.prod(shape[:-2]), rows, cols)
    )
    _call_kernel(
        "buddy_polar_"
        + {"complex<f32>": "c64", "complex<f64>": "c128"}.get(
            str(elem), str(elem)
        ),
        args,
    )
    return (
        bufferization.ToTensorOp(tensor_type, u, restrict=True),
        bufferization.ToTensorOp(
            ir.RankedTensorType.get(hshape, elem), h, restrict=True
        ),
    )

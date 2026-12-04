# RUN: %PYTHON %s
"""Check the LP64 workspace limits without allocating the input matrices."""

from types import SimpleNamespace

from buddy.compiler.ops._lapack import matrix_sqrth, polar
from buddy_mlir import ir
from buddy_mlir.dialects import func, tensor


def check(lower, shape, element, exceeds_limit):
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):

        @func.FuncOp.from_py_func()
        def probe():
            x = tensor.EmptyOp(shape, element).result
            try:
                lower(SimpleNamespace(args=["x"]), {("x", 0): x})
            except NotImplementedError as exc:
                assert exceeds_limit and "LP64" in str(exc)
            else:
                assert not exceeds_limit

    assert module.operation.verify()


with ir.Context(), ir.Location.unknown():
    real = ir.F32Type.get()
    comp = ir.ComplexType.get(real)
    check(polar, [24000, 24000], real, True)
    check(polar, [21000, 21000], comp, True)
    check(polar, [0, 40000, 40000], comp, False)
    check(matrix_sqrth, [32768, 32768], real, True)
    check(matrix_sqrth, [0, 40000, 40000], real, False)

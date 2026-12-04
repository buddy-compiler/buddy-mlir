# REQUIRES: aten-_upsample_lanczos2d_aa_backward.default, aten-_upsample_lanczos2d_aa_backward.grad_input
# RUN: %PYTHON %s | FileCheck %s
# RUN: %PYTHON %s grad_input | FileCheck %s
# CHECK: LANCZOS_PASS cases=6
import sys

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions

variant = sys.argv[1] if len(sys.argv) > 1 else "default"


def call(x, dest, size, align):
    if variant == "default":
        return torch.ops.aten._upsample_lanczos2d_aa_backward.default(
            x, size, [1, 2, 5, 7], align
        )
    return torch.ops.aten._upsample_lanczos2d_aa_backward.grad_input(
        x, size, [1, 2, 5, 7], align, grad_input=dest
    )


for align, size in ((False, [3, 4]), (True, [8, 9]), (False, [5, 7])):
    for dtype in (torch.float32, torch.float64):
        torch._dynamo.reset()
        compiler = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        fn = torch.compile(
            call, backend=TorchCompileBackend(compiler), fullgraph=True
        )
        x = (
            torch.arange(2 * size[0] * size[1], dtype=dtype)
            .reshape(1, 2, *size)
            .sin()
        )
        dest = torch.zeros((1, 2, 5, 7), dtype=dtype)
        expected = call(x, dest.clone(), size, align)
        actual = fn(x, dest, size, align)
        torch.testing.assert_close(actual, expected)
        assert actual.data_ptr() != x.data_ptr()
        if variant == "grad_input":
            torch.testing.assert_close(dest, expected)
            assert actual.data_ptr() == dest.data_ptr()
print("LANCZOS_PASS cases=6")

# REQUIRES: aten-_upsample_lanczos2d_aa.default, aten-_upsample_lanczos2d_aa.out, aten-_upsample_lanczos2d_aa.vec
# RUN: %PYTHON %s | FileCheck %s
# RUN: %PYTHON %s vec | FileCheck %s
# RUN: %PYTHON %s out | FileCheck %s
# CHECK: LANCZOS_PASS cases=6
import sys

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions


def call(x, dest, size, align):
    if sys.argv[1:] == ["out"]:
        return torch.ops.aten._upsample_lanczos2d_aa.out(
            x, size, align, out=dest
        )
    if sys.argv[1:] == ["vec"]:
        return torch.ops.aten._upsample_lanczos2d_aa.vec(x, size, align, None)
    return torch.ops.aten._upsample_lanczos2d_aa.default(x, size, align)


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
        x = torch.arange(70, dtype=dtype).reshape(1, 2, 5, 7).sin()
        dest = torch.zeros((1, 2, *size), dtype=dtype)
        expected = call(x, dest.clone(), size, align)
        actual = fn(x, dest, size, align)
        torch.testing.assert_close(actual, expected)
        assert actual.data_ptr() != x.data_ptr()
        if sys.argv[1:] == ["out"]:
            assert actual.data_ptr() == dest.data_ptr()
            torch.testing.assert_close(dest, expected)
print("LANCZOS_PASS cases=6")

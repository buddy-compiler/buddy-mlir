# RUN: %PYTHON %s

import torch
import torch.nn.functional as F
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions


def pool(x):
    return (
        F.avg_pool2d(x, 3, stride=2, padding=1),
        F.avg_pool2d(x, 3, stride=2, padding=1, count_include_pad=False),
        F.avg_pool2d(x, 3, stride=2, padding=1, ceil_mode=True),
        F.avg_pool2d(x, (2, 3), (3, 2), (0, 1), True, False),
        F.avg_pool2d(x, (3, 4)),
        F.avg_pool2d(x, 3, 2, 1, ceil_mode=True, divisor_override=5),
    )


def check(fn, x):
    compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=decompositions,
    )
    (graph,) = compiler.importer(fn, x)
    graph.lower_to_top_level_ir()
    # Verify TOSA's requirement that the last window ends at the padded edge.
    graph._imported_module.operation.verify()
    actual = compiler.dynamo_run()(x)
    torch.testing.assert_close(actual, fn(x), rtol=1e-4, atol=1e-5)


check(pool, torch.arange(48, dtype=torch.float32).reshape(1, 2, 4, 6))

# Rescaling a mean would multiply zero by an infinite FP16 kernel area.
check(
    lambda x: (F.avg_pool2d(x, 256, divisor_override=1),),
    torch.zeros(1, 1, 256, 256, dtype=torch.float16),
)
# Only the intermediate sum exceeds the FP16 range.
check(
    lambda x: (F.avg_pool2d(x, 2, divisor_override=3),),
    torch.full((1, 1, 2, 2), 20000.0, dtype=torch.float16),
)
# Even in FP32 a rounded mean can overflow when multiplied back by 25.
peak = torch.zeros(1, 1, 5, 5)
peak[0, 0, 0, 0] = torch.finfo(torch.float32).max
check(lambda x: (F.avg_pool2d(x, 5, divisor_override=1),), peak)

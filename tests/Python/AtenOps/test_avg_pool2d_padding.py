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


x = torch.arange(48, dtype=torch.float32).reshape(1, 2, 4, 6)
compiler = DynamoCompiler(
    primary_registry=tosa.ops_registry,
    aot_autograd_decomposition=decompositions,
)
(graph,) = compiler.importer(pool, x)
graph.lower_to_top_level_ir()
# Verify TOSA's requirement that the last window ends at the padded edge.
graph._imported_module.operation.verify()
actual = compiler.dynamo_run()(x)
torch.testing.assert_close(actual, pool(x), rtol=1e-4, atol=1e-5)

# RUN: %PYTHON -B %s
#
# Exercise the static MiDaS projections and both bilinear coordinate
# conventions without importing external model sources or weights.

import os
import sys
from pathlib import Path

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.ops import tosa
from torch import nn
from torch._inductor.decomposition import decompositions

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples" / "BuddyMiDaS")
)
from import_midas import (  # noqa: E402
    FrozenBatchNorm,
    PointwiseConv,
    bilinear_2x,
)


@torch.no_grad()
def check(model, expected, x):
    compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=decompositions,
    )
    (graph,) = compiler.importer(model, x)
    graph.lower_to_top_level_ir()
    execute = compiler.dynamo_run()
    (actual,) = execute(
        *compiler.imported_params[graph], *graph._runtime_inputs_ref
    )
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


torch.manual_seed(0)
torch.set_num_threads(1)
with torch.no_grad():
    # Paired reduction tail, two balanced panels, and a partial last panel.
    for channels, size, bias in [
        (16, 3, False),
        (320, 8, True),
        (432, 9, False),
    ]:
        x = torch.randn(1, channels, size, size)
        conv = nn.Conv2d(channels, 8, 1, bias=bias).eval()
        check(PointwiseConv(conv), conv(x), x)

    bn = nn.BatchNorm2d(3).eval()
    bn.running_mean.normal_()
    bn.running_var.uniform_(0.1, 2.0)
    bn.weight.normal_()
    bn.bias.normal_()
    x = torch.linspace(-2, 2, 18).reshape(1, 3, 2, 3)
    for align in (True, False):
        resize = nn.Upsample(size=(5, 7), mode="bilinear", align_corners=align)
        check(nn.Sequential(FrozenBatchNorm(bn), resize), resize(bn(x)), x)

    # A final pair of 44-column panels has two narrow tails. Their even
    # and odd lanes must be accumulated separately before they are added.
    x = torch.zeros(1, 320, 8, 8)
    x[:, 0] = 2**25
    x[:, 1] = 1
    x[:, 2] = -(2**25)
    conv = nn.Conv2d(320, 88, 1, bias=False)
    conv.weight.zero_()
    conv.weight[42:44, :3] = 1
    conv.weight[-2:, :3] = 1
    # The large terms cancel exactly. Use a wider sum for the reference
    # so the result is independent of the BLAS implementation under test.
    expected = nn.functional.conv2d(x.double(), conv.weight.double()).float()
    check(PointwiseConv(conv), expected, x)

    # The first panel cancels the bias before the second panel adds one.
    # Deferring the bias until both panels are summed loses that unit.
    x = torch.zeros(1, 320, 8, 8)
    x[:, 0] = 2**25
    x[:, 160] = 1
    conv = nn.Conv2d(320, 8, 1)
    conv.weight.fill_(1)
    conv.bias.fill_(-(2**25))
    expected = nn.functional.conv2d(
        x.double(), conv.weight.double(), conv.bias.double()
    ).float()
    check(PointwiseConv(conv), expected, x)

    for size, align in ((8, True), (32, True), (64, True), (128, False)):
        x = torch.rand(1, 1, size, size)
        if not align:
            # At dx=0.25 the weighted sum is -0.5, but computing the
            # difference of the two inputs first rounds the result to zero.
            x.fill_(-(3 * 2**23 + 2))
            x[..., 0] = 2**23
        opts = {"scale_factor": 2, "mode": "bilinear", "align_corners": align}
        expected = nn.functional.interpolate(x, **opts)
        check(lambda x, opts=opts: bilinear_2x(x, **opts), expected, x)

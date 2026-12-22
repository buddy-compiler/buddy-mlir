# RUN: %PYTHON %s
#
# The compiled entry groups parameters, buffers and runtime inputs. Dynamo
# can lift a buffer between two inputs, or after an input used with a weight.
# Keep all operands the same shape so a permutation is a pure numeric error.

import torch
from buddy.compiler.frontend import dynamo_compiler
from torch import nn


class Affine(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        self.register_buffer("bias", torch.tensor([-0.5, 0.5, 1.5, 2.5]))

    def forward(self, x, residual):
        return (x - self.weight) * self.bias + residual


model = Affine().eval()
compiled = torch.compile(model, backend=dynamo_compiler, fullgraph=True)
with torch.no_grad():
    x = torch.arange(4, dtype=torch.float32)
    for offset in (0, 2):
        inputs = (x + offset, x.flip(0) - offset)
        torch.testing.assert_close(
            compiled(*inputs), model(*inputs), atol=0, rtol=0
        )

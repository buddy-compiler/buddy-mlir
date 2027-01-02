# RUN: %PYTHON %s
#
# Dynamo can lift a buffer between two inputs, or after an input used with
# a weight. Keep all operands the same shape to catch silent permutations.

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


# AOTAutograd combines these two arguments into one mutable base tensor.
def update_alias(x, y):
    x.add_(2.0)
    return x * y


compiled = torch.compile(update_alias, backend=dynamo_compiler, fullgraph=True)
with torch.no_grad():
    x = torch.arange(4, dtype=torch.float32)
    ref = x.clone()
    expected = update_alias(ref, ref.detach())
    actual = compiled(x, x.detach())
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(x, ref, atol=0, rtol=0)


# The backward graph takes the saved activation and a tangent, even though
# the forward graph has three inputs.
def add_relu(x, y, z):
    return torch.relu(x + y + z)


compiled = torch.compile(add_relu, backend=dynamo_compiler, fullgraph=True)
inputs = [
    torch.tensor(values, requires_grad=True)
    for values in (
        [1.0, 2.0, 3.0, 4.0],
        [0.0, 2.0, -3.0, 4.0],
        [1.0, 2.0, -3.0, 4.0],
    )
]
expected = torch.autograd.grad(add_relu(*inputs).sum(), inputs)
actual = torch.autograd.grad(compiled(*inputs).sum(), inputs)
torch.testing.assert_close(actual, expected, atol=0, rtol=0)

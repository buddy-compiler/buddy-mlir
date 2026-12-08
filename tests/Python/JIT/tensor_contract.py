# RUN: %PYTHON %s
# SPDX-License-Identifier: Apache-2.0
"""User-visible Tensor contracts through Dynamo and AOTAutograd."""

import warnings
from unittest.mock import patch

import torch
from buddy.compiler import _runtime
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions

calls = 0
original = _runtime._TorchExecution.__call__


def tracked(self, *args):
    global calls
    calls += 1
    return original(self, *args)


def compile_model(model, dynamic=False):
    compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=decompositions,
    )
    return torch.compile(
        model,
        backend=TorchCompileBackend(compiler),
        fullgraph=True,
        dynamic=dynamic,
    )


class Add(torch.nn.Module):
    def forward(self, x):
        return x + 1


def test_layouts_and_dtypes():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for x in (
            torch.randn(4, 8).t(),
            torch.randn(2, 3, 4, 5).contiguous(
                memory_format=torch.channels_last
            ),
            torch.randn(8).bfloat16(),
        ):
            before = calls
            torch.testing.assert_close(
                compile_model(Add())(x), x + 1, check_stride=True
            )
            assert calls > before
    boxed_warnings = [
        item for item in caught if "boxed arguments" in str(item.message)
    ]
    assert not boxed_warnings


class Constant(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.dtype = dtype

    def forward(self, x):
        return x + 1, torch.tensor([0, 1, 2], dtype=self.dtype)


def test_constant_isolation():
    for dtype in (
        torch.float32,
        torch.float64,
        torch.int64,
        torch.bool,
        torch.bfloat16,
    ):
        before = calls
        model = Constant(dtype)
        x = torch.randn(8)
        compiled = compile_model(model)
        output = compiled(x)
        torch.testing.assert_close(output, model(x))
        output[1].zero_()
        # Returning a tensor constant must not expose mutable JIT storage.
        torch.testing.assert_close(compiled(x), model(x))
        assert calls > before


class Train(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.arange(1, 9, dtype=torch.float32)
        )

    def forward(self, x, unused):
        return (x * self.weight).square()


def test_gradients():
    model, reference = Train(), Train()
    x = torch.randn(8, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    unused = torch.randn(8, requires_grad=True)
    compile_model(model)(x, unused).sum().backward()
    reference(y, unused).sum().backward()
    torch.testing.assert_close(x.grad, y.grad)
    torch.testing.assert_close(model.weight.grad, reference.weight.grad)
    assert unused.grad is None


def test_dynamic_shapes():
    compiled = compile_model(Add(), dynamic=True)
    for size in (8, 12, 8):
        before = calls
        x = torch.randn(size, size)
        torch.testing.assert_close(compiled(x), x + 1)
        assert calls > before

    compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=decompositions,
    )
    with patch.object(
        compiler, "_compile_fx", wraps=compiler._compile_fx
    ) as compile_fx:
        sliced = torch.compile(
            Add(),
            backend=TorchCompileBackend(compiler),
            fullgraph=True,
            dynamic=True,
        )
        backing = torch.randn(6, 8)
        for row in backing:
            before = calls
            torch.testing.assert_close(sliced(row), row + 1)
            assert calls > before
        assert compile_fx.call_count == 1


def test_expanded_output():
    def expand(x):
        return (x + 1).expand(4, 8)

    x = torch.randn(8)
    result = compile_model(expand)(x)
    torch.testing.assert_close(result, expand(x), check_stride=True)
    result[0].add_(2)
    torch.testing.assert_close(result[0], result[3])


if __name__ == "__main__":
    with patch.object(_runtime._TorchExecution, "__call__", tracked):
        test_layouts_and_dtypes()
        test_constant_isolation()
        test_gradients()
        test_dynamic_shapes()
        test_expanded_output()
    print("Tensor contracts PASS")

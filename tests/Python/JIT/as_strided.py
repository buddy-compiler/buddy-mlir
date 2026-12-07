# RUN: %PYTHON %s

from unittest.mock import patch

import torch
from buddy.compiler.frontend import (
    DynamoCompiler,
    TorchCompileBackend,
    make_default_torch_backend,
)


def compile_view(fn, example):
    compiler = DynamoCompiler()
    assert len(compiler.importer(fn, example)) == 1
    return compiler.dynamo_run()


def overlapping_view(x):
    return torch.as_strided(x, (2, 2), (1, 1), 1)


def expect_layout_error(run, x):
    try:
        run(x)
    except ValueError as error:
        assert "as_strided" in str(error), error
    else:
        raise AssertionError("as_strided accepted a different input layout")


def test_overlap_and_runtime_layout():
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    run = compile_view(overlapping_view, x)

    for value in (x, x + 7):
        (actual,) = run(value)
        torch.testing.assert_close(
            actual, overlapping_view(value), rtol=0, atol=0
        )

    expect_layout_error(run, x.reshape(3, 2).t())
    expect_layout_error(run, torch.arange(7, dtype=x.dtype)[1:].view(2, 3))


def dense_view_variants(x):
    return (
        torch.as_strided(x, (2, 2), (0, 1)),
        torch.as_strided(x, (), ()),
        torch.as_strided(x, (0, 2), (2, 1)),
    )


def test_dense_view_variants():
    # The dense transpose has storage offset 1. Omitted offsets retain it.
    x = torch.arange(7, dtype=torch.float32)[1:].reshape(3, 2).t()
    run = compile_view(dense_view_variants, x)
    torch.testing.assert_close(
        tuple(run(x)), dense_view_variants(x), rtol=0, atol=0
    )


def stepped_view(x):
    return torch.as_strided(x, (2,), (2,))


def view_before_input(x):
    return torch.as_strided(x, (2,), (1,), 0)


def expect_unsupported_view(fn, x, reason):
    compiler = DynamoCompiler()
    (graph,) = compiler.importer(fn, x)
    try:
        graph.lower_to_top_level_ir()
    except NotImplementedError as error:
        assert reason in str(error), error
    else:
        raise AssertionError("as_strided accepted an unsupported input view")


def test_unsupported_views():
    storage = torch.arange(8, dtype=torch.float32)
    expect_unsupported_view(stepped_view, storage[::2], "not dense")
    expect_unsupported_view(
        view_before_input, storage[2:6], "outside the represented input storage"
    )


def compile_backend(fn, compiler=None):
    if compiler is None:
        compiler = DynamoCompiler()
    return torch.compile(
        fn, backend=TorchCompileBackend(compiler), fullgraph=True
    )


def observe_view_values(x):
    return overlapping_view(x).clone()


def test_backend_reuses_absolute_offset():
    storage = torch.arange(7, dtype=torch.float32)
    compiler = DynamoCompiler()
    with patch.object(
        compiler,
        "_dynamo_run_for_graph",
        wraps=compiler._dynamo_run_for_graph,
    ) as native_compile:
        compiled = compile_backend(observe_view_values, compiler)
        for start in (0, 1):
            view = storage[start : start + 6].view(2, 3)
            torch.testing.assert_close(
                compiled(view), observe_view_values(view), rtol=0, atol=0
            )
        native_compile.assert_called()


def return_view(x):
    base = x + 10
    return base, torch.as_strided(base, (2,), (2,), 2)


def return_derived_view(x):
    base, view = return_view(x)
    return base, view.unsqueeze(0)


def return_sibling_view(x):
    base, view = return_view(x)
    return base, base[2:6:2], view.clone()


def check_escaping_view(fn):
    x = torch.arange(6, dtype=torch.float32)
    actual = compile_backend(fn)(x)
    expected = fn(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    actual_base, actual_view = actual[:2]
    expected_base, expected_view = expected[:2]
    assert actual_view.stride() == expected_view.stride()
    assert actual_view.storage_offset() == expected_view.storage_offset()
    actual_view[..., 1] = -11
    expected_view[..., 1] = -11
    torch.testing.assert_close(actual_base, expected_base, rtol=0, atol=0)


def test_backend_preserves_escaping_view():
    check_escaping_view(return_view)


def test_backend_preserves_view_when_alias_check_misses():
    with patch(
        "buddy.compiler.frontend._is_alias_of", return_value=False
    ) as alias_check:
        check_escaping_view(return_derived_view)
        check_escaping_view(return_sibling_view)
        alias_check.assert_called()


def return_cloned_views(x):
    _, view = return_view(x)
    return view.clone(), view.clone()


def test_backend_preserves_independent_copies():
    x = torch.arange(6, dtype=torch.float32)
    actual = compile_backend(return_cloned_views)(x)
    expected = return_cloned_views(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual[0][0] = -11
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)


def mutate_view(x):
    torch.as_strided(x, (2,), (2,), 2).add_(10)
    return x.clone()


def fill_view(x):
    torch.as_strided(x, (2,), (2,), 2).fill_(42)
    return x.clone()


def check_view_mutation(eager, compiled):
    storage = torch.arange(7, dtype=torch.float32)
    expected_storage = storage.clone()

    actual = compiled(storage[1:7])
    expected = eager(expected_storage[1:7])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(storage, expected_storage, rtol=0, atol=0)


def test_backend_preserves_view_mutation():
    check_view_mutation(mutate_view, compile_backend(mutate_view))


def test_default_backend_preserves_write_only_mutation():
    compiled = torch.compile(
        fill_view, backend=make_default_torch_backend(), fullgraph=True
    )
    check_view_mutation(fill_view, compiled)


class OrderedView(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.tensor([10.0, 20.0]), requires_grad=False
        )
        self.register_buffer("bias", torch.tensor([3.0, 5.0]))

    def forward(self, x):
        return (
            torch.as_strided(x, (2,), (2,), 2) + self.weight + self.bias
        ).clone()


def test_backend_preserves_input_order():
    model = OrderedView()
    x = torch.arange(6, dtype=torch.float32)
    torch.testing.assert_close(
        compile_backend(model)(x), model(x), rtol=0, atol=0
    )


test_overlap_and_runtime_layout()
test_dense_view_variants()
test_unsupported_views()
test_backend_reuses_absolute_offset()
test_backend_preserves_escaping_view()
test_backend_preserves_view_when_alias_check_misses()
test_backend_preserves_independent_copies()
test_backend_preserves_view_mutation()
test_default_backend_preserves_write_only_mutation()
test_backend_preserves_input_order()

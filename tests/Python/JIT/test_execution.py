# RUN: %PYTHON %s
# ===- test_execution.py -------------------------------------------------------
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ===---------------------------------------------------------------------------
#
# Tests for thread-local JIT call frames, input borrowing, and tensor views.
#
# ===---------------------------------------------------------------------------

import ctypes
import gc
import threading
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from buddy.compiler._runtime import _prepare_tensor_input, _TorchExecution
from buddy_mlir import runtime as rt


class AliasEngine:
    def __init__(self, array, outputs=1):
        self.descriptor = type(rt.get_ranked_memref_descriptor(array))
        self.output_type = type(
            "Outputs",
            (ctypes.Structure,),
            {"_fields_": [(str(i), self.descriptor) for i in range(outputs)]},
        )
        self.graph = SimpleNamespace(
            _func_name="alias",
            _output_descriptor=self.output_type,
            _output_memref=[None] * outputs,
        )
        self.lookups = 0
        self.callback = None

    def lookup(self, name):
        self.lookups += 1
        return self.call

    def call(self, packed):
        source = ctypes.cast(
            packed[1], ctypes.POINTER(ctypes.POINTER(self.descriptor))
        ).contents.contents
        output = ctypes.cast(
            packed[0], ctypes.POINTER(ctypes.POINTER(self.output_type))
        ).contents.contents
        if self.callback is not None:
            self.callback(packed)
        for i in range(len(self.graph._output_memref)):
            target = getattr(output, str(i))
            ctypes.memmove(
                ctypes.addressof(target),
                ctypes.addressof(source),
                ctypes.sizeof(source),
            )


class TestExecution(unittest.TestCase):
    def make_execution(self, tensor, outputs=1):
        array = (
            tensor.numpy()
            if tensor.dtype != torch.bfloat16
            else tensor.float().numpy().view(np.uint32).astype(np.uint16)
        )
        engine = AliasEngine(array, outputs)
        return _TorchExecution(engine, engine.graph), engine

    def test_lazy_input_flags_preserve_values_and_avoid_double_copy(self):
        for x in (
            torch._neg_view(torch.arange(8).float()),
            torch.randn(8, dtype=torch.complex64).conj(),
        ):
            with self.subTest(dtype=x.dtype):
                expected = x.resolve_conj().resolve_neg().clone()
                with patch.object(
                    np,
                    "array",
                    side_effect=AssertionError(
                        "resolved lazy input must not copy a second time"
                    ),
                ):
                    arr_rw, borrowed_rw = _prepare_tensor_input(
                        x, readonly=False
                    )
                    arr_ro, borrowed_ro = _prepare_tensor_input(
                        x, readonly=True
                    )
                self.assertFalse(borrowed_rw)
                self.assertFalse(borrowed_ro)
                np.testing.assert_allclose(arr_rw, expected.numpy())
                np.testing.assert_allclose(arr_ro, expected.numpy())

                execute, _ = self.make_execution(expected)
                result = execute(x)[0]
                torch.testing.assert_close(result, expected)
                result.zero_()
                torch.testing.assert_close(x, expected)

    def test_reuse_updates_addresses_and_preserves_old_results(self):
        x = torch.arange(8, dtype=torch.float32)
        execute, engine = self.make_execution(x)
        with patch.object(
            rt,
            "get_ranked_memref_descriptor",
            wraps=rt.get_ranked_memref_descriptor,
        ) as build:
            first = execute(x)[0]
            frame = execute.local.frame
            second = execute(x + 20)[0]
            self.assertIs(execute.local.frame, frame)
            self.assertEqual(build.call_count, 1)
        self.assertEqual(engine.lookups, 1)
        torch.testing.assert_close(first, x)
        torch.testing.assert_close(second, x + 20)
        first.add_(100)
        torch.testing.assert_close(x, torch.arange(8, dtype=torch.float32))
        torch.testing.assert_close(second, x + 20)

    def test_shape_change_replaces_frame(self):
        x = torch.arange(3, dtype=torch.float32)
        execute, _ = self.make_execution(x)
        old = execute(x)[0]
        frame = execute.local.frame
        new = execute(torch.arange(7, dtype=torch.float32))[0]
        self.assertIsNot(execute.local.frame, frame)
        torch.testing.assert_close(old, x)
        torch.testing.assert_close(new, torch.arange(7, dtype=torch.float32))

    def test_noncontiguous_and_dtypes(self):
        for dtype in (
            torch.float32,
            torch.float64,
            torch.int32,
            torch.int64,
            torch.bfloat16,
        ):
            with self.subTest(dtype=dtype):
                x = torch.arange(16).to(dtype).reshape(4, 4).t()
                execute, _ = self.make_execution(x)
                actual = execute(x)[0]
                expected = x
                torch.testing.assert_close(actual, expected)

    def test_bfloat16_all_bit_patterns_and_output_isolation(self):
        # Include signed zeros, subnormals, infinities and every NaN payload.
        bits = np.arange(65536, dtype=np.uint16).reshape(256, 256)
        original = torch.from_numpy(bits.copy().view(np.int16)).view(
            torch.bfloat16
        )
        for x in (
            original,
            original.t(),
            original[:, ::2],
            original[:1].expand(8, 256),
        ):
            with self.subTest(shape=x.shape, stride=x.stride()):
                execute, _ = self.make_execution(x, outputs=2)
                expected = x.contiguous().view(torch.int16).numpy().copy()
                first, second = execute(x)
                self.assertEqual(first.dtype, torch.bfloat16)
                np.testing.assert_array_equal(
                    first.view(torch.int16).numpy(), expected
                )
                self.assertTrue(torch._C._is_alias_of(first, second))
                execute(torch.zeros_like(x))
                gc.collect()
                np.testing.assert_array_equal(
                    second.view(torch.int16).numpy(), expected
                )
                first.zero_()
                self.assertEqual(torch.count_nonzero(second).item(), 0)
                np.testing.assert_array_equal(
                    original.view(torch.int16).numpy().view(np.uint16), bits
                )

    def test_strided_inputs_are_isolated_and_c_order(self):
        base = torch.arange(120, dtype=torch.float32).reshape(10, 12)
        inputs = (
            base.t(),
            base[1::2, 2::3],
            base[:1].expand(8, 12),
            torch.arange(120, dtype=torch.float32)
            .reshape(2, 3, 4, 5)
            .contiguous(memory_format=torch.channels_last),
            base[:0],
        )
        for x in inputs:
            with self.subTest(shape=x.shape, stride=x.stride()):
                execute, _ = self.make_execution(x)
                saved = x.clone()
                actual = execute(x)[0]
                self.assertTrue(actual.is_contiguous())
                torch.testing.assert_close(actual, saved)
                actual.add_(1)
                torch.testing.assert_close(x, saved)
                # The returned alias must survive reuse of the call frame.
                execute(torch.ones_like(x))
                gc.collect()
                torch.testing.assert_close(actual, saved + 1)

    def test_null_aligned_empty_multi_output_descriptors(self):
        x = torch.empty((0, 8), dtype=torch.float32)
        _, engine = self.make_execution(x, outputs=2)
        engine.graph._readonly_inputs = (True,)

        def write_null_empty_outputs(
            packed,
            output_type=engine.output_type,
        ):
            output = ctypes.cast(
                packed[0], ctypes.POINTER(ctypes.POINTER(output_type))
            ).contents.contents
            for i in range(2):
                target = getattr(output, str(i))
                target.allocated = 0
                ctypes.c_void_p.from_buffer(
                    target, type(target).aligned.offset
                ).value = 0

        engine.callback = write_null_empty_outputs
        execute = _TorchExecution(engine, engine.graph)
        # First call initializes the frame; second call exercises the fast path.
        for _ in range(2):
            first, second = execute(x)
            self.assertEqual(first.shape, (0, 8))
            self.assertEqual(second.shape, (0, 8))
            self.assertEqual(first.dtype, torch.float32)
            self.assertEqual(second.dtype, torch.float32)

    def test_input_copies_live_until_last_output_view(self):
        x = torch.arange(8, dtype=torch.float32)
        execute, _ = self.make_execution(x, outputs=2)
        refs = []
        original_array = np.array

        def track_array(*args, **kwargs):
            array = original_array(*args, **kwargs)
            refs.append(weakref.ref(array))
            return array

        with patch.object(np, "array", side_effect=track_array):
            outputs = execute(x)
        view = outputs[1][::2]
        del outputs
        gc.collect()
        self.assertIsNotNone(refs[0]())
        torch.testing.assert_close(view, x[::2])
        del view
        gc.collect()
        self.assertIsNone(refs[0]())

    def test_threads_have_separate_frames(self):
        x = torch.arange(8, dtype=torch.float32)
        execute, engine = self.make_execution(x)
        barrier = threading.Barrier(2)
        frames = []

        def callback(packed):
            frames.append(packed[0])
            barrier.wait(timeout=10)

        engine.callback = callback
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(execute, x)
            second = pool.submit(execute, x + 20)
            outputs = first.result(), second.result()
        self.assertEqual(len(set(frames)), 2)
        torch.testing.assert_close(outputs[0][0], x)
        torch.testing.assert_close(outputs[1][0], x + 20)

    def test_reentrant_call_does_not_overwrite_outer_frame(self):
        x = torch.arange(8, dtype=torch.float32)
        execute, engine = self.make_execution(x)
        frames = []
        nested = []

        def callback(packed):
            frames.append(packed[0])
            if len(frames) == 1:
                nested.extend(execute(x + 20))

        engine.callback = callback
        outer = execute(x)[0]
        self.assertEqual(len(set(frames)), 2)
        torch.testing.assert_close(outer, x)
        torch.testing.assert_close(nested[0], x + 20)
        self.assertFalse(execute.local.frame.active)

    def test_exception_allows_frame_reuse(self):
        x = torch.arange(8, dtype=torch.float32)
        execute, engine = self.make_execution(x)

        def fail(packed):
            raise RuntimeError("test callback")

        engine.callback = fail
        with self.assertRaisesRegex(RuntimeError, "test callback"):
            execute(x)
        frame = execute.local.frame
        self.assertFalse(frame.active)
        engine.callback = None
        torch.testing.assert_close(execute(x)[0], x)
        self.assertIs(frame, execute.local.frame)

    def test_readonly_inputs_borrow_without_copy_and_isolate_outputs(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.arange(8, dtype=dtype).requires_grad_(
                    dtype == torch.float32
                )
                saved = x.detach().clone()
                execute, engine = self.make_execution(x.detach())
                engine.graph._readonly_inputs = (True,)
                seen_addresses = []

                def record_input_address(
                    packed,
                    descriptor=engine.descriptor,
                    addresses=seen_addresses,
                ):
                    source = ctypes.cast(
                        packed[1],
                        ctypes.POINTER(ctypes.POINTER(descriptor)),
                    ).contents.contents
                    addresses.append(source.allocated)

                engine.callback = record_input_address
                execute = _TorchExecution(engine, engine.graph)
                actual = execute(x)[0]
                self.assertEqual(seen_addresses, [x.data_ptr()])
                self.assertNotEqual(actual.data_ptr(), x.data_ptr())
                torch.testing.assert_close(actual, saved)
                # Even if an output aliased a borrowed input, output conversion
                # clones borrowed sources so caller inputs remain untouched.
                actual.zero_()
                torch.testing.assert_close(x.detach(), saved)

    def test_noncontiguous_first_call_promotes_fast_path_and_releases_engine(
        self,
    ):
        base = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        engine = AliasEngine(base.numpy())
        engine.graph._readonly_inputs = (True,)
        execute = _TorchExecution(engine, engine.graph)

        # Call 1 passes a non-contiguous transpose; Call 2 passes contiguous
        # input of the same shape, which must populate torch_signature so Call 3
        # runs through the zero-NumPy data_ptr() fast path.
        first = execute(base.t())[0]
        torch.testing.assert_close(first, base.t())
        second = execute(base)[0]
        torch.testing.assert_close(second, base)
        with patch.object(
            torch.Tensor,
            "numpy",
            side_effect=AssertionError("Call 3 must take data_ptr() fast path"),
        ):
            third = execute(base + 1)[0]
        torch.testing.assert_close(third, base + 1)

        # Copied borrowed outputs own independent storage and must not pin the
        # JIT engine alive after the callable is dropped.
        engine_ref = weakref.ref(engine)
        del first, second, execute, engine
        gc.collect()
        self.assertIsNone(engine_ref())
        torch.testing.assert_close(third, base + 1)

    def test_negative_stride_output_descriptors_materialize_safely(self):
        x = torch.arange(8, dtype=torch.float32)
        for outputs in (1, 2):
            with self.subTest(outputs=outputs):
                execute, engine = self.make_execution(x, outputs=outputs)

                def reverse_first_output(packed, engine=engine):
                    output = ctypes.cast(
                        packed[0],
                        ctypes.POINTER(ctypes.POINTER(engine.output_type)),
                    ).contents.contents
                    out0 = getattr(output, "0")
                    out0.offset = 7
                    out0.strides[0] = -1

                def call_with_reverse(packed, engine=engine):
                    AliasEngine.call(engine, packed)
                    reverse_first_output(packed)

                execute.function = call_with_reverse
                res = execute(x)
                torch.testing.assert_close(res[0], torch.flip(x, [0]))
                if outputs == 2:
                    torch.testing.assert_close(res[1], x)

    def test_torch_compile_uses_cached_execution(self):
        from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
        from buddy.compiler.ops import tosa
        from torch._inductor.decomposition import decompositions

        class AddRelu(torch.nn.Module):
            def forward(self, a, b):
                return torch.relu(a + b)

        model = AddRelu().eval()
        compiler = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        created = []
        original_init = _TorchExecution.__init__

        def record_init(instance, *args, **kwargs):
            original_init(instance, *args, **kwargs)
            created.append(instance)

        with patch.object(_TorchExecution, "__init__", record_init):
            compiled = torch.compile(
                model, backend=TorchCompileBackend(compiler)
            )
            a, b = torch.randn(32), torch.randn(32)
            first = compiled(a, b)
            torch.testing.assert_close(first, model(a, b))
            torch.testing.assert_close(compiled(a + 1, b), model(a + 1, b))
            torch.testing.assert_close(first, model(a, b))
            with patch.object(
                torch.Tensor,
                "numpy",
                side_effect=AssertionError(
                    "cached read-only fast path must not call Tensor.numpy"
                ),
            ):
                torch.testing.assert_close(compiled(a + 2, b), model(a + 2, b))
            self.assertGreater(len(created), 0)
            self.assertEqual(created[-1].readonly_inputs, (True, True))


if __name__ == "__main__":
    unittest.main()

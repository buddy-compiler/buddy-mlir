# RUN: %PYTHON %s
# SPDX-License-Identifier: Apache-2.0

import ctypes
import gc
import unittest
import weakref
from unittest.mock import patch

import numpy as np
import torch
from buddy.compiler._runtime import _TorchExecution
from buddy_mlir import runtime as rt
from test_execution import AliasEngine


class AllocatingEngine(AliasEngine):
    def __init__(self, array, second_dtype=None):
        super().__init__(array, outputs=2)
        if second_dtype is not None:
            descriptor = type(
                rt.get_ranked_memref_descriptor(
                    np.zeros(array.shape, dtype=second_dtype)
                )
            )
            self.output_type = type(
                "MixedOutputs",
                (ctypes.Structure,),
                {"_fields_": [("0", self.descriptor), ("1", descriptor)]},
            )
            self.graph._output_descriptor = self.output_type
        self.graph._runtime_allocators = {"malloc", "free"}
        self.callbacks = {}

    def register_runtime(self, name, callback):
        self.callbacks[name] = callback

    def call(self, packed):
        super().call(packed)
        source = ctypes.cast(
            packed[1], ctypes.POINTER(ctypes.POINTER(self.descriptor))
        ).contents.contents
        output = ctypes.cast(
            packed[0], ctypes.POINTER(ctypes.POINTER(self.output_type))
        ).contents.contents
        address = self.callbacks["buddy_malloc"](32)
        ctypes.memmove(address, source.aligned, 32)
        for i in range(2):
            target = getattr(output, str(i))
            target.allocated = address
            target.aligned = ctypes.cast(address, type(target.aligned))


class TestOutputOwnership(unittest.TestCase):
    def make_execution(self, second_dtype=None):
        engine = AllocatingEngine(np.zeros(8, dtype=np.float32), second_dtype)
        execute = _TorchExecution(engine, engine.graph)
        released = []
        free = execute.allocators.libc.free

        def counted_free(address):
            released.append(address)
            free(address)

        execute.allocators.libc.free = counted_free
        return execute, engine, released

    def test_mixed_dtype_aliases_share_storage_and_lifetime(self):
        execute, engine, released = self.make_execution(np.int32)
        x = torch.arange(8, dtype=torch.float32)
        first, second = execute(x)
        torch.testing.assert_close(second, x.view(torch.int32))
        self.assertTrue(torch._C._is_alias_of(first, second))
        second.zero_()
        torch.testing.assert_close(first, torch.zeros_like(x))
        del first, execute, engine
        gc.collect()
        self.assertFalse(released)
        del second
        gc.collect()
        self.assertEqual(len(released), 1)

    def test_exported_consumers_retain_allocation(self):
        for export in (lambda x: x.numpy()[1:], torch.utils.dlpack.from_dlpack):
            with self.subTest(export=export):
                execute, engine, released = self.make_execution()
                first, second = execute(torch.arange(8).float())
                consumer = export(first)
                del first, second, execute, engine
                gc.collect()
                self.assertFalse(released)
                del consumer
                gc.collect()
                self.assertEqual(len(released), 1)

    def test_shared_storage_keeps_allocation_and_engine_alive(self):
        execute, engine, released = self.make_execution()
        x = torch.arange(8, dtype=torch.float32)
        first, second = execute(x)
        torch.testing.assert_close(first, x)
        self.assertTrue(torch._C._is_alias_of(first, second))
        view = second[2:]
        engine_ref = weakref.ref(engine)
        del first, second, execute, engine
        gc.collect()
        self.assertFalse(released)
        self.assertIsNotNone(engine_ref())
        torch.testing.assert_close(view, x[2:])
        del view
        gc.collect()
        self.assertEqual(len(released), 1)
        self.assertIsNone(engine_ref())

    def test_conversion_failure_releases_outputs(self):
        execute, _, released = self.make_execution()
        x = torch.arange(8, dtype=torch.float32)
        with (
            patch.object(
                rt,
                "ranked_memref_to_numpy",
                side_effect=RuntimeError("conversion failed"),
            ),
            self.assertRaisesRegex(RuntimeError, "conversion failed"),
        ):
            execute(x)
        gc.collect()
        self.assertEqual(len(released), 1)
        self.assertFalse(execute.allocators.live)

    def test_borrowed_input_is_not_freed(self):
        execute, engine, released = self.make_execution()
        execute.function = lambda packed: AliasEngine.call(engine, packed)
        x = torch.arange(8, dtype=torch.float32)
        first, second = execute(x)
        torch.testing.assert_close(first, x)
        del first, second
        gc.collect()
        self.assertFalse(released)

    def test_direct_native_allocator_bypass_and_fast_dispatch(self):
        from buddy.compiler.frontend import DynamoCompiler
        from buddy.compiler.ops import tosa
        from torch._inductor.decomposition import decompositions

        class Matmul(torch.nn.Module):
            def forward(self, a, b):
                return a @ b

        class WithGlobalConstant(torch.nn.Module):
            def forward(self, x):
                return x + torch.tensor([1.0, 2.0, 3.0, 4.0])

        a, b = torch.randn(16, 16), torch.randn(16, 16)
        compiler = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        compiler.importer_by_export(Matmul(), a, b)
        execute = compiler.dynamo_run()
        self.assertTrue(execute.direct_native_alloc)
        self.assertIsNone(execute.allocators)
        self.assertNotIn(
            "_mlir_ciface_buddy_malloc", str(execute.graph._imported_module)
        )

        released = []
        raw_free = execute._libc.free

        def counted_free(address):
            released.append(address)
            raw_free(address)

        execute._libc.free = counted_free
        first = execute(a, b)[0]
        torch.testing.assert_close(first, a @ b, atol=1e-4, rtol=1e-4)

        with patch.object(
            torch.Tensor,
            "numpy",
            side_effect=AssertionError("fast path must not call Tensor.numpy"),
        ):
            second = execute(a, b)[0]
        torch.testing.assert_close(second, a @ b, atol=1e-4, rtol=1e-4)

        view = second[1:]
        del first, second
        gc.collect()
        self.assertEqual(len(released), 1)
        del view
        gc.collect()
        self.assertEqual(len(released), 2)

        x = torch.randn(4)
        compiler_const = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        compiler_const.importer(WithGlobalConstant(), x)
        exec_const = compiler_const.dynamo_run()
        self.assertFalse(exec_const.direct_native_alloc)
        torch.testing.assert_close(
            exec_const(x)[0], x + torch.tensor([1.0, 2.0, 3.0, 4.0])
        )


if __name__ == "__main__":
    unittest.main()

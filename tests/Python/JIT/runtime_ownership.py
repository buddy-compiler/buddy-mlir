# RUN: %PYTHON %s
# ===- runtime_ownership.py ----------------------------------------------------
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
# Tests for JIT output allocation ownership and native libc allocator fast path.
#
# ===---------------------------------------------------------------------------

import ctypes
import gc
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from buddy.compiler._runtime import (
    _can_use_direct_native_alloc,
    _raw_addr,
    _TorchExecution,
    prepare_runtime_allocators,
)
from buddy.compiler.graph.graph import _analyze_non_global_outputs
from buddy_mlir import ir
from buddy_mlir import runtime as rt


class AllocatingEngine:
    def __init__(self, array, second_dtype=None, alloc_bytes=32):
        self.descriptor = type(rt.get_ranked_memref_descriptor(array))
        second_desc = (
            self.descriptor
            if second_dtype is None
            else type(
                rt.get_ranked_memref_descriptor(
                    np.zeros(array.shape, dtype=second_dtype)
                )
            )
        )
        self.output_type = type(
            "Outputs",
            (ctypes.Structure,),
            {"_fields_": [("0", self.descriptor), ("1", second_desc)]},
        )
        self.graph = SimpleNamespace(
            _func_name="allocating_alias",
            _output_descriptor=self.output_type,
            _output_memref=[None, None],
            _runtime_allocators={"malloc", "free"},
        )
        self.alloc_bytes = alloc_bytes
        self.callbacks = {}

    def lookup(self, name):
        return self.call

    def register_runtime(self, name, callback):
        self.callbacks[name] = callback

    def alias_call(self, packed):
        source = ctypes.cast(
            packed[1], ctypes.POINTER(ctypes.POINTER(self.descriptor))
        ).contents.contents
        output = ctypes.cast(
            packed[0], ctypes.POINTER(ctypes.POINTER(self.output_type))
        ).contents.contents
        for i in range(2):
            target = getattr(output, str(i))
            ctypes.memmove(
                ctypes.addressof(target),
                ctypes.addressof(source),
                ctypes.sizeof(source),
            )

    def call(self, packed):
        self.alias_call(packed)
        source = ctypes.cast(
            packed[1], ctypes.POINTER(ctypes.POINTER(self.descriptor))
        ).contents.contents
        output = ctypes.cast(
            packed[0], ctypes.POINTER(ctypes.POINTER(self.output_type))
        ).contents.contents
        address = self.callbacks["buddy_malloc"](self.alloc_bytes)
        ctypes.memmove(address, source.aligned, min(32, self.alloc_bytes))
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

    def test_mixed_dtype_unaligned_byte_offset_preserves_values_and_aliasing(
        self,
    ):
        i16_desc = type(
            rt.get_ranked_memref_descriptor(np.zeros(3, dtype=np.int16))
        )
        f32_desc = type(
            rt.get_ranked_memref_descriptor(np.zeros(2, dtype=np.float32))
        )
        output_type = type(
            "UnalignedMixedOutputs",
            (ctypes.Structure,),
            {"_fields_": [("0", i16_desc), ("1", f32_desc)]},
        )

        # Case 1: Owned heap allocation starting at `address`, with int16 view
        # at `address + 2` and overlapping float32 view at `address + 4`.
        engine = AllocatingEngine(np.zeros(4, dtype=np.float32), alloc_bytes=16)
        engine.output_type = output_type
        engine.graph._output_descriptor = output_type
        execute = _TorchExecution(engine, engine.graph)
        released = []
        raw_free = execute.allocators.libc.free

        def counted_free(address):
            released.append(address)
            raw_free(address)

        execute.allocators.libc.free = counted_free

        def owned_unaligned_call(packed):
            output = ctypes.cast(
                packed[0], ctypes.POINTER(ctypes.POINTER(output_type))
            ).contents.contents
            address = engine.callbacks["buddy_malloc"](16)
            ctypes.memset(address, 0, 16)
            ctypes.c_int16.from_address(address + 2).value = 12345
            ctypes.c_float.from_address(address + 4).value = 3.25

            out0 = getattr(output, "0")
            out0.allocated = address
            out0.aligned = ctypes.cast(address + 2, type(out0.aligned))
            out0.offset = 0
            out0.shape[0] = 3
            out0.strides[0] = 1

            out1 = getattr(output, "1")
            out1.allocated = address
            out1.aligned = ctypes.cast(address + 4, type(out1.aligned))
            out1.offset = 0
            out1.shape[0] = 2
            out1.strides[0] = 1

        execute.function = owned_unaligned_call
        first, second = execute(torch.zeros(4, dtype=torch.float32))
        self.assertEqual(first.dtype, torch.int16)
        self.assertEqual(second.dtype, torch.float32)
        self.assertEqual(first[0].item(), 12345)
        self.assertEqual(second[0].item(), 3.25)
        self.assertEqual(
            first.untyped_storage().data_ptr(),
            second.untyped_storage().data_ptr(),
        )
        second[0] = -7.5
        expected_i16 = (
            torch.tensor([-7.5], dtype=torch.float32).view(torch.int16).tolist()
        )
        self.assertEqual(first[1:3].tolist(), expected_i16)
        del first
        gc.collect()
        self.assertFalse(released)
        del second
        gc.collect()
        self.assertEqual(len(released), 1)

        # Case 2: Borrowed/unowned buffer starting at an unaligned `+2` byte
        # address (`copy_storage=True`), which must pad inside the copied
        # buffer without reading bytes before `raw_addr + 2`.
        backing = (ctypes.c_byte * 16)()
        raw_addr = ctypes.addressof(backing)
        ctypes.c_int16.from_address(raw_addr + 2).value = -23456
        ctypes.c_float.from_address(raw_addr + 4).value = 6.5

        def borrowed_unaligned_call(packed):
            output = ctypes.cast(
                packed[0], ctypes.POINTER(ctypes.POINTER(output_type))
            ).contents.contents
            for key, offset, length in (("0", 2, 3), ("1", 4, 2)):
                target = getattr(output, key)
                target.allocated = raw_addr + 2
                target.aligned = ctypes.cast(
                    raw_addr + offset, type(target.aligned)
                )
                target.offset = 0
                target.shape[0] = length
                target.strides[0] = 1

        execute.function = borrowed_unaligned_call
        b_first, b_second = execute(torch.zeros(4, dtype=torch.float32))
        self.assertEqual(b_first[0].item(), -23456)
        self.assertEqual(b_second[0].item(), 6.5)
        self.assertEqual(
            b_first.untyped_storage().data_ptr(),
            b_second.untyped_storage().data_ptr(),
        )
        b_second[0] = 1.25
        self.assertEqual(ctypes.c_float.from_address(raw_addr + 4).value, 6.5)

    def test_high_bit_signed_allocated_address_normalization(self):
        # Top-bit-set addresses (e.g. ARM64 TBI/MTE tagged heap pointers or
        # 32-bit high-half user-space addresses) read back from signed
        # c_longlong `descriptor.allocated` fields as negative integers.
        ptr_bits = ctypes.sizeof(ctypes.c_void_p) * 8
        tagged_unsigned = (1 << (ptr_bits - 1)) | 0x123400
        signed_val = ctypes.c_longlong(tagged_unsigned).value
        if ptr_bits == 64:
            self.assertLess(signed_val, 0)
        self.assertEqual(_raw_addr(signed_val), tagged_unsigned)

        execute, _, _ = self.make_execution()
        freed = []
        execute.allocators.libc.free = lambda addr: freed.append(addr)
        with execute.allocators.lock:
            execute.allocators.live.add(tagged_unsigned)
        owner = execute.allocators.adopt(signed_val, None)
        self.assertIsNotNone(owner)
        self.assertFalse(execute.allocators.live)
        del owner
        gc.collect()
        self.assertEqual(freed, [tagged_unsigned])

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
        execute.function = engine.alias_call
        x = torch.arange(8, dtype=torch.float32)
        first, second = execute(x)
        torch.testing.assert_close(first, x)
        del first, second
        gc.collect()
        self.assertFalse(released)

    def test_allocator_safety_analysis_and_addressof_rewriting(self):
        with ir.Context() as ctx:
            # 1. Entry function returning memref.get_global must set
            # _analyze_non_global_outputs to False.
            mod_global_ret = ir.Module.parse(
                """
                module {
                  memref.global "private" constant @__const : memref<4xf32> = dense<2.0>
                  func.func @forward() -> memref<4xf32> {
                    %0 = memref.get_global @__const : memref<4xf32>
                    return %0 : memref<4xf32>
                  }
                }
                """,
                context=ctx,
            )
            self.assertFalse(
                _analyze_non_global_outputs(mod_global_ret.operation, "forward")
            )

            # 2. Entry function returning a view of memref.alloc while reading
            # memref.get_global internally must set _analyze_non_global_outputs
            # to True.
            mod_heap_ret = ir.Module.parse(
                """
                module {
                  memref.global "private" constant @__const : memref<4xf32> = dense<2.0>
                  func.func @forward() -> memref<2x2xf32> {
                    %c = memref.get_global @__const : memref<4xf32>
                    %a = memref.alloc() : memref<4xf32>
                    memref.copy %c, %a : memref<4xf32> to memref<4xf32>
                    %v = memref.expand_shape %a [[0, 1]] output_shape [2, 2] : memref<4xf32> into memref<2x2xf32>
                    return %v : memref<2x2xf32>
                  }
                }
                """,
                context=ctx,
            )
            self.assertTrue(
                _analyze_non_global_outputs(mod_heap_ret.operation, "forward")
            )

            # 3. Indirect llvm.call, pointer-returning llvm.intr.threadlocal.address,
            # unknown pointer-bearing external llvm.func, and _enable_external_calls
            # must all reject direct_native_alloc even when _non_global_outputs is True.
            safe_graph = SimpleNamespace(
                _ctx=ctx,
                _non_global_outputs=True,
                _enable_external_calls=False,
                _enabled_external_groups=(),
            )
            for snippet in (
                """
                module {
                  llvm.func @caller(%fn: !llvm.ptr) {
                    llvm.call %fn() : !llvm.ptr, () -> ()
                    llvm.return
                  }
                }
                """,
                """
                module {
                  llvm.func @llvm.intr.threadlocal.address(!llvm.ptr) -> !llvm.ptr
                }
                """,
                """
                module {
                  llvm.func @custom_allocator(i64) -> !llvm.ptr
                }
                """,
            ):
                mod = ir.Module.parse(snippet, context=ctx)
                self.assertFalse(
                    _can_use_direct_native_alloc(mod.operation, safe_graph)
                )

            # 4. Standard void memcpy intrinsic + libm scalar call + internal
            # llvm.mlir.global are accepted when _non_global_outputs is True,
            # and rejected when _enable_external_calls is True or
            # _non_global_outputs is False.
            mod_valid = ir.Module.parse(
                """
                module {
                  llvm.mlir.global private constant @__const(dense<0.0> : tensor<4xf32>) : !llvm.array<4 x f32>
                  llvm.func @malloc(i64) -> !llvm.ptr
                  llvm.func @free(!llvm.ptr)
                  llvm.func @expf(f32) -> f32
                  llvm.func @llvm.intr.memcpy.p0.p0.i64(!llvm.ptr, !llvm.ptr, i64, i1)
                }
                """,
                context=ctx,
            )
            self.assertTrue(
                _can_use_direct_native_alloc(mod_valid.operation, safe_graph)
            )
            ext_graph = SimpleNamespace(
                _ctx=ctx,
                _non_global_outputs=True,
                _enable_external_calls=True,
                _enabled_external_groups=(),
            )
            self.assertFalse(
                _can_use_direct_native_alloc(mod_valid.operation, ext_graph)
            )
            unsafe_graph = SimpleNamespace(
                _ctx=ctx,
                _non_global_outputs=False,
                _enabled_external_groups=(),
                _imported_module=ir.Module.parse(
                    """
                    module {
                      llvm.mlir.global private constant @__const(dense<1.0> : tensor<4xf32>) : !llvm.array<4 x f32>
                      llvm.func @malloc(i64) -> !llvm.ptr
                      llvm.func @free(!llvm.ptr)
                      llvm.func @use_free_ptr() -> !llvm.ptr {
                        %0 = llvm.mlir.addressof @free : !llvm.ptr
                        llvm.return %0 : !llvm.ptr
                      }
                    }
                    """,
                    context=ctx,
                ),
            )
            prepare_runtime_allocators(unsafe_graph)
            self.assertFalse(unsafe_graph._direct_native_alloc)
            self.assertEqual(
                unsafe_graph._runtime_allocators, {"malloc", "free"}
            )
            ir_text = str(unsafe_graph._imported_module)
            self.assertIn("@_mlir_ciface_buddy_free", ir_text)
            self.assertNotIn("addressof @free", ir_text)

            # Calling prepare_runtime_allocators again on an already-rewritten
            # module must remain idempotent and preserve _runtime_allocators.
            prepare_runtime_allocators(unsafe_graph)
            self.assertFalse(unsafe_graph._direct_native_alloc)
            self.assertEqual(
                unsafe_graph._runtime_allocators, {"malloc", "free"}
            )

    def test_direct_native_allocator_bypass_and_fast_dispatch(self):
        from buddy.compiler.frontend import DynamoCompiler
        from buddy.compiler.ops import tosa
        from torch._inductor.decomposition import decompositions

        class PointwiseAdd(torch.nn.Module):
            def forward(self, a, b):
                return a + b

        class ScalarSum(torch.nn.Module):
            def forward(self, a):
                return a.sum()

        class MatmulWithInternalZeroGlobal(torch.nn.Module):
            def forward(self, a, b):
                return torch.matmul(a, b) + torch.full((16, 16), 2.0)

        class ReturnConstant(torch.nn.Module):
            def forward(self, x):
                return torch.full((4,), 2.0)

        a, b = torch.randn(16, 16), torch.randn(16, 16)
        compiler = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        compiler.importer_by_export(PointwiseAdd(), a, b)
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
        self.assertIsNotNone(execute.local.frame.single_out_meta)
        torch.testing.assert_close(first, a + b, atol=1e-5, rtol=1e-5)

        with (
            patch.object(
                torch.Tensor,
                "numpy",
                side_effect=AssertionError(
                    "fast path must not call Tensor.numpy"
                ),
            ),
            patch.object(
                rt,
                "ranked_memref_to_numpy",
                side_effect=AssertionError(
                    "single-output fast path must bypass ranked_memref_to_numpy"
                ),
            ),
        ):
            second = execute(a, b)[0]
        torch.testing.assert_close(second, a + b, atol=1e-5, rtol=1e-5)

        # Non-contiguous inputs also use the single-output fast path for their
        # heap-allocated output buffer.
        with patch.object(
            rt,
            "ranked_memref_to_numpy",
            side_effect=AssertionError(
                "single-output fast path must also apply on copied inputs"
            ),
        ):
            transposed = execute(a.t(), b)[0]
        torch.testing.assert_close(transposed, a.t() + b, atol=1e-5, rtol=1e-5)
        del transposed

        view = second[1:]
        del first, second
        gc.collect()
        self.assertEqual(len(released), 2)
        del view
        gc.collect()
        self.assertEqual(len(released), 3)

        # 0-D scalar reduction outputs also take the single-output fast path.
        compiler_sum = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        compiler_sum.importer(ScalarSum(), a)
        exec_sum = compiler_sum.dynamo_run()
        self.assertTrue(exec_sum.direct_native_alloc)
        _ = exec_sum(a)[0]
        self.assertIsNotNone(exec_sum.local.frame.single_out_meta)
        with patch.object(
            rt,
            "ranked_memref_to_numpy",
            side_effect=AssertionError(
                "0-D scalar output must bypass ranked_memref_to_numpy"
            ),
        ):
            sum_out = exec_sum(a)[0]
        self.assertEqual(sum_out.shape, torch.Size([]))
        torch.testing.assert_close(sum_out, a.sum(), atol=1e-4, rtol=1e-4)
        del sum_out
        gc.collect()

        # Matmul + constant embeds private llvm.mlir.global constants for zero
        # fill and literal 2.0, yet returns a memref.alloc buffer and therefore
        # takes the direct native libc fast path too.
        compiler_mm = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        compiler_mm.importer(MatmulWithInternalZeroGlobal(), a, b)
        exec_mm = compiler_mm.dynamo_run()
        self.assertTrue(exec_mm.direct_native_alloc)
        mm_out = exec_mm(a, b)[0]
        torch.testing.assert_close(
            mm_out, torch.matmul(a, b) + 2.0, atol=1e-4, rtol=1e-4
        )
        del mm_out
        gc.collect()

        # Returning a constant directly must never allow mutating the constant
        # across invocations or freeing static global memory.
        x = torch.randn(4)
        compiler_const = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        compiler_const.importer(ReturnConstant(), x)
        exec_const = compiler_const.dynamo_run()
        out_const = exec_const(x)[0]
        torch.testing.assert_close(out_const, torch.full((4,), 2.0))
        out_const.zero_()
        torch.testing.assert_close(exec_const(x)[0], torch.full((4,), 2.0))
        del out_const
        gc.collect()


if __name__ == "__main__":
    unittest.main()

# RUN: %PYTHON %s
# ===- matmul_configuration.py -------------------------------------------------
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
# Regression tests for configurable 2D/batched matmul vector lowering and
# unit-minor-stride / indexing_maps safety guards.
#
# ===---------------------------------------------------------------------------

import unittest

import buddy_mlir.ir as ir
import torch
from buddy.compiler.frontend import (
    DynamoCompiler,
    _host_has_riscv_v,
    _parse_cpuinfo_riscv_extensions,
    _riscv_isa_extensions,
    _riscv_isa_has_ratified_v,
    make_default_torch_backend,
)
from buddy.compiler.graph import Graph
from buddy.compiler.graph.graph import (
    _can_run_batchmatmul_optimize,
    _can_run_matmul_vectorization,
)
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions


class Matmul(torch.nn.Module):
    def forward(self, a, b):
        return a @ b


class BatchMatmul(torch.nn.Module):
    def forward(self, a, b):
        return torch.bmm(a, b)


def _lower_raw_mlir_graph(mlir_text: str, **kwargs) -> str:
    with ir.Context() as ctx:
        graph = Graph.__new__(Graph)
        graph._ctx = ctx
        graph._imported_module = ir.Module.parse(mlir_text)
        graph.lower_to_llvm_ir(**kwargs)
        return str(graph._imported_module)


class TestMatmulConfiguration(unittest.TestCase):
    def run_matmul(self, size, vector_type):
        torch.manual_seed(42)
        a, b = torch.randn(31, 37), torch.randn(37, 43)
        compiler = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        compiler.importer_by_export(Matmul(), a, b)
        execute = compiler.dynamo_run(
            matmul_vector_size=size, matmul_vector_type=vector_type
        )
        torch.testing.assert_close(
            execute(a, b)[0], a @ b, atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            execute(a + 1, b)[0], (a + 1) @ b, atol=1e-4, rtol=1e-4
        )
        spelling = f"[{size}]" if vector_type == "scalable" else str(size)
        ir_text = str(compiler._imported_graphs[-1]._imported_module)
        self.assertIn(f"vector<{spelling}xf32>", ir_text)

    def run_batch_matmul(self, size):
        torch.manual_seed(7)
        a, b = torch.randn(3, 19, 23), torch.randn(3, 23, 29)
        compiler = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
            matmul_vector_size=size,
        )
        compiler.importer_by_export(BatchMatmul(), a, b)
        execute = compiler.dynamo_run()
        torch.testing.assert_close(
            execute(a, b)[0], torch.bmm(a, b), atol=1e-4, rtol=1e-4
        )
        ir_text = str(compiler._imported_graphs[-1]._imported_module)
        self.assertIn(f"vector<{size}xf32>", ir_text)

    def test_fixed_widths(self):
        for size in (4, 8, 16, 32):
            with self.subTest(size=size):
                self.run_matmul(size, "fixed")
                self.run_batch_matmul(size)

    def test_riscv_isa_parser_rejects_draft_vectors(self):
        self.assertTrue(
            _riscv_isa_has_ratified_v("rv64imafdcv_zicsr_zve64d_zvfh")
        )
        self.assertTrue(_riscv_isa_has_ratified_v("rv64imafdcvh_zicbom_zba"))
        self.assertTrue(
            _riscv_isa_has_ratified_v("rv64i2p1m2p0a2p1f2p2d2p2c2p0v1p0_zicsr")
        )
        self.assertFalse(_riscv_isa_has_ratified_v("rv64imafdc_zicsr"))
        self.assertFalse(
            _riscv_isa_has_ratified_v("rv64imafdcv0p7_zicsr_xtheadvector")
        )
        self.assertFalse(
            _riscv_isa_has_ratified_v("rv64imafdcv_zicsr_xtheadvector")
        )
        self.assertEqual(
            _riscv_isa_extensions("rv64imafdcv_zvfh1p0_zvfbfmin"),
            frozenset({"v", "zvfh", "zvfbfmin"}),
        )
        self.assertEqual(
            _parse_cpuinfo_riscv_extensions(
                "isa_ext\t\t: vendor_custom\n"
                "isa\t\t: rv64imafdcv_zvfh_zvfbfmin\n"
                "isa\t\t: rv64imafdcv_zvfh\n"
            ),
            frozenset({"v", "zvfh"}),
        )
        self.assertEqual(
            _parse_cpuinfo_riscv_extensions(
                "isa\t\t: rv64imafdcv_zvfh\nisa\t\t: rv64imafdc\n"
            ),
            frozenset(),
        )

    @unittest.skipUnless(
        _host_has_riscv_v(),
        "requires an RVV execution target",
    )
    def test_scalable_rvv(self):
        self.run_matmul(4, "scalable")
        a, b = torch.randn(17, 23), torch.randn(23, 19)
        backend = make_default_torch_backend(
            matmul_vector_size=4, matmul_vector_type="scalable"
        )
        compiled = torch.compile(Matmul().eval(), backend=backend)
        torch.testing.assert_close(compiled(a, b), a @ b, atol=1e-4, rtol=1e-4)

    def test_strided_and_nondefault_contractions_fallback_cleanly(self):
        strided_2d = (
            "module {\n"
            "  func.func @decode("
            "%a: memref<1x16xf32>, "
            "%b: memref<16x16xf32, strided<[1, 16]>>, "
            "%c: memref<1x16xf32>) {\n"
            "    linalg.matmul ins(%a, %b : memref<1x16xf32>, "
            "memref<16x16xf32, strided<[1, 16]>>) "
            "outs(%c : memref<1x16xf32>)\n"
            "    return\n"
            "  }\n"
            "}\n"
        )
        strided_3d = (
            "module {\n"
            "  func.func @bmm("
            "%a: memref<2x4x8xf32>, "
            "%b: memref<2x8x4xf32, strided<[32, 1, 8]>>, "
            "%c: memref<2x4x4xf32>) {\n"
            "    linalg.batch_matmul ins(%a, %b : memref<2x4x8xf32>, "
            "memref<2x8x4xf32, strided<[32, 1, 8]>>) "
            "outs(%c : memref<2x4x4xf32>)\n"
            "    return\n"
            "  }\n"
            "}\n"
        )
        transposed_map_2d = (
            "#map0 = affine_map<(d0, d1, d2) -> (d0, d2)>\n"
            "#map1 = affine_map<(d0, d1, d2) -> (d1, d2)>\n"
            "#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>\n"
            "module {\n"
            "  func.func @transb("
            "%a: memref<1x16xf32>, "
            "%b: memref<16x16xf32>, "
            "%c: memref<1x16xf32>) {\n"
            "    linalg.matmul indexing_maps = [#map0, #map1, #map2] "
            "ins(%a, %b : memref<1x16xf32>, memref<16x16xf32>) "
            "outs(%c : memref<1x16xf32>)\n"
            "    return\n"
            "  }\n"
            "}\n"
        )
        with ir.Context():
            mod_2d = ir.Module.parse(strided_2d)
            self.assertFalse(_can_run_matmul_vectorization(mod_2d.operation))
            mod_map = ir.Module.parse(transposed_map_2d)
            self.assertFalse(_can_run_matmul_vectorization(mod_map.operation))
            mod_3d = ir.Module.parse(strided_3d)
            self.assertFalse(_can_run_batchmatmul_optimize(mod_3d.operation))

        ir_2d = _lower_raw_mlir_graph(strided_2d)
        self.assertIn("llvm.func @decode", ir_2d)
        self.assertNotIn("vector<", ir_2d)

        ir_map = _lower_raw_mlir_graph(transposed_map_2d)
        self.assertIn("llvm.func @transb", ir_map)
        self.assertNotIn("vector<", ir_map)

        ir_3d = _lower_raw_mlir_graph(strided_3d)
        self.assertIn("llvm.func @bmm", ir_3d)
        self.assertNotIn("vector<", ir_3d)

        # Sub-byte i1 and non-power-of-two / >64-bit integer contractions must
        # bypass unmasked vectorization and lower via scalar affine loops.
        for width in (1, 24, 128):
            int_2d = (
                "module {\n"
                f"  func.func @mm_i{width}("
                f"%a: memref<4x8xi{width}>, "
                f"%b: memref<8x16xi{width}>, "
                f"%c: memref<4x16xi{width}>) {{\n"
                f"    linalg.matmul ins(%a, %b : memref<4x8xi{width}>, "
                f"memref<8x16xi{width}>) outs(%c : memref<4x16xi{width}>)\n"
                "    return\n"
                "  }\n"
                "}\n"
            )
            int_3d = (
                "module {\n"
                f"  func.func @bmm_i{width}("
                f"%a: memref<2x4x8xi{width}>, "
                f"%b: memref<2x8x16xi{width}>, "
                f"%c: memref<2x4x16xi{width}>) {{\n"
                f"    linalg.batch_matmul ins(%a, %b : memref<2x4x8xi{width}>, "
                f"memref<2x8x16xi{width}>) outs(%c : memref<2x4x16xi{width}>)\n"
                "    return\n"
                "  }\n"
                "}\n"
            )
            with self.subTest(int_width=width):
                with ir.Context():
                    self.assertFalse(
                        _can_run_matmul_vectorization(
                            ir.Module.parse(int_2d).operation
                        )
                    )
                    self.assertFalse(
                        _can_run_batchmatmul_optimize(
                            ir.Module.parse(int_3d).operation
                        )
                    )
                self.assertNotIn("vector<", _lower_raw_mlir_graph(int_2d))
                self.assertNotIn("vector<", _lower_raw_mlir_graph(int_3d))

        # Mixed batch_matmul modules containing an unsupported float type
        # (e.g. f8E4M3FN alongside f32) must not trigger batchmatmul-optimize.
        mixed_f8_bmm = (
            "module {\n"
            "  func.func @bmm_mix("
            "%a1: memref<2x4x8xf32>, %b1: memref<2x8x16xf32>, "
            "%c1: memref<2x4x16xf32>, "
            "%a2: memref<2x4x8xf8E4M3FN>, %b2: memref<2x8x16xf8E4M3FN>, "
            "%c2: memref<2x4x16xf8E4M3FN>) {\n"
            "    linalg.batch_matmul ins(%a1, %b1 : memref<2x4x8xf32>, "
            "memref<2x8x16xf32>) outs(%c1 : memref<2x4x16xf32>)\n"
            "    linalg.batch_matmul ins(%a2, %b2 : memref<2x4x8xf8E4M3FN>, "
            "memref<2x8x16xf8E4M3FN>) outs(%c2 : memref<2x4x16xf8E4M3FN>)\n"
            "    return\n"
            "  }\n"
            "}\n"
        )
        with ir.Context():
            self.assertFalse(
                _can_run_batchmatmul_optimize(
                    ir.Module.parse(mixed_f8_bmm).operation
                )
            )
        ir_mix = _lower_raw_mlir_graph(mixed_f8_bmm)
        self.assertIn("llvm.func @bmm_mix", ir_mix)
        self.assertNotIn("vector<", ir_mix)

    def test_invalid_configuration(self):
        graph = Graph.__new__(Graph)
        for size in (0, -1, True, "4"):
            with (
                self.subTest(size=size),
                self.assertRaisesRegex(ValueError, "positive integer"),
            ):
                graph.lower_to_llvm_ir(matmul_vector_size=size)
            with (
                self.subTest(compiler_size=size),
                self.assertRaisesRegex(ValueError, "positive integer"),
            ):
                DynamoCompiler(matmul_vector_size=size)
        with self.assertRaisesRegex(ValueError, "fixed or scalable"):
            graph.lower_to_llvm_ir(matmul_vector_type="unknown")
        with self.assertRaisesRegex(ValueError, "fixed or scalable"):
            DynamoCompiler(matmul_vector_type="unknown")


if __name__ == "__main__":
    unittest.main()

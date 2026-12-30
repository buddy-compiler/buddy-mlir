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
# Regression tests for configurable 2D/batched matmul vector lowering, RVV 1.0
# zero-spill defaults, stride/map safety guards, and M=1 decode vectorization.
#
# ===---------------------------------------------------------------------------

import os
import unittest
from unittest import mock

import buddy_mlir.ir as ir
import torch
from buddy.compiler.frontend import (
    DynamoCompiler,
    _host_has_riscv_v,
    _host_riscv_vscale,
    _parse_cpuinfo_riscv_extensions,
    _riscv_isa_extensions,
    _riscv_isa_has_ratified_v,
    make_default_torch_backend,
)
from buddy.compiler.graph import Graph
from buddy.compiler.graph.graph import (
    _can_run_batchmatmul_optimize,
    _can_run_matmul_vectorization,
    _should_run_matmul_decode_pass,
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
    def test_scalable_rvv_and_f64_zero_spill_defaults(self):
        self.run_matmul(4, "scalable")
        a, b = torch.randn(17, 23), torch.randn(23, 19)
        backend = make_default_torch_backend(
            matmul_vector_size=4, matmul_vector_type="scalable"
        )
        compiled = torch.compile(Matmul().eval(), backend=backend)
        torch.testing.assert_close(compiled(a, b), a @ b, atol=1e-4, rtol=1e-4)

        # 64-bit contractions must default to 2 scalable lanes (LMUL=2) rather
        # than 4 scalable lanes (LMUL=4) to keep 8 accumulators spill-free.
        a64 = torch.randn(17, 23, dtype=torch.float64)
        b64 = torch.randn(23, 19, dtype=torch.float64)
        c64 = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        c64.importer_by_export(Matmul(), a64, b64)
        exec64 = c64.dynamo_run()
        torch.testing.assert_close(
            exec64(a64, b64)[0], a64 @ b64, atol=1e-10, rtol=1e-10
        )
        ir64 = str(c64._imported_graphs[-1]._imported_module)
        self.assertIn("vector<[2]xf64>", ir64)
        self.assertNotIn("vector<[4]xf64>", ir64)

        # Stale cross-compile BUDDY_RISCV_VLEN must not trick in-process host
        # JIT into enabling unmasked decode stores for N < hardware decode VL.
        vscale = _host_riscv_vscale()
        self.assertIsNotNone(vscale)
        self.assertGreaterEqual(vscale, 2)
        with mock.patch.dict(os.environ, {"BUDDY_RISCV_VLEN": "64"}):
            x12, w12 = torch.randn(1, 16), torch.randn(16, 12)
            c12 = DynamoCompiler(
                primary_registry=tosa.ops_registry,
                aot_autograd_decomposition=decompositions,
            )
            c12.importer_by_export(Matmul(), x12, w12)
            exec12 = c12.dynamo_run()
            torch.testing.assert_close(
                exec12(x12, w12)[0], x12 @ w12, atol=1e-4, rtol=1e-4
            )
            ir12 = str(c12._imported_graphs[-1]._imported_module)
            self.assertEqual(ir12.count("omp.parallel"), 2)

        # Unknown host vscale (probe returning None) must skip tail-less decode
        # instead of assuming VLEN=128 (vscale=2).
        with mock.patch(
            "buddy.compiler.frontend._host_riscv_vscale", return_value=None
        ):
            x16, w16 = torch.randn(1, 16), torch.randn(16, 16)
            c_unknown = DynamoCompiler(
                primary_registry=tosa.ops_registry,
                aot_autograd_decomposition=decompositions,
            )
            c_unknown.importer_by_export(Matmul(), x16, w16)
            exec_unknown = c_unknown.dynamo_run()
            torch.testing.assert_close(
                exec_unknown(x16, w16)[0], x16 @ w16, atol=1e-4, rtol=1e-4
            )
            ir_unknown = str(c_unknown._imported_graphs[-1]._imported_module)
            self.assertEqual(ir_unknown.count("omp.parallel"), 2)

        # When an RVV 1.0 host lacks Zvfh/Zvfhmin or Zvfbfmin, auto-selection
        # must fall back to zero-spill fixed vectors for f16/bf16 contractions
        # instead of triggering scalable type-legalization aborts.
        with mock.patch(
            "buddy.compiler.frontend._host_riscv_extensions",
            return_value=frozenset({"v"}),
        ):
            for dt, tol in ((torch.float16, 5e-2), (torch.bfloat16, 1e-1)):
                ah = torch.randn(8, 16, dtype=dt)
                bh = torch.randn(16, 32, dtype=dt)
                ch = DynamoCompiler(
                    primary_registry=tosa.ops_registry,
                    aot_autograd_decomposition=decompositions,
                )
                ch.importer_by_export(Matmul(), ah, bh)
                exech = ch.dynamo_run()
                outh = exech(ah, bh)[0]
                torch.testing.assert_close(
                    outh.float(), ah.float() @ bh.float(), atol=tol, rtol=tol
                )
                irh = str(ch._imported_graphs[-1]._imported_module)
                el = "f16" if dt == torch.float16 else "bf16"
                self.assertIn(f"vector<{4 * vscale}x{el}>", irh)
                self.assertNotIn("vector<[", irh)

    def test_rvv_half_and_bf16_extension_fallbacks(self):
        def raw_mm(a_el: str, b_el: str, c_el: str) -> str:
            return (
                "module {\n"
                "  func.func @mm("
                f"%a: memref<4x8x{a_el}>, "
                f"%b: memref<8x32x{b_el}>, "
                f"%c: memref<4x32x{c_el}>) {{\n"
                f"    linalg.matmul ins(%a, %b : memref<4x8x{a_el}>, "
                f"memref<8x32x{b_el}>) outs(%c : memref<4x32x{c_el}>)\n"
                "    return\n"
                "  }\n"
                "}\n"
            )

        # Base +v without Zvfh/Zvfbfmin (e.g. generic rv64gcv): f32 stays
        # scalable, whereas f16, bf16, and mixed f16->f32 fall back to fixed.
        ir_f32 = _lower_raw_mlir_graph(
            raw_mm("f32", "f32", "f32"),
            matmul_vscale=2,
            matmul_rvv_extensions={"v"},
        )
        self.assertIn("vector<[4]xf32>", ir_f32)

        for a_el, b_el, c_el in (
            ("f16", "f16", "f16"),
            ("bf16", "bf16", "bf16"),
            ("f16", "f16", "f32"),
        ):
            ir_fb = _lower_raw_mlir_graph(
                raw_mm(a_el, b_el, c_el),
                matmul_vscale=2,
                matmul_rvv_extensions={"v"},
            )
            self.assertIn(f"vector<8x{b_el}>", ir_fb)
            self.assertNotIn("vector<[", ir_fb)

        # +v + Zvfh without Zvfbfmin: f16 uses scalable vectors, bf16 stays
        # on zero-spill fixed vectors sized to 4 * vscale.
        ir_f16_zvfh = _lower_raw_mlir_graph(
            raw_mm("f16", "f16", "f16"),
            matmul_vscale=4,
            matmul_rvv_extensions={"v", "zvfh"},
        )
        self.assertIn("vector<[4]xf16>", ir_f16_zvfh)

        ir_bf16_no_ext = _lower_raw_mlir_graph(
            raw_mm("bf16", "bf16", "bf16"),
            matmul_vscale=4,
            matmul_rvv_extensions={"v", "zvfh"},
        )
        self.assertIn("vector<16xbf16>", ir_bf16_no_ext)
        self.assertNotIn("vector<[", ir_bf16_no_ext)

        # +v + Zvfhmin + Zvfbfmin: both f16 and bf16 use scalable vectors.
        for el in ("f16", "bf16"):
            ir_ok = _lower_raw_mlir_graph(
                raw_mm(el, el, el),
                matmul_vscale=2,
                matmul_rvv_extensions={"v", "zvfhmin", "zvfbfmin"},
            )
            self.assertIn(f"vector<[4]x{el}>", ir_ok)

    def test_default_target_vector_selection_and_decode_matmul(self):
        torch.manual_seed(11)
        is_rvv = _host_has_riscv_v()
        vscale = _host_riscv_vscale() if is_rvv else None

        if is_rvv and vscale is not None:
            cases = (
                (4 * vscale * 2, "vector<[4]xf32>", 1),
                (8 * vscale * 8, "vector<[8]xf32>", 1),
                (16 * vscale * 16, "vector<[16]xf32>", 1),
                (43, "vector<[4]xf32>", 2),
            )
        else:
            expected_fixed = "vector<[4]xf32>" if is_rvv else "vector<32xf32>"
            cases = (
                (64, expected_fixed, 2 if is_rvv else 1),
                (512, expected_fixed, 2 if is_rvv else 1),
                (43, expected_fixed, 2),
            )

        for n, expected_vec, expected_omp in cases:
            with self.subTest(n=n):
                x, w = torch.randn(1, 32), torch.randn(32, n)
                compiler = DynamoCompiler(
                    primary_registry=tosa.ops_registry,
                    aot_autograd_decomposition=decompositions,
                )
                compiler.importer_by_export(Matmul(), x, w)
                execute = compiler.dynamo_run()
                torch.testing.assert_close(
                    execute(x, w)[0], x @ w, atol=1e-4, rtol=1e-4
                )
                ir_text = str(compiler._imported_graphs[-1]._imported_module)
                self.assertIn(expected_vec, ir_text)
                self.assertEqual(ir_text.count("omp.parallel"), expected_omp)
                if expected_omp == 1:
                    self.assertNotIn("@__constant_", ir_text)

        # Direct Graph.lower_to_llvm_ir() stays target-neutral (32 fixed lanes).
        x_aot, w_aot = torch.randn(8, 32), torch.randn(32, 32)
        aot_compiler = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        (aot_graph,) = aot_compiler.importer_by_export(Matmul(), x_aot, w_aot)
        aot_graph.compile()
        self.assertIn("vector<32xf32>", str(aot_graph._imported_module))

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
        dynamic_n_decode = (
            "module {\n"
            "  func.func @dyn_decode("
            "%a: memref<1x16xf32>, "
            "%b: memref<16x?xf32>, "
            "%c: memref<1x?xf32>) {\n"
            "    linalg.matmul ins(%a, %b : memref<1x16xf32>, "
            "memref<16x?xf32>) outs(%c : memref<1x?xf32>)\n"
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
            self.assertFalse(
                _should_run_matmul_decode_pass(mod_2d.operation, 8)
            )
            self.assertFalse(_can_run_matmul_vectorization(mod_2d.operation))

            mod_map = ir.Module.parse(transposed_map_2d)
            self.assertFalse(
                _should_run_matmul_decode_pass(mod_map.operation, 8)
            )
            self.assertFalse(_can_run_matmul_vectorization(mod_map.operation))

            mod_dyn = ir.Module.parse(dynamic_n_decode)
            self.assertFalse(
                _should_run_matmul_decode_pass(mod_dyn.operation, 8)
            )
            self.assertTrue(_can_run_matmul_vectorization(mod_dyn.operation))

            mod_3d = ir.Module.parse(strided_3d)
            self.assertFalse(_can_run_batchmatmul_optimize(mod_3d.operation))

        # Full Graph.lower_to_llvm_ir() must succeed via affine-loop fallback
        # instead of failing vector.load unit-minor-stride verification.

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

        # Shared or pre-mutated zero-initialized M=1 output buffers must not
        # be routed to decode's zeroInitCopy erasure (which would otherwise
        # double-erase the copy or overwrite intervening writes).
        shared_zero_init_decode = (
            "module {\n"
            '  memref.global "private" constant @__zero : '
            "memref<1x32xf32> = dense<0.0>\n"
            "  func.func @accum("
            "%a1: memref<1x8xf32>, %b1: memref<8x32xf32>, "
            "%a2: memref<1x8xf32>, %b2: memref<8x32xf32>) "
            "-> memref<1x32xf32> {\n"
            "    %z = memref.get_global @__zero : memref<1x32xf32>\n"
            "    %c = memref.alloc() : memref<1x32xf32>\n"
            "    memref.copy %z, %c : memref<1x32xf32> to memref<1x32xf32>\n"
            "    linalg.matmul ins(%a1, %b1 : memref<1x8xf32>, "
            "memref<8x32xf32>) outs(%c : memref<1x32xf32>)\n"
            "    linalg.matmul ins(%a2, %b2 : memref<1x8xf32>, "
            "memref<8x32xf32>) outs(%c : memref<1x32xf32>)\n"
            "    return %c : memref<1x32xf32>\n"
            "  }\n"
            "}\n"
        )
        mutated_zero_init_decode = (
            "module {\n"
            '  memref.global "private" constant @__zero : '
            "memref<1x32xf32> = dense<0.0>\n"
            "  func.func @mutated("
            "%a: memref<1x8xf32>, %b: memref<8x32xf32>, %bias: f32) "
            "-> memref<1x32xf32> {\n"
            "    %c0 = arith.constant 0 : index\n"
            "    %z = memref.get_global @__zero : memref<1x32xf32>\n"
            "    %c = memref.alloc() : memref<1x32xf32>\n"
            "    memref.copy %z, %c : memref<1x32xf32> to memref<1x32xf32>\n"
            "    memref.store %bias, %c[%c0, %c0] : memref<1x32xf32>\n"
            "    linalg.matmul ins(%a, %b : memref<1x8xf32>, "
            "memref<8x32xf32>) outs(%c : memref<1x32xf32>)\n"
            "    return %c : memref<1x32xf32>\n"
            "  }\n"
            "}\n"
        )
        with ir.Context():
            mod_accum = ir.Module.parse(shared_zero_init_decode)
            self.assertFalse(
                _should_run_matmul_decode_pass(mod_accum.operation, 8)
            )
            mod_mut = ir.Module.parse(mutated_zero_init_decode)
            self.assertFalse(
                _should_run_matmul_decode_pass(mod_mut.operation, 8)
            )

        ir_accum = _lower_raw_mlir_graph(
            shared_zero_init_decode, matmul_vector_size=8
        )
        self.assertIn("llvm.func @accum", ir_accum)
        self.assertEqual(ir_accum.count("omp.parallel"), 4)

        ir_mut = _lower_raw_mlir_graph(
            mutated_zero_init_decode, matmul_vector_size=8
        )
        self.assertIn("llvm.func @mutated", ir_mut)
        self.assertEqual(ir_mut.count("omp.parallel"), 2)

    def test_invalid_configuration(self):
        graph = Graph.__new__(Graph)
        for size in (0, -1, True, "4"):
            with (
                self.subTest(size=size),
                self.assertRaisesRegex(ValueError, "positive integer"),
            ):
                graph.lower_to_llvm_ir(matmul_vector_size=size)
            with (
                self.subTest(vscale=size),
                self.assertRaisesRegex(ValueError, "positive integer"),
            ):
                graph.lower_to_llvm_ir(matmul_vscale=size)
            with (
                self.subTest(compiler_size=size),
                self.assertRaisesRegex(ValueError, "positive integer"),
            ):
                DynamoCompiler(matmul_vector_size=size)
        with self.assertRaisesRegex(ValueError, "fixed or scalable"):
            graph.lower_to_llvm_ir(matmul_vector_type="unknown")
        with self.assertRaisesRegex(ValueError, "fixed or scalable"):
            DynamoCompiler(matmul_vector_type="unknown")
        for bad_exts in ("v", b"v", [1]):
            with (
                self.subTest(exts=bad_exts),
                self.assertRaisesRegex(ValueError, "collection of extension"),
            ):
                graph.lower_to_llvm_ir(matmul_rvv_extensions=bad_exts)


if __name__ == "__main__":
    unittest.main()

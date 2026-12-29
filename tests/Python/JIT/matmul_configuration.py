# RUN: %PYTHON %s

import unittest

import torch
import torch.nn.functional as F
from buddy.compiler.frontend import DynamoCompiler, make_default_torch_backend
from buddy.compiler.graph import Graph
from buddy.compiler.graph.graph import _host_has_riscv_v
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions


class Matmul(torch.nn.Module):
    def forward(self, a, b):
        return a @ b


class BatchMatmul(torch.nn.Module):
    def forward(self, a, b):
        return torch.bmm(a, b)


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
        self.assertIn(
            f"vector<{spelling}xf32>", str(execute.graph._imported_module)
        )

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
        self.assertIn(
            f"vector<{size}xf32>", str(execute.graph._imported_module)
        )

    def test_fixed_widths(self):
        for size in (4, 8, 16, 32):
            with self.subTest(size=size):
                self.run_matmul(size, "fixed")
                self.run_batch_matmul(size)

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

    def test_default_target_vector_selection_and_decode_matmul(self):
        torch.manual_seed(11)
        for k, n in ((32, 43), (256, 517)):
            with self.subTest(shape=(1, k, n)):
                x, w = torch.randn(1, k), torch.randn(k, n)
                compiler = DynamoCompiler(
                    primary_registry=tosa.ops_registry,
                    aot_autograd_decomposition=decompositions,
                )
                compiler.importer_by_export(Matmul(), x, w)
                execute = compiler.dynamo_run()
                torch.testing.assert_close(
                    execute(x, w)[0], x @ w, atol=1e-4, rtol=1e-4
                )
                expected_vec = (
                    "vector<[4]xf32>"
                    if _host_has_riscv_v()
                    else "vector<32xf32>"
                )
                ir_text = str(execute.graph._imported_module)
                self.assertIn(expected_vec, ir_text)
                self.assertNotIn("__constant_", ir_text)
                if n == 517:
                    self.assertIn("omp.loop_nest", ir_text)

    def test_l1_tiled_gemm_and_2d_parallel_batch_matmul(self):
        torch.manual_seed(29)

        class AddMM2D(torch.nn.Module):
            def forward(self, bias, a, b):
                return torch.addmm(bias, a, b)

        for dtype, tol in ((torch.float32, 1e-4), (torch.float64, 1e-10)):
            with self.subTest(dtype=dtype):
                a = torch.randn(67, 131, dtype=dtype)
                b = torch.randn(131, 73, dtype=dtype)
                compiler = DynamoCompiler(
                    primary_registry=tosa.ops_registry,
                    aot_autograd_decomposition=decompositions,
                )
                compiler.importer_by_export(Matmul(), a, b)
                execute = compiler.dynamo_run()
                torch.testing.assert_close(
                    execute(a, b)[0], a @ b, atol=tol, rtol=tol
                )
                ir_text = str(execute.graph._imported_module)
                self.assertNotIn("__constant_", ir_text)
                self.assertIn("omp.loop_nest", ir_text)

        bias = torch.randn(35, 53)
        a2, b2 = torch.randn(35, 71), torch.randn(71, 53)
        compiled_addmm = torch.compile(
            AddMM2D().eval(), backend=make_default_torch_backend()
        )
        torch.testing.assert_close(
            compiled_addmm(bias, a2, b2),
            torch.addmm(bias, a2, b2),
            atol=1e-4,
            rtol=1e-4,
        )

        # Single-batch BMM still parallelizes over 2D (M, N) tiles.
        ba = torch.randn(1, 96, 128)
        bb = torch.randn(1, 128, 96)
        compiler = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        compiler.importer_by_export(BatchMatmul(), ba, bb)
        execute_bmm = compiler.dynamo_run()
        torch.testing.assert_close(
            execute_bmm(ba, bb)[0],
            torch.bmm(ba, bb),
            atol=1e-4,
            rtol=1e-4,
        )
        self.assertIn("omp.loop_nest", str(execute_bmm.graph._imported_module))

    def test_fused_transposed_rhs_matmul_and_mha(self):
        torch.manual_seed(19)

        class LinearLayer(torch.nn.Module):
            def forward(self, x, w, b):
                return F.linear(x, w, b)

        class AddMM2DBias(torch.nn.Module):
            def forward(self, bias, x, w):
                return torch.addmm(bias, x, w.t())

        class AttentionScores(torch.nn.Module):
            def forward(self, q, k):
                return torch.matmul(q, k.transpose(-2, -1))

        for m, k, n in ((17, 37, 29), (1, 64, 96)):
            with self.subTest(linear=(m, k, n)):
                x = torch.randn(m, k)
                w = torch.randn(n, k)
                b = torch.randn(n)
                compiler = DynamoCompiler(
                    primary_registry=tosa.ops_registry,
                    aot_autograd_decomposition=decompositions,
                )
                compiler.importer_by_export(LinearLayer(), x, w, b)
                execute = compiler.dynamo_run()
                torch.testing.assert_close(
                    execute(x, w, b)[0],
                    F.linear(x, w, b),
                    atol=1e-4,
                    rtol=1e-4,
                )
                ir_text = str(execute.graph._imported_module)
                self.assertNotIn("__constant_", ir_text)
                self.assertIn("llvm.intr.vector.reduce.fadd", ir_text)

        bias2d = torch.randn(11, 13)
        x2 = torch.randn(11, 19)
        w2 = torch.randn(13, 19)
        compiled_addmm = torch.compile(
            AddMM2DBias().eval(), backend=make_default_torch_backend()
        )
        torch.testing.assert_close(
            compiled_addmm(bias2d, x2, w2),
            torch.addmm(bias2d, x2, w2.t()),
            atol=1e-4,
            rtol=1e-4,
        )

        q = torch.randn(1, 4, 19, 23)
        k_t = torch.randn(1, 4, 29, 23)
        compiler = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        compiler.importer_by_export(AttentionScores(), q, k_t)
        execute_qk = compiler.dynamo_run()
        torch.testing.assert_close(
            execute_qk(q, k_t)[0],
            torch.matmul(q, k_t.transpose(-2, -1)),
            atol=1e-4,
            rtol=1e-4,
        )
        self.assertIn(
            "llvm.intr.vector.reduce.fadd",
            str(execute_qk.graph._imported_module),
        )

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

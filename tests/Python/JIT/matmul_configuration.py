# RUN: %PYTHON %s

import unittest

import torch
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
        for n in (64, 43):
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
                expected_vec = (
                    "vector<[4]xf32>"
                    if _host_has_riscv_v()
                    else "vector<32xf32>"
                )
                ir_text = str(execute.graph._imported_module)
                self.assertIn(expected_vec, ir_text)
                if n == 64:
                    self.assertRegex(
                        ir_text,
                        r"(?s)%(\w+) = llvm\.mlir\.constant\(64 : i64\)"
                        r".*omp\.loop_nest[^\n]*to \(%\1\)",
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

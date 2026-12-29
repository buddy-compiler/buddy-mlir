# RUN: %PYTHON %s

import unittest

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions


class SharedProducer(torch.nn.Module):
    def forward(self, a, b):
        product = a * b
        return product, torch.relu(product + a)


class TestFusion(unittest.TestCase):
    def test_shared_producer_and_broadcast(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(42)
                a = torch.randn(16, 32).to(dtype)
                b = torch.randn(32).to(dtype)
                model = SharedProducer()
                compiler = DynamoCompiler(
                    primary_registry=tosa.ops_registry,
                    aot_autograd_decomposition=decompositions,
                )
                compiler.importer_by_export(model, a, b)
                execute = compiler.dynamo_run()
                retained = execute(a, b)
                expected = list(model(a, b))
                torch.testing.assert_close(retained, expected)
                backing = torch.zeros(16, 64, dtype=dtype)
                backing[:, ::2] = a + 1
                other = execute(backing[:, ::2], b)
                torch.testing.assert_close(other, list(model(a + 1, b)))
                torch.testing.assert_close(retained, expected)

    def test_hardswish_single_allocation_and_contraction_guards(self):
        class Hardswish(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.hardswish(x)

        class SwiGLU3D(torch.nn.Module):
            def forward(self, x, w_gate, w_up, w_down):
                gate = torch.nn.functional.silu(
                    torch.nn.functional.linear(x, w_gate)
                )
                up = torch.nn.functional.linear(x, w_up)
                return torch.nn.functional.linear(gate * up, w_down)

        class Attention4D(torch.nn.Module):
            def forward(self, q, k, v):
                scores = torch.matmul(q, k.transpose(-2, -1)) * 0.25
                probs = torch.softmax(scores, dim=-1)
                return torch.matmul(probs, v)

        torch.manual_seed(0)
        x_hs = torch.randn(2, 3, 16, 16)
        comp_hs = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        comp_hs.importer_by_export(Hardswish(), x_hs)
        exec_hs = comp_hs.dynamo_run()
        ir_hs = str(exec_hs.graph._imported_module)
        malloc_calls = ir_hs.count("llvm.call @malloc") + ir_hs.count(
            "llvm.call @_mlir_ciface_buddy_malloc"
        )
        self.assertEqual(malloc_calls, 1)
        torch.testing.assert_close(
            exec_hs(x_hs)[0], Hardswish()(x_hs), atol=1e-4, rtol=1e-4
        )

        x_sw = torch.randn(1, 8, 16)
        wg = torch.randn(32, 16)
        wu = torch.randn(32, 16)
        wd = torch.randn(16, 32)
        comp_sw = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        comp_sw.importer_by_export(SwiGLU3D(), x_sw, wg, wu, wd)
        exec_sw = comp_sw.dynamo_run()
        torch.testing.assert_close(
            exec_sw(x_sw, wg, wu, wd)[0],
            SwiGLU3D()(x_sw, wg, wu, wd),
            atol=1e-4,
            rtol=1e-4,
        )

        q, k, v = (
            torch.randn(1, 2, 8, 4),
            torch.randn(1, 2, 8, 4),
            torch.randn(1, 2, 8, 4),
        )
        comp_attn = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        comp_attn.importer_by_export(Attention4D(), q, k, v)
        exec_attn = comp_attn.dynamo_run()
        torch.testing.assert_close(
            exec_attn(q, k, v)[0],
            Attention4D()(q, k, v),
            atol=1e-4,
            rtol=1e-4,
        )


if __name__ == "__main__":
    unittest.main()

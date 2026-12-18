# RUN: %PYTHON %s | FileCheck %s
import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph.operation import AmaxOp, GQAAttentionFusedOp
from buddy.compiler.graph.transform import gqa_attention_fusion, simply_fuse
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions


def attention(q, k, v, mask):
    b, h, length, dim = k.shape
    groups = q.shape[1] // h
    k = (
        k[:, :, None]
        .expand(b, h, groups, length, dim)
        .reshape(b, h * groups, length, dim)
    )
    v = (
        v[:, :, None]
        .expand(b, h, groups, length, dim)
        .reshape(b, h * groups, length, dim)
    )
    scaled = q * 0.125
    scores = scaled @ k.transpose(2, 3) + mask
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    return probs @ v, k  # Shared producer must survive fusion.


def trace(heads, kv, length, dim, rows=1):
    compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=decompositions,
    )
    return compiler.importer(
        attention,
        torch.randn(1, heads, rows, dim, dtype=torch.float16),
        torch.randn(1, kv, length, dim, dtype=torch.float16),
        torch.randn(1, kv, length, dim, dtype=torch.float16),
        torch.zeros(1, 1, rows, length, dtype=torch.float16),
    )[0]


for dims in ((6, 2, 64, 32), (8, 2, 48, 64)):
    graph = trace(*dims)
    graph.fuse_ops([simply_fuse, gqa_attention_fusion])
    fused = [n for n in graph.body if isinstance(n, GQAAttentionFusedOp)]
    assert len(fused) == 1 and fused[0].kwargs["scale"] == 1.0
    assert graph.node_table[fused[0].args[0]].args[1] == 0.125
    graph.lower_to_top_level_ir()
    graph._imported_module.operation.verify()
    assert "affine.parallel" in str(graph._imported_module)
print("shape-derived GQA and shared producer: PASS")
# CHECK: shape-derived GQA and shared producer: PASS
for bad in ("prefill", "wrong-axis"):
    graph = trace(6, 2, 64, 32, rows=2 if bad == "prefill" else 1)
    if bad == "wrong-axis":
        next(n for n in graph.body if isinstance(n, AmaxOp)).args[1] = [-2]
    graph.fuse_ops([simply_fuse, gqa_attention_fusion])
    assert not any(isinstance(n, GQAAttentionFusedOp) for n in graph.body)
print("unsupported attention left unchanged: PASS")
# CHECK: unsupported attention left unchanged: PASS

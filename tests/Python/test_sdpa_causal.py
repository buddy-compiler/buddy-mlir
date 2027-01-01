# RUN: %PYTHON %s 2>&1 | FileCheck %s
#
# scaled_dot_product_attention (ScaledDotProductFlashAttentionForCpuOp, the
# tosa lowering): is_causal masks the columns after each row (upper-left
# aligned, as PyTorch), run through Buddy against PyTorch; grouped key /
# value heads (enable_gqa) are refused with a message. And
# DynamoCompiler.importer traces transformers attention with an explicit
# causal mask and repeated key / value heads, whatever the torch version
# (transformers 5.26 under torch.compile relies on is_causal and enable_gqa
# from torch 2.14 on).

import torch
import torch.nn.functional as F
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph.operation import (
    ScaledDotProductFlashAttentionForCpuOp,
)
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions as inductor_decomp
from transformers import Qwen2Config, Qwen2ForCausalLM


def compiler():
    return DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=inductor_decomp,
    )


def buddy_backend(c):
    return lambda gm, inputs: c._compile_fx(gm, inputs, return_type="buddy")


torch.manual_seed(0)
q, k, v = (torch.randn(1, 4, 6, 16) for _ in range(3))


def causal(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


got = torch.compile(causal, backend=buddy_backend(compiler()))(q, k, v)
print(
    "is_causal matches PyTorch:",
    torch.allclose(got, causal(q, k, v), atol=1e-5),
)
# CHECK: is_causal matches PyTorch: True


def grouped(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)


kg, vg = k[:, :2], v[:, :2]
torch._dynamo.reset()
try:
    torch.compile(grouped, backend=buddy_backend(compiler()))(q, kg, vg)
except Exception as e:  # raised while compiling, wrapped by dynamo
    msg = [l for l in str(e).splitlines() if "key / value heads" in l]
    print("grouped heads:", msg[0].strip() if msg else str(e)[:200])
# CHECK: grouped heads: {{.*}}scaled_dot_product_attention: needs as many key / value heads as query heads

model = Qwen2ForCausalLM(
    Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
).eval()
c = compiler()
with torch.no_grad():
    (graph,) = c.importer(
        model,
        input_ids=torch.zeros((1, 8), dtype=torch.int64),
        use_cache=True,
        cache_implementation="static",
    )
(attn,) = [
    n
    for n in graph.body
    if isinstance(n, ScaledDotProductFlashAttentionForCpuOp)
]
heads = [
    graph.node_table[str(a)].tensor_meta["shape"][1] for a in attn.args[:3]
]
print(
    "prefill attention: mask",
    attn.kwargs.get("attn_mask") is not None,
    "heads q / k / v",
    heads,
)
# CHECK: prefill attention: mask True heads q / k / v [4, 4, 4]

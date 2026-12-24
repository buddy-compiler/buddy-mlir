# RUN: %PYTHON %s 2>&1 | FileCheck %s
#
# DynamoCompiler.importer traces a model with a StaticCache whose layers
# hold their positions (cumulative_length) as [1] tensors, as the runtimes
# pass them (MemRef<long long, 1>), whatever transformers made them
# (transformers 5.26 makes them scalars): the graph's position inputs are
# [1]. The examples' importers hand it caches as transformers built them.
# Arguments that only look like caches (an object with a `layers`
# attribute) are left alone.

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions as inductor_decomp
from transformers import Qwen2Config, Qwen2ForCausalLM, StaticCache

torch.manual_seed(0)
model = Qwen2ForCausalLM(
    Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
).eval()

with torch.no_grad():
    cache = StaticCache(config=model.config, max_cache_len=16)
    # allocates the layers (one token at position 0), as the examples do
    model(
        input_ids=torch.zeros((1, 1), dtype=torch.int64),
        past_key_values=cache,
        use_cache=True,
        cache_implementation="static",
    )
    compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=inductor_decomp,
    )
    (graph,) = compiler.importer(
        model,
        input_ids=torch.zeros((1, 1), dtype=torch.int64),
        use_cache=True,
        cache_position=torch.tensor([1]),
        past_key_values=cache,
        cache_implementation="static",
    )

int_inputs = [
    tuple(n.tensor_meta["shape"])
    for n in graph.inputs
    if "int" in str(n.tensor_meta["dtype"]).lower()
]
print("integer inputs:", int_inputs)
# input_ids, then each layer's position
# CHECK: integer inputs: [(1, 1), (1,), (1,)]
print(
    "layers' positions now:",
    [tuple(l.cumulative_length.shape) for l in cache.layers],
)
# CHECK-NEXT: layers' positions now: [(1,), (1,)]

# Not transformers caches: untouched, no error.
from types import SimpleNamespace  # noqa: E402

from buddy.compiler.hf_compat import cache_args_positions_as_1d  # noqa: E402

others = [
    SimpleNamespace(layers=12),
    SimpleNamespace(layers=None),
    torch.zeros(2),
]
cache_args_positions_as_1d(others, {"x": SimpleNamespace(layers=[1, 2])})
print("other arguments:", [o.layers for o in others[:2]])
# CHECK-NEXT: other arguments: [12, None]

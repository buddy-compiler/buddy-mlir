# RUN: %PYTHON %s 2>&1 | FileCheck %s
#
# import_model traces every graph at cache positions inside the KV cache it
# hands the model, whatever max_token_len is. (A trace past the cache does
# not necessarily fail -- it runs on fake tensors -- so the positions are
# recorded and checked.) Each layer's position in the cache
# (cumulative_length), a graph input, has the shape [1] that the runtime and
# the kernels pass, also with transformers 5.26, which made it a scalar. A
# tiny random Qwen2 model, no download.

import os
import re
import sys

# Import buddy/MLIR first to avoid LLVM option conflicts.
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph import GraphDriver
from buddy.compiler.graph.transform import simply_fuse

sys.path.insert(
    0, os.path.join(os.environ["BUDDY_SRC_ROOT"], "tools", "buddy-codegen")
)
import import_model  # noqa: E402
import torch  # noqa: E402
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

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

traces = []
importer = DynamoCompiler.importer


def recording_importer(self, model, *args, **kwargs):
    position = kwargs.get("cache_position")
    cache = kwargs.get("past_key_values")
    if position is not None:
        traces.append(
            (
                self._func_name,
                int(position.min()),
                int(position.max()),
                # max_cache_len before transformers 5.26
                getattr(cache, "max_cache_len", None) or cache.get_max_length(),
                {
                    tuple(layer.cumulative_length.shape)
                    for layer in cache.layers
                },
            )
        )
    return importer(self, model, *args, **kwargs)


DynamoCompiler.importer = recording_importer

MAX_TOKEN_LEN = 16
import_model.compile_graphs(model, {"shape": {"max_token_len": MAX_TOKEN_LEN}})
chunk_graphs = {}
for chunk in (8, MAX_TOKEN_LEN):
    chunk_graphs[chunk] = import_model.compile_chunk_graphs(
        model,
        {"shape": {"max_token_len": MAX_TOKEN_LEN}, "prefill_chunk": chunk},
    )

for func, lo, hi, cache_len, shapes in traces:
    where = "in range" if 0 <= lo <= hi < cache_len else "OUT OF RANGE"
    shape = "[1]" if shapes == {(1,)} else f"BAD {sorted(shapes)}"
    print(f"{func}: positions {lo}..{hi}, cache {cache_len}: {where}, {shape}")
# compile_graphs
# CHECK: forward_decode: positions 1..1, cache 16: in range, [1]
# compile_chunk_graphs, chunks of 8 and 16
# CHECK: forward_prefill: positions 0..7, cache 16: in range, [1]
# CHECK: forward_decode: positions 1..1, cache 16: in range, [1]
# CHECK: forward_prefill: positions 0..15, cache 16: in range, [1]
# CHECK: forward_decode: positions 1..1, cache 16: in range, [1]
# CHECK-NOT: OUT OF RANGE
# CHECK-NOT: BAD

# The generated forward functions take and return the layers' positions as
# memref<1xi64> (2 layers), never as rank-0 memrefs.
prefill, decode, _ = chunk_graphs[8]
for graph in (prefill[0], decode[0]):
    graph.fuse_ops([simply_fuse])
    driver = GraphDriver(graph)
    driver.subgraphs[0].lower_to_top_level_ir()
    main = str(driver.construct_main_graph(True))
    m = re.search(
        r"func\.func @(\w+)\((.*?)\)\s*->\s*\((.*?)\)\s*\{", main, re.S
    )
    name, args, results = m.groups()
    print(
        f"{name}: positions in {args.count('memref<1xi64>')}, "
        f"out {results.count('memref<1xi64>')}, "
        f"rank-0 {main.count('memref<i64>')}"
    )
# CHECK: forward_prefill: positions in 2, out 2, rank-0 0
# CHECK: forward_decode: positions in 2, out 2, rank-0 0

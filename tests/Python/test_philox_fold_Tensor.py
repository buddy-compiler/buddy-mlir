# REQUIRES: aten-_philox_key_fold_in.Tensor
# RUN: %PYTHON %s
"""Exact CPU key operations, scalar Philox and hash_tensor through Buddy JIT."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def _compile(call, expected_node):
    torch._dynamo.reset()
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    native = torch.compile(
        call,
        backend=TorchCompileBackend(compiler),
        fullgraph=True,
        dynamic=False,
    )

    def verify():
        assert len(compiler.imported_graphs) == 1
        assert any(
            type(node).__name__ == expected_node
            for node in compiler.imported_graphs[0].body
        )

    return native, verify


def _key(index, *, batched=False, empty=False):
    base = (9249939, (1 << 64) - 2)[index]
    seed = (0x18515002AC284296, (1 << 64) - 1)[index]
    data = [[seed, base], [seed ^ (1 << 52), (base + 7) % 2**64]]
    if empty:
        return torch.empty((0, 2), dtype=torch.uint64)
    return torch.tensor(data if batched else data[0], dtype=torch.uint64)


def main():
    def call(key, data):
        return torch.ops.aten._philox_key_fold_in.Tensor(key, data)

    for profile in ("plain", "batched", "empty"):
        native, verify = _compile(call, "PhiloxKeyFoldTensorOp")
        for index in range(2):
            key = _key(
                index, batched=profile == "batched", empty=profile == "empty"
            )
            data = torch.tensor([(1 << 64) - 1 - index], dtype=torch.uint64)
            actual = native(key, data)
            expected = call(key, data)
            assert actual.dtype == expected.dtype and torch.equal(
                actual, expected
            )
            assert not torch._C._is_alias_of(actual, key)
        verify()
    print("PHILOX_KEY_FOLD_PASS cases=6")


if __name__ == "__main__":
    main()

# RUN: %PYTHON %s

import json
import os
import sys
import tempfile
from pathlib import Path

from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph import GraphDriver
from buddy.compiler.graph.transform import eliminate_transpose, simply_fuse

sys.path.insert(
    0, os.path.join(os.environ["BUDDY_SRC_ROOT"], "tools", "buddy-codegen")
)
import gen_config  # noqa: E402
import gen_manifest  # noqa: E402
import gen_session  # noqa: E402
import import_model  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


class Linears(torch.nn.Module):
    def __init__(self):
        super().__init__()
        data = torch.arange(24 * 64, dtype=torch.int16).reshape(24, 64)
        # Negative zero, a negative subnormal, infinity and a NaN payload.
        data[0, :4] = torch.tensor([-32768, -32767, 0x7C00, 0x7E01])
        self.eligible = torch.nn.Parameter(data.view(torch.float16))
        self.shared = torch.nn.Parameter((data + 1).view(torch.float16))

    def forward(self, x, y):
        return x @ self.eligible, x @ self.shared, y @ self.shared


model = Linears().eval()
compiler = DynamoCompiler(func_name="prefill")
tokens = torch.ones((16, 24), dtype=torch.float16)
with torch.no_grad():
    (graph,) = compiler.importer(model, tokens, tokens.clone())

graph.fuse_ops([simply_fuse])
params = compiler.imported_params[graph]
try:
    import_model.prepare_prefill_weight_packing(graph, params, ["24x32"])
except ValueError as error:
    assert "no eligible frozen weights" in str(error)
else:
    raise AssertionError("unselected weights were packed")
plan = import_model.prepare_prefill_weight_packing(graph, params, ["24x64"])
assert list(plan.values()) == [(24, 64)]
(index,) = plan
assert torch.equal(
    params[index].view(torch.int16), model.eligible.view(torch.int16)
)
assert graph.params[index].tensor_meta["shape"] == (2, 3, 32, 8)
assert graph.params[1 - index].tensor_meta["shape"] == (24, 64)

driver = GraphDriver(graph)
driver.subgraphs[0].lower_to_top_level_ir()
prefill_ir = str(driver.subgraphs[0]._imported_module)
assert prefill_ir.count("linalg.unpack") == 1
assert "ime.prefill_packed_b" in prefill_ir
assert "2x3x32x8xf16" in str(driver.construct_main_graph(True))


def make_config(root, count, **extra):
    hf = {
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_hidden_layers": 1,
        "hidden_size": 24,
        "vocab_size": 64,
    }
    path = root / "config.json"
    path.write_text(json.dumps(hf))
    spec = {
        "variant": "f16",
        "model_family": "qwen3",
        "hf_model_path": "test/qwen3",
        "weights_override": {"total": count * 24 * 64},
        "ime_prefill_packing": [
            {"weight_shape": [24, 64], "packed_shape": [2, 3, 4, 8, 8]}
        ],
        "prefill_rvv_vlen_bits": 1024,
        **extra,
    }
    return gen_config.gen_config(spec, str(path))


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    default = make_config(root, 2)
    assert "offline_pack" not in default["compilation"]["prefill"]
    assert "decode_file" not in default["weights"][0]
    try:
        make_config(root, 2, ime_prefill_offline_pack=True, prefill_chunk=64)
    except ValueError as error:
        assert "requires full Prefill" in str(error)
    else:
        raise AssertionError("chunked Prefill should be rejected")

    config = make_config(root, 2, ime_prefill_offline_pack=True)
    assert config["weights"][0]["decode_file"] == "arg0-decode-plain.data"
    manifest = gen_manifest.gen_manifest(config)
    assert "file:arg0-f16.data" in manifest
    assert "file:arg0-decode-plain.data" in manifest
    session = gen_session.gen_impl(config)
    assert "params_.get()" in session
    assert "params_decode_.get()" in session
    prefill_config = config["compilation"]["prefill"]
    assert prefill_config["offline_pack"]
    assert prefill_config["ime_shapes"] == ["24x64"]
    prefill_config["offline_pack_params"] = [[index, 24, 64]]
    import_model.export_plain_weights_direct(
        params, config, directory, prefill_pack=plan
    )
    import_model.export_plain_weights_direct(
        params, config, directory, file_key="decode_file"
    )
    prefill = np.fromfile(root / "arg0-f16.data", dtype=np.uint16).reshape(
        2, -1
    )
    decode = np.fromfile(
        root / "arg0-decode-plain.data", dtype=np.uint16
    ).reshape(2, -1)
    np.testing.assert_array_equal(prefill[1 - index], decode[1 - index])
    np.testing.assert_array_equal(
        decode[index], model.eligible.detach().numpy().view(np.uint16).ravel()
    )
    original = decode[index].reshape(24, 64)
    for k in range(24):
        for n in range(64):
            packed = n // 32 * 24 * 32 + k // 8 * 32 * 8 + n % 32 * 8 + k % 8
            assert prefill[index, packed] == original[k, n]

    import_model.write_weights_manifest(config, directory)
    assert import_model.can_reuse_existing_weights(config, directory)
    assert not import_model.can_reuse_existing_weights(default, directory)
    fresh = make_config(root, 2, ime_prefill_offline_pack=True)
    assert not import_model.can_reuse_existing_weights(fresh, directory)
    prefill_config["offline_pack_params"] = [[1 - index, 24, 64]]
    assert not import_model.can_reuse_existing_weights(config, directory)


# Transposed nn.Linear weights become non-contiguous after eliminate_transpose.
class TransposedLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(24, 64, bias=False, dtype=torch.float16)
        raw = torch.arange(64 * 24, dtype=torch.int16).reshape(64, 24)
        self.proj.weight = torch.nn.Parameter(raw.view(torch.float16))

    def forward(self, x):
        return self.proj(x)


t_model = TransposedLinear().eval()
t_compiler = DynamoCompiler(func_name="prefill")
with torch.no_grad():
    (t_graph,) = t_compiler.importer(t_model, tokens)
t_graph.perform([eliminate_transpose])
t_graph.fuse_ops([simply_fuse])
t_params = t_compiler.imported_params[t_graph]
assert not t_params[0].is_contiguous()
t_plan = import_model.prepare_prefill_weight_packing(
    t_graph, t_params, ["24x64"]
)
assert t_plan == {0: (24, 64)}

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    t_config = make_config(
        root, 1, ime_prefill_offline_pack=True, decode_pack_vector_size=32
    )
    assert t_config["weights"][0]["decode_file"] == "arg0-decode.data"
    import_model.export_plain_weights_direct(
        t_params, t_config, directory, prefill_pack=t_plan
    )
    packed = np.fromfile(root / "arg0-f16.data", dtype=np.uint16)
    expected = (
        t_model.proj.weight.detach().t().contiguous().numpy().view(np.uint16)
    )
    np.testing.assert_array_equal(
        packed.reshape(2, 3, 32, 8).transpose(1, 3, 0, 2).reshape(24, 64),
        expected,
    )


# Config validation for ime_prefill_offline_pack.
opt = gen_config.derive_fp16_optimizations(
    {
        "ime_prefill_shapes": ["24x64"],
        "prefill_rvv_vlen_bits": 1024,
        "ime_prefill_offline_pack": True,
    },
    "f16",
)
assert opt["prefill"]["offline_pack"] is True

for bad_spec, variant in [
    (
        {
            "ime_prefill_offline_pack": 1,
            "ime_prefill_shapes": ["24x64"],
            "prefill_rvv_vlen_bits": 1024,
        },
        "f16",
    ),
    ({"ime_prefill_offline_pack": True}, "f16"),
    (
        {
            "ime_prefill_offline_pack": True,
            "ime_prefill_shapes": ["24x64"],
            "prefill_rvv_vlen_bits": 1024,
        },
        "f32",
    ),
]:
    try:
        gen_config.derive_fp16_optimizations(bad_spec, variant)
    except ValueError:
        pass
    else:
        raise AssertionError(f"expected ValueError for {bad_spec}, {variant}")

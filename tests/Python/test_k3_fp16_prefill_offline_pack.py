# RUN: %PYTHON %s

import json
import os
import sys
import tempfile
from pathlib import Path

from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph import GraphDriver
from buddy.compiler.graph.transform import eliminate_transpose, simply_fuse

SRC_ROOT = Path(os.environ["BUDDY_SRC_ROOT"])
sys.path.insert(0, str(SRC_ROOT / "tools" / "buddy-codegen"))
import gen_config  # noqa: E402
import gen_manifest  # noqa: E402
import gen_session  # noqa: E402
import import_model  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


def assert_raises(exc, fn, *args, match=None, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc as err:
        if match:
            assert match in str(err), f"{match!r} not in {err!r}"
    else:
        raise AssertionError(f"expected {exc.__name__}")


def pack_ref(raw_u16):
    return raw_u16.reshape(3, 8, 2, 32).transpose(2, 0, 3, 1).ravel()


def make_config(root, count, **extra):
    hf = root / "config.json"
    hf.write_text(
        json.dumps(
            {
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "num_hidden_layers": 1,
                "hidden_size": 24,
                "vocab_size": 64,
            }
        )
    )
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
    return gen_config.gen_config(spec, str(hf))


# 1. Single-use vs shared weights, special FP16 bit patterns, IR, export & reuse.
class Linears(torch.nn.Module):
    def __init__(self):
        super().__init__()
        data = torch.arange(24 * 64, dtype=torch.int16).reshape(24, 64)
        data[0, :4] = torch.tensor([-32768, -32767, 0x7C00, 0x7E01])
        self.eligible = torch.nn.Parameter(data.view(torch.float16))
        self.shared = torch.nn.Parameter((data + 1).view(torch.float16))

    def forward(self, x, y):
        return x @ self.eligible, x @ self.shared, y @ self.shared


tokens = torch.ones((16, 24), dtype=torch.float16)
model = Linears().eval()
compiler = DynamoCompiler(func_name="prefill")
with torch.no_grad():
    (graph,) = compiler.importer(model, tokens, tokens.clone())
graph.fuse_ops([simply_fuse])
params = compiler.imported_params[graph]

assert_raises(
    ValueError,
    import_model.prepare_prefill_weight_packing,
    graph,
    params,
    ["24x32"],
    match="no eligible frozen weights",
)
plan = import_model.prepare_prefill_weight_packing(graph, params, ["24x64"])
assert list(plan.values()) == [(24, 64)]
(idx,) = plan
assert graph.params[idx].tensor_meta["shape"] == (2, 3, 32, 8)
assert graph.params[1 - idx].tensor_meta["shape"] == (24, 64)

driver = GraphDriver(graph)
driver.subgraphs[0].lower_to_top_level_ir()
ir = str(driver.subgraphs[0]._imported_module)
assert ir.count("linalg.unpack") == 1 and "ime.prefill_packed_b" in ir
assert "2x3x32x8xf16" in str(driver.construct_main_graph(True))

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    default = make_config(root, 2)
    assert "offline_pack" not in default["compilation"]["prefill"]
    assert "decode_file" not in default["weights"][0]
    assert_raises(
        ValueError,
        make_config,
        root,
        2,
        ime_prefill_offline_pack=True,
        prefill_chunk=64,
        match="requires full Prefill",
    )

    cfg = make_config(root, 2, ime_prefill_offline_pack=True)
    assert cfg["weights"][0]["decode_file"] == "arg0-decode-plain.data"
    assert "file:arg0-decode-plain.data" in gen_manifest.gen_manifest(cfg)
    assert "params_decode_.get()" in gen_session.gen_impl(cfg)

    prefill_cfg = cfg["compilation"]["prefill"]
    prefill_cfg["offline_pack_params"] = [[idx, 24, 64]]
    import_model.export_plain_weights_direct(
        params, cfg, tmp, prefill_pack=plan
    )
    import_model.export_plain_weights_direct(
        params, cfg, tmp, file_key="decode_file"
    )
    pf = np.fromfile(root / "arg0-f16.data", dtype=np.uint16).reshape(2, -1)
    dc = np.fromfile(root / "arg0-decode-plain.data", dtype=np.uint16).reshape(
        2, -1
    )
    np.testing.assert_array_equal(pf[1 - idx], dc[1 - idx])
    np.testing.assert_array_equal(
        dc[idx], model.eligible.detach().numpy().view(np.uint16).ravel()
    )
    np.testing.assert_array_equal(pf[idx], pack_ref(dc[idx].reshape(24, 64)))

    import_model.write_weights_manifest(cfg, tmp)
    assert import_model.can_reuse_existing_weights(cfg, tmp)
    assert not import_model.can_reuse_existing_weights(default, tmp)
    prefill_cfg["offline_pack_params"] = [[1 - idx, 24, 64]]
    assert not import_model.can_reuse_existing_weights(cfg, tmp)


# 2. Non-contiguous transposed nn.Linear weights + packed Decode isolation.
proj = torch.nn.Linear(24, 64, bias=False, dtype=torch.float16).eval()
proj.weight = torch.nn.Parameter(
    torch.arange(64 * 24, dtype=torch.int16).reshape(64, 24).view(torch.float16)
)
t_compiler = DynamoCompiler(func_name="prefill")
with torch.no_grad():
    (t_graph,) = t_compiler.importer(proj, tokens)
t_graph.perform([eliminate_transpose])
t_graph.fuse_ops([simply_fuse])
t_params = t_compiler.imported_params[t_graph]
assert not t_params[0].is_contiguous()
t_plan = import_model.prepare_prefill_weight_packing(
    t_graph, t_params, ["24x64"]
)
assert t_plan == {0: (24, 64)}

with tempfile.TemporaryDirectory() as tmp:
    t_cfg = make_config(
        Path(tmp), 1, ime_prefill_offline_pack=True, decode_pack_vector_size=32
    )
    assert t_cfg["weights"][0]["decode_file"] == "arg0-decode.data"
    import_model.export_plain_weights_direct(
        t_params, t_cfg, tmp, prefill_pack=t_plan
    )
    packed = np.fromfile(Path(tmp) / "arg0-f16.data", dtype=np.uint16)
    raw = proj.weight.detach().t().contiguous().numpy().view(np.uint16)
    np.testing.assert_array_equal(packed, pack_ref(raw))


# 3. Config validation & official K3 FP16 specs enable offline packing.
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
    assert_raises(
        ValueError, gen_config.derive_fp16_optimizations, bad_spec, variant
    )

for rel in [
    "models/qwen3/specs/f16_k3_a100.json",
    "models/deepseek_r1/specs/f16_k3.json",
]:
    spec = json.loads((SRC_ROOT / rel).read_text())
    opt = gen_config.derive_fp16_optimizations(spec, spec["variant"])
    assert opt["prefill"]["offline_pack"] is True

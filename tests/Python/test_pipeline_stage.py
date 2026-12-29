# RUN: %PYTHON %s 2>&1 | FileCheck %s
# CHECK: Pipeline stage tests passed
#
# Exercise the actual importer and the generated signatures on a local
# sharded model. The test needs neither an MPI installation nor a download.

import copy
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import buddy.compiler.frontend  # noqa: F401 -- initialize MLIR before torch
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(
    0, os.path.join(os.environ["BUDDY_SRC_ROOT"], "tools", "buddy-codegen")
)
from gen_config import gen_config  # noqa: E402
from gen_manifest import gen_manifest  # noqa: E402
from import_pipeline_stage import export_stage, load_stage_lazy  # noqa: E402
from verify_pipeline_stage import verify_stage  # noqa: E402


def rejects(call, message):
    try:
        call()
    except ValueError as error:
        assert message in str(error), error
    else:
        raise AssertionError(f"accepted invalid input, expected {message}")


def run(root):
    torch.manual_seed(47)
    model = (
        Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=128,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=3,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=64,
                eos_token_id=2,
            )
        )
        .eval()
        .half()
    )
    model.save_pretrained(root, max_shard_size="64KB")
    assert (root / "model.safetensors.index.json").is_file()
    config = gen_config(
        {
            "hf_model_path": str(root),
            "model_family": "deepseek_r1",
            "variant": "f16",
            "max_token_len": 16,
            "weights_override": {
                "total": sum(p.numel() for p in model.parameters())
            },
        },
        str(root / "config.json"),
    )
    original = copy.deepcopy(config)
    whole = gen_manifest(config)
    assert "pp_stage_version" not in whole and "@kv0" in whole
    assert "rhal.buffer @decode_token   {" in whole
    assert "rhal.buffer @logits_decode  {" in whole
    ids = torch.tensor([[3, 4, 5]])
    with torch.no_grad():
        reference = model(input_ids=ids, use_cache=False).logits
        hidden = None
        for start in range(3):
            part, _, _ = load_stage_lazy(config, start, start + 1)
            args = (
                {"input_ids": ids} if start == 0 else {"inputs_embeds": hidden}
            )
            hidden = part(**args, use_cache=False).logits
        assert torch.equal(hidden, reference)

    for start in range(3):
        out = root / f"stage-{start}"
        export_stage(config, start, start + 1, out)
        assert config == original
        c = json.loads((out / "config.json").read_text())
        verify_stage(c, out, out / "config.inc")
        text = gen_manifest(c)
        assert 'pp_stage_version = "1"' in text
        assert 'pp_activation_width = "64"' in text
        assert ("vocab_uri" in text) == (start == 0)
        assert ("@prefill_tokens" in text) == (start == 0)
        assert ("@hidden_decode_in" in text) == (start != 0)
        assert ("@hidden_prefill_out" in text) == (start != 2)
        assert ("@logits_decode" in text) == (start == 2)
        assert "@kv0" not in text

    # The full loader must write the same stage-local parameter order.
    export_stage(config, 1, 2, root / "full", load_mode="full")
    name = config["weights"][0]["file"]
    assert (root / "full" / name).read_bytes() == (
        root / "stage-1" / name
    ).read_bytes()
    assert gen_manifest(config) == whole
    rejects(lambda: export_stage(config, 1, 1, out), "invalid layer interval")
    rejects(
        lambda: export_stage(dict(config, prefill_chunk=4), 0, 1, out),
        "plain FP16",
    )
    for key, value in (
        ("end_layer", 2),
        ("activation_width", 0),
        ("start_layer", True),
    ):
        bad = copy.deepcopy(c)
        bad["pipeline_stage"][key] = value
        rejects(lambda bad=bad: gen_manifest(bad), "stage")
    bad = copy.deepcopy(c)
    bad["shape"]["kv_layers"] += 2
    rejects(lambda: verify_stage(bad, out), "two KV")
    path = out / "forward_decode-f16.mlir"
    saved = path.read_text()
    path.write_text(
        saved.replace("@forward_decode(", "@forward_decode(%extra: i32, ")
    )
    rejects(lambda: verify_stage(c, out), "unexpected ABI operand")
    before, entry = saved.split("func.func @forward_decode(")
    assert "memref<1xi64>" in entry.split(" -> ", 1)[0]
    path.write_text(
        before
        + "func.func @forward_decode("
        + entry.replace("memref<1xi64>", "memref<i64>", 1)
    )
    rejects(lambda: verify_stage(c, out), "ABI differs")
    path.write_text(saved)
    (out / name).write_bytes(b"")
    rejects(lambda: verify_stage(c, out), "weight file length")


with (
    tempfile.TemporaryDirectory() as directory,
    patch.dict(os.environ, {"DEEPSEEKR1_MODEL_PATH": directory}),
):
    run(Path(directory))
print("Pipeline stage tests passed")

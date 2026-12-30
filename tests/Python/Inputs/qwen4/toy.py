"""Build a deterministic Qwen4 checkpoint for the graph and session tests."""

import json
import subprocess
import sys
from contextlib import chdir
from pathlib import Path

# Load the MLIR bindings before torch's LLVM-dependent imports.
from buddy.compiler.frontend import DynamoCompiler  # noqa: F401

# isort: split
import torch
from transformers import Qwen4MoeForCausalLM
from transformers.models.qwen4_moe.configuration_qwen4_moe import (
    Qwen4MoeTextConfig,
)

REPO = Path(__file__).resolve().parents[4]
CODEGEN = REPO / "tools/buddy-codegen"
MODEL = REPO / "models/qwen4_moe"
CTX = 128
VOCAB = 1024


def random_model():
    # The w4g32 fixture in test_qwen4_moe_import.py, with longer context.
    config = Qwen4MoeTextConfig(
        vocab_size=VOCAB,
        hidden_size=256,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_experts=128,
        num_experts_per_tok=8,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        hc_count=4,
        hc_lowrank=128,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=1000,
        ple_embed_dim=256,
        ple_layer_ids=[2],
        ple_conv_kernel_size=4,
        indexer_budget=CTX,
        indexer_compress_ratio=4,
        indexer_head_dim=32,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 0],
            "mrope_interleaved": True,
        },
        eos_token_id=7,
        bos_token_id=7,
        output_gate_type="sigmoid",
        mtp_num_hidden_layers=0,
        tie_word_embeddings=False,
        architectures=["Qwen4MoeForCausalLM"],
    )
    torch.manual_seed(0)
    model = Qwen4MoeForCausalLM(config).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "A_log" not in name:
                parameter.normal_(0, 0.05 if parameter.dim() > 1 else 0.1)
    return model


def make_checkpoint(checkpoint):
    if checkpoint.exists():
        for name in ("config.json", "model.safetensors", "tokenizer.json"):
            if not (checkpoint / name).is_file():
                raise ValueError(f"incomplete toy checkpoint: {checkpoint}")
        return
    random_model().save_pretrained(checkpoint)
    # The test consumes token IDs. A deterministic vocabulary exercises the
    # importer's vocabulary export without downloading a tokenizer.
    vocab = {f"token{i:04}": i for i in range(VOCAB)}
    (checkpoint / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": vocab}}) + "\n"
    )


def import_toy(work, name, verify_rows=None, *, emulate_ime=False):
    work.mkdir(parents=True, exist_ok=True)
    checkpoint = work / "checkpoint"
    make_checkpoint(checkpoint)
    output = work / name
    output.mkdir()
    spec = json.loads((MODEL / "specs/k3_w4g32.json").read_text())
    spec.update(hf_model_path="checkpoint", max_token_len=CTX, prefill_chunk=64)
    if verify_rows is not None:
        spec["verify_rows"] = verify_rows
    spec_path = work / f"{name}-spec.json"
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")

    def run(script, *args):
        subprocess.run([sys.executable, script, *args], cwd=work, check=True)

    # The common relative input path and unchanged checkpoint metadata keep
    # the reuse manifests comparable across imports in different directories.
    config = output / "config.json"
    run(
        CODEGEN / "gen_config.py",
        "--spec",
        spec_path,
        "--hf-config",
        checkpoint / "config.json",
        "-o",
        config,
    )
    if emulate_ime:
        sys.path.insert(0, str(CODEGEN))
        from import_model import import_model

        cfg = json.loads(config.read_text())
        with chdir(work):
            import_model(cfg, str(output), emulate_ime=True)
    else:
        run(
            CODEGEN / "import_model.py",
            "--config",
            config,
            "--output-dir",
            output,
        )
    run(
        MODEL / "codegen/gen_session.py",
        "--config",
        config,
        "--abi",
        output / "qwen4_abi.json",
        "--ngram",
        output / "qwen4_ngram.json",
        "--output-dir",
        output / "generated",
    )
    return output

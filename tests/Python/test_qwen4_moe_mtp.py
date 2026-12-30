# REQUIRES: transformers-qwen4
# RUN: %PYTHON %s 2>&1 | FileCheck %s

"""Check the traceable MTP step against the existing PyTorch draft reference."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(Path(__file__).resolve().parent / "Inputs/qwen4"),
    str(REPO / "tools/buddy-codegen"),
]

import toy  # noqa: E402

# isort: split
import torch  # noqa: E402
from mtp_reference import Mtp  # noqa: E402
from qwen4_moe import (  # noqa: E402
    Qwen4MtpKv,
    Qwen4MtpStep,
    Qwen4MtpWeights,
    load_mtp,
)
from safetensors.torch import save_file  # noqa: E402


def make_weights(config):
    weights = Qwen4MtpWeights(config).eval()
    for param in weights.parameters():
        param.normal_(0, 0.05)
    return {f"mtp.{key}": value for key, value in weights.state_dict().items()}


def run_draft_check(model, weights, stored):
    config = model.config
    reference = Mtp(config, stored.__getitem__)
    step = Qwen4MtpStep(weights, config, toy.CTX)
    kv = Qwen4MtpKv(step)
    ids = torch.randint(0, config.vocab_size, (11,))
    stream = torch.randn(len(ids), config.hc_count * config.hidden_size)
    embeds = model.model.embed_tokens.weight
    head = model.lm_head
    tokens = len(ids) - 1
    positions = torch.arange(tokens)
    visible = torch.ones(tokens, tokens, dtype=torch.bool).tril()
    ref_stream, ref_mixed, ref_kv = reference.step(
        stream[:-1], embeds[ids[1:]], positions, [], visible
    )
    logits = head(ref_mixed)
    ref_ids = reference.drafts(ids, stream, embeds, head.weight, steps=2)
    next_embeds = embeds[ref_ids[:, 0]]
    _, ref_next, _ = reference.step(
        ref_stream, next_embeds, positions + 1, [ref_kv], visible
    )
    next_logits = head(ref_next)

    past = step.initial_state()
    max_diff = 0.0
    for t in range(tokens):
        pos = positions[t : t + 1]
        current = embeds[ids[t + 1 : t + 2]]
        our_stream, mixed, key, value = step(
            current, stream[t : t + 1], pos, *past
        )
        actual = head(mixed)
        argmax = actual.argmax(-1)
        assert argmax.item() == ref_ids[t, 0]
        max_diff = max(max_diff, (actual[0] - logits[t]).abs().max().item())

        _, next_mixed, _, _ = step(
            embeds[argmax], our_stream, pos + 1, key, value
        )
        actual_next = head(next_mixed)
        assert actual_next.argmax(-1).item() == ref_ids[t, 1]
        max_diff = max(
            max_diff, (actual_next[0] - next_logits[t]).abs().max().item()
        )

        recomputed = kv(current, stream[t : t + 1], pos, *past)
        torch.testing.assert_close(recomputed[0], key, rtol=0, atol=0)
        torch.testing.assert_close(recomputed[1], value, rtol=0, atol=0)
        past = key, value
    for got, want in zip(past, ref_kv, strict=True):
        torch.testing.assert_close(
            got[:, :, :tokens], want, atol=1e-5, rtol=1e-5
        )
    batched = kv(embeds[ids[1:]], stream[:-1], positions, *step.initial_state())
    for got, want in zip(batched, past, strict=True):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
    assert max_diff <= 1e-3, max_diff
    print(f"MTP draft logits max absolute difference: {max_diff:.8g}")
    print(
        "The two draft IDs and both KV caches agree with the PyTorch reference"
    )


with torch.no_grad(), TemporaryDirectory() as directory:
    model = toy.random_model()
    weights = make_weights(model.config)
    checkpoint = Path(directory) / "model.safetensors"
    save_file(weights, checkpoint)
    run_draft_check(model, load_mtp(directory, model.config), weights)
    missing = "mtp.fc_hidden.weight"
    save_file({k: v for k, v in weights.items() if k != missing}, checkpoint)
    try:
        load_mtp(directory, model.config)
    except ValueError as error:
        assert missing in str(error)
    else:
        raise AssertionError("missing MTP tensor was accepted")
    print("A missing MTP tensor is rejected")

# CHECK: MTP draft logits max absolute difference:
# CHECK: The two draft IDs and both KV caches agree with the PyTorch reference
# CHECK: A missing MTP tensor is rejected

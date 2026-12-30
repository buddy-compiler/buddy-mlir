# REQUIRES: transformers-qwen4
# RUN: %PYTHON %s 2>&1 | FileCheck %s
#
# Qwen4-MoE (tools/buddy-codegen/qwen4_moe.py) on tiny random models (no
# download):
# - Qwen4Step, the traceable step with explicit states, computes HF's
#   logits for a prompt prefilled in padded chunks then decoded token by
#   token, when the context fits the sparse attention's budget (and not
#   when it does not: the indexer then drops positions);
# - its n-gram hash (ngram_ids, which the runtime repeats) is HF's;
# - variant w4g32 in import_model.py: k3_w4 rewrites the gated delta rule,
#   the attention over the KV cache and the MoE blocks (the routers stay
#   f32 even when they are as wide as a tile, beside the shared expert),
#   the weights have the sizes gen_config.py computed, and the arguments and
#   results of the exported functions are those of qwen4_abi.json.

import contextlib
import io
import json
import os
import sys
import tempfile
from collections import Counter

# Import buddy/MLIR first to avoid LLVM option conflicts.
from buddy.compiler.frontend import DynamoCompiler  # noqa: F401

sys.path.insert(
    0, os.path.join(os.environ["BUDDY_SRC_ROOT"], "tools", "buddy-codegen")
)
import gen_config  # noqa: E402
import import_model  # noqa: E402
import qwen4_moe  # noqa: E402
import torch  # noqa: E402
from buddy.compiler.moe import use_buddy_moe_experts  # noqa: E402
from transformers import Qwen4MoeForCausalLM  # noqa: E402
from transformers.models.qwen4_moe.configuration_qwen4_moe import (  # noqa: E402
    Qwen4MoeTextConfig,
)


def config(**kw):
    base = {
        "vocab_size": 300,
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "hc_count": 4,
        "hc_lowrank": 16,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 1000,
        "ple_embed_dim": 64,
        "ple_layer_ids": [2],
        "ple_conv_kernel_size": 4,
        "indexer_budget": 32,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 16,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 0],
            "mrope_interleaved": True,
        },
        "eos_token_id": 7,
        "bos_token_id": 7,
        "output_gate_type": "sigmoid",
        "mtp_num_hidden_layers": 0,
        "tie_word_embeddings": False,
        "architectures": ["Qwen4MoeForCausalLM"],
    }
    base.update(kw)
    return Qwen4MoeTextConfig(**base)


def random_model(tc, seed=0, scale=0.3):
    torch.manual_seed(seed)
    model = Qwen4MoeForCausalLM(tc).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "A_log" not in name:
                p.normal_(0, scale if p.dim() > 1 else 0.1)
    return model


# ── Qwen4Step against HF ─────────────────────────────────────────────────
torch.manual_seed(0)
ids = torch.randint(0, 300, (1, 27))
ids[0, 5] = ids[0, 6] = 7  # end of text inside: the n-grams restart
prompt, chunk, ctx = 19, 8, 32


def step_logits(model):
    """The logits of the prompt's last token, then of each next one."""
    step = qwen4_moe.Qwen4Step(model, ctx)
    tables = qwen4_moe.ngram_tables(model)
    layer = next(m for m in model.model.layers if m.ple is not None)
    table = layer.ple.ple_embedding.ngram_embedding.weight
    rows = torch.from_numpy(qwen4_moe.ngram_ids(ids[0].tolist(), tables))

    def ngram(lo, n, width):
        out = torch.zeros(1, width, table.shape[1] * rows.shape[1])
        out[0, :n] = table[rows[lo : lo + n]].flatten(-2)
        return out

    state, out, pos = step.initial_state(), [], 0
    with torch.no_grad():
        while pos < prompt:
            n = min(chunk, prompt - pos)
            tokens = torch.zeros(1, chunk, dtype=torch.int64)
            tokens[0, :n] = ids[0, pos : pos + n]
            res = step(
                tokens,
                torch.arange(pos, pos + chunk).clamp_max(ctx - 1),
                ngram(pos, n, chunk),
                torch.tensor([n]),
                *state,
            )
            state, pos = list(res[1:]), pos + n
        out.append(res[0][0, 0])
        for t in range(prompt, ids.shape[1]):
            res = step(
                ids[:, t : t + 1],
                torch.tensor([t]),
                ngram(t, 1, 1),
                torch.tensor([1]),
                *state,
            )
            state = list(res[1:])
            out.append(res[0][0, 0])
    return torch.stack(out)


for budget in (32, 16):
    tc = config(indexer_budget=budget)
    tc._attn_implementation = "eager"
    model = random_model(tc)
    with torch.no_grad():
        want = model(input_ids=ids).logits[0, prompt - 1 :]
    use_buddy_moe_experts(model)
    if budget < ctx:
        tc.indexer_budget = ctx  # Qwen4Step refuses a context over the budget
    err = (step_logits(model) - want).abs().max().item()
    print(
        f"budget {budget}, context {ids.shape[1]}: Qwen4Step = HF: {err < 1e-4}"
    )
# CHECK: budget 32, context 27: Qwen4Step = HF: True
# CHECK-NEXT: budget 16, context 27: Qwen4Step = HF: False

# ── the n-gram hash ──────────────────────────────────────────────────────
model = random_model(config())
layer = next(m for m in model.model.layers if m.ple is not None)
with torch.no_grad():
    want = layer.ple.ple_embedding(ids, None)
rows = torch.from_numpy(
    qwen4_moe.ngram_ids(ids[0].tolist(), qwen4_moe.ngram_tables(model))
)
got = layer.ple.ple_embedding.ngram_embedding.weight[rows].flatten(-2)
print("ngram_ids = HF:", torch.equal(got, want[0]))
# CHECK: ngram_ids = HF: True

# ── w4g32 ────────────────────────────────────────────────────────────────
# Linear N % 128 == 0, K % 32 == 0; 128 experts: the router [256, 128] is
# as wide as a tile, and shares its input with the shared expert's gate and
# up projections.
tc = config(
    vocab_size=1024,
    hidden_size=256,
    num_hidden_layers=4,
    num_attention_heads=4,
    head_dim=128,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    num_experts=128,
    num_experts_per_tok=8,
    moe_intermediate_size=128,
    shared_expert_intermediate_size=128,
    hc_lowrank=128,
    ple_embed_dim=256,
    indexer_budget=64,
    indexer_head_dim=32,
)
model = random_model(tc, scale=0.05)
use_buddy_moe_experts(model)
work = tempfile.mkdtemp()
hf_path = os.path.join(work, "config.json")
with open(hf_path, "w") as f:
    json.dump(tc.to_dict(), f)
spec = {
    "hf_model_path": "test/qwen4-moe-tiny",
    "model_family": "qwen4_moe",
    "variant": "w4g32",
    "max_token_len": 64,
    "prefill_chunk": 32,
    "num_threads": 4,
}
cfg = gen_config.gen_config(spec, hf_path)
print("architecture:", cfg["architecture"])
print("n-gram table:", cfg["extra_constants"][0]["file"])
# CHECK: architecture: Qwen4MoeForCausalLM
# CHECK-NEXT: n-gram table: ngram-q8.data

prefill, decode, _, verify = import_model.compile_qwen4_graphs(model, cfg)
import_model.apply_pre_transforms(prefill[0], decode[0])
import_model.apply_k3_w4(prefill[0], decode[0], cfg, work)
for name, graph in (("prefill", prefill[0]), ("decode", decode[0])):
    calls = Counter(
        "_".join(n.call_func_name.split("_")[:2])
        for n in graph.body
        if type(n).__name__ == "CallExternalOp"
    )
    ops = Counter(type(n).__name__ for n in graph.body)
    print(
        f"{name}: gdr {calls['k3_gdr']}, attn {calls['k3_attn']}, "
        f"moe {calls['k3_moe']}, GatedDeltaRuleOp "
        f"{ops['GatedDeltaRuleOp']}, CacheAttentionOp "
        f"{ops['CacheAttentionOp']}, MoEExpertsOp {ops['MoEExpertsOp']}"
    )
# CHECK: prefill: gdr 3, attn 1, moe 4, GatedDeltaRuleOp 0, CacheAttentionOp 0, MoEExpertsOp 0
# CHECK-NEXT: decode: gdr 3, attn 1, moe 4, GatedDeltaRuleOp 0, CacheAttentionOp 0, MoEExpertsOp 0

buckets = import_model.extract_k3_weights(prefill[0], cfg)
print(
    "weights as gen_config computed:",
    {k: len(v) for k, v in buckets.items()}
    == {w["tag"]: w["num_elements"] for w in cfg["weights"]},
)
# CHECK: weights as gen_config computed: True

# The spec's matrix-engine options (models/qwen4_moe/specs): "prefill_ime"
# and "moe_ime" (the MoE blocks of both graphs on the IME, their experts in
# the IME layout only); the weights still have the computed sizes.
ime_cfg = gen_config.gen_config(
    {**spec, "prefill_chunk": 64, "prefill_ime": True, "moe_ime": True}, hf_path
)
ime_prefill, ime_decode, _, ime_verify = import_model.compile_qwen4_graphs(
    model, ime_cfg
)
assert ime_verify is None
import_model.apply_pre_transforms(ime_prefill[0], ime_decode[0])
import_model.apply_k3_w4(ime_prefill[0], ime_decode[0], ime_cfg, work)
ime_moe = sorted(
    {
        n.call_func_name.endswith("_ime") or "_ime_" in n.call_func_name
        for g in (ime_prefill[0], ime_decode[0])
        for n in g.body
        if type(n).__name__ == "CallExternalOp"
        and n.call_func_name.startswith("k3_moe")
    }
)
ime_buckets = import_model.extract_k3_weights(ime_prefill[0], ime_cfg)
print(
    "ime: MoE kernels on the IME:",
    ime_moe,
    "weights as gen_config computed:",
    {k: len(v) for k, v in ime_buckets.items()}
    == {w["tag"]: w["num_elements"] for w in ime_cfg["weights"]},
)
# CHECK: ime: MoE kernels on the IME: [True] weights as gen_config computed: True

import_model.apply_fusion(prefill[0], decode[0], chunked_prefill=True)
driver_prefill, driver_decode, driver_verify = import_model.create_drivers(
    prefill[0], decode[0]
)
assert verify is None and driver_verify is None
import_model.export_mlir(driver_prefill, driver_decode, cfg, work)
import_model.write_qwen4_abi(prefill[0], decode[0], model, cfg, work)
with open(os.path.join(work, "qwen4_abi.json")) as f:
    abi = json.load(f)
states = len(abi["states"])
for fn in ("forward_prefill", "forward_decode"):
    inputs = abi[fn]["inputs"]
    print(
        f"{fn}: {states} states in and out:",
        sorted(r for r in inputs if isinstance(r, int)) == list(range(states))
        and sorted(abi[fn]["results"]) == list(range(-1, states)),
        sorted(r for r in inputs if isinstance(r, str)),
    )
# CHECK: forward_prefill: 9 states in and out: True ['cache_position', 'input_ids', 'n_valid', 'ngram']
# CHECK-NEXT: forward_decode: 9 states in and out: True ['cache_position', 'input_ids', 'n_valid', 'ngram']

# The reuse of earlier files in the build directory. The weight manifest
# records the options that move bytes at the same sizes: "moe_ime" packs
# the experts in the IME layout instead of the RVV one.
pi_cfg = {**ime_cfg, "moe_ime": False}
print(
    "manifest sees moe_ime:",
    import_model.weights_manifest_payload(pi_cfg, work)
    != import_model.weights_manifest_payload(ime_cfg, work),
)
# CHECK: manifest sees moe_ime: True

# The n-gram table is kept only with reuse on and from the same checkpoint
# files (path, sizes, modification times).
ckpt = tempfile.mkdtemp()
with open(os.path.join(ckpt, "model.safetensors"), "wb") as f:
    f.write(b"A")
ng_cfg = {**cfg, "hf_model_path": ckpt}
ng_dir = tempfile.mkdtemp()


def ngram_reused(reuse, c=ng_cfg):
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        import_model.export_qwen4_ngram(model, c, ng_dir, reuse=reuse)
    return "Reusing the n-gram table" in buf.getvalue()


first = ngram_reused(True)
again = ngram_reused(True)
off = ngram_reused(False)
manifest_before = import_model.weights_manifest_payload(ng_cfg, ng_dir)
with open(os.path.join(ckpt, "model.safetensors"), "wb") as f:
    f.write(b"BB")
changed = ngram_reused(True)
other = ngram_reused(True, {**cfg, "hf_model_path": tempfile.mkdtemp()})
print(
    "n-gram reused: first",
    first,
    "again",
    again,
    "reuse off",
    off,
    "checkpoint changed",
    changed,
    "other checkpoint",
    other,
)
# CHECK: n-gram reused: first False again True reuse off False checkpoint changed False other checkpoint False

# So is the weight manifest: the weights of a checkpoint updated in place
# are not reused either.
print(
    "manifest sees the checkpoint updated in place:",
    import_model.weights_manifest_payload(ng_cfg, ng_dir) != manifest_before,
)
# CHECK: manifest sees the checkpoint updated in place: True

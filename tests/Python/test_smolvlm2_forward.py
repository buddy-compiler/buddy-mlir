# RUN: %PYTHON %s
"""Compare one cached image-text decode step with a full forward pass."""

import os
import sys
from pathlib import Path

import torch

root = Path(os.environ["BUDDY_SRC_ROOT"]) / "models" / "smolvlm2"
sys.path.insert(0, str(root / "codegen"))
from import_smolvlm2 import Decode, Text, Vision  # noqa: E402

torch.manual_seed(909)
cfg = {
    "scale_factor": 2,
    "vision_config": {"image_size": 8, "patch_size": 2, "num_hidden_layers": 0},
    "text_config": {
        "num_hidden_layers": 2,
        "hidden_size": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "rope_theta": 10000,
        "rms_norm_eps": 1e-5,
    },
}
prefix = "model.vision_model."
patch = prefix + "embeddings.patch_embedding."
weights = {
    patch + "weight": torch.randn(4, 3, 2, 2),
    patch + "bias": torch.randn(4),
    prefix + "embeddings.position_embedding.weight": torch.zeros(16, 4),
    prefix + "post_layernorm.weight": torch.ones(4),
    prefix + "post_layernorm.bias": torch.zeros(4),
    "model.connector.modality_projection.proj.weight": torch.randn(4, 16),
    "model.text_model.embed_tokens.weight": torch.randn(16, 4),
    "model.text_model.norm.weight": torch.ones(4),
    "lm_head.weight": torch.randn(16, 4),
}
for i in range(2):
    layer = f"model.text_model.layers.{i}."
    weights[layer + "input_layernorm.weight"] = torch.ones(4)
    weights[layer + "post_attention_layernorm.weight"] = torch.ones(4)
    for name, shape in {
        "self_attn.q_proj": (4, 4),
        "self_attn.k_proj": (2, 4),
        "self_attn.v_proj": (2, 4),
        "self_attn.o_proj": (4, 4),
        "mlp.up_proj": (8, 4),
        "mlp.gate_proj": (8, 4),
        "mlp.down_proj": (4, 8),
    }.items():
        weights[layer + name + ".weight"] = torch.randn(shape) * 0.25

features = Vision(weights, cfg)(torch.randn(1, 1, 3, 8, 8))
text = Text(weights, cfg, {"max_seq_len": 11})

# Five prefix tokens, four image tokens and one prompt token precede decode.
ids = torch.arange(7).view(1, 7)
logits, keys, values = text(ids, features, torch.tensor([9]))
token = logits.argmax(-1)
position = torch.tensor([10])
step, k, v = Decode(text)(token, position, keys, values, torch.zeros(1, 11))
ids[0, -1] = token[0]
full, ref_k, ref_v = text(ids, features, position)
torch.testing.assert_close(step, full)
torch.testing.assert_close(k, ref_k[:, -1:])
torch.testing.assert_close(v, ref_v.view(2, 11, 2)[:, -1])

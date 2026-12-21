#!/usr/bin/env python3
# ===- kv_abi.py - Exported KV dimensions for PaddleOCR-VL -----------===//
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ===----------------------------------------------------------------------===//
#

"""The exported graph and the runner must agree on all static dimensions."""

MODEL_FIELDS = (
    "num_hidden_layers",
    "num_key_value_heads",
    "head_dim",
    "hidden_size",
    "vocab_size",
)
ABI_FIELDS = MODEL_FIELDS + (
    "max_seq_len",
    "max_cache_len",
    "params_size",
    "params_f32_size",
    "num_image_patches",
    "patch_size",
)


def kv_abi(spec, model_config=None):
    if (
        spec.get("precision") != "f16"
        or spec.get("last_token_only") is not True
    ):
        raise ValueError("KV graphs require f16 and last-token logits")
    dims = {}
    for name in ABI_FIELDS:
        value = spec.get(name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"Expected a positive integer for {name}")
        if model_config is not None and name in MODEL_FIELDS:
            actual = getattr(model_config, name, None)
            if value != actual:
                raise ValueError(
                    f"{name}: spec declares {value}, model has {actual}"
                )
        dims[name] = value
    if dims["max_seq_len"] >= dims["max_cache_len"]:
        raise ValueError("max_cache_len must exceed max_seq_len")
    return dims

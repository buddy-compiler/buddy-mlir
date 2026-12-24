# ===- hf_compat.py ------------------------------------------------------------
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
# ===---------------------------------------------------------------------------
#
# Compatibility with HF transformers versions for the model importers.
#
# ===---------------------------------------------------------------------------

import contextlib

import torch


def cache_positions_as_1d(cache):
    """Make each layer's position of a StaticCache (cumulative_length) a [1]
    tensor, as before transformers 5.26, which made it a scalar. It is an
    input and an output of the graphs traced with the cache, which the
    runtime and the kernels pass as memref<1xi64>. Call it once the cache's
    layers are allocated; later updates keep the shape. Returns the cache."""
    layers = getattr(cache, "layers", None)
    if not isinstance(layers, (list, tuple)):
        return cache
    for layer in layers:
        n = getattr(layer, "cumulative_length", None)
        if isinstance(n, torch.Tensor) and n.dim() == 0:
            layer.cumulative_length = n.reshape(1)
    return cache


def _cache_class():
    """transformers' Cache base class, or None without transformers (an
    optional dependency of the frontend)."""
    try:
        from transformers.cache_utils import Cache
    except ImportError:
        return None
    return Cache


def cache_args_positions_as_1d(args, kwargs):
    """cache_positions_as_1d on every transformers cache among the arguments
    of a traced call: a StaticCache, and the self- and cross-attention caches
    of an EncoderDecoderCache. Other arguments are left alone."""
    cache_class = _cache_class()
    if cache_class is None:
        return
    for value in list(args) + list(kwargs.values()):
        if not isinstance(value, cache_class):
            continue
        for cache in (
            value,
            getattr(value, "self_attention_cache", None),
            getattr(value, "cross_attention_cache", None),
        ):
            if isinstance(cache, cache_class):
                cache_positions_as_1d(cache)


@contextlib.contextmanager
def explicit_causal_masks():
    """While tracing: transformers builds the causal attention masks instead
    of relying on SDPA's is_causal (with no mask, also on its enable_gqa
    instead of repeating the key / value heads), which transformers 5.26
    does under torch.compile from torch 2.14 on. The traced graphs then have
    the attention operands of earlier versions, which Buddy's attention
    lowering and fusions take: an explicit mask and as many key / value
    heads as query heads. Does nothing without transformers."""
    try:
        from transformers import masking_utils
    except ImportError:
        yield
        return
    skip = getattr(masking_utils, "_ignore_causal_mask_sdpa", None)
    if skip is None:
        yield
        return
    masking_utils._ignore_causal_mask_sdpa = lambda *args, **kwargs: False
    try:
        yield
    finally:
        masking_utils._ignore_causal_mask_sdpa = skip

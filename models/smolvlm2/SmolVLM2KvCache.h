//===- SmolVLM2KvCache.h - MLIR results and KV cache updates ===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_MODELS_SMOLVLM2_KVCACHE_H
#define BUDDY_MODELS_SMOLVLM2_KVCACHE_H

#include "buddy/Core/Container.h"
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace buddy::runtime::smolvlm2 {

// Multi-result C wrappers return logits, keys and values in order.
template <typename T> struct StepResult {
  MemRef<T, 2> logits;
  MemRef<T, 2> keys;
  MemRef<T, 2> values;
  StepResult(size_t vocab, size_t layers, size_t width, size_t positions)
      : logits(std::vector<size_t>{1, vocab}, false, 0),
        keys(std::vector<size_t>{layers * width, positions}, false, 0),
        values(std::vector<size_t>{layers * positions, width}, false, 0) {}
};

// Keep per-request state outside the result descriptor written by MLIR.
// Only the last mask column always denotes the token currently being decoded.
template <typename T> class KvCache {
  const size_t layers, width;
  size_t valid, capacity;

  MemRef<T, 2> attentionMask() const {
    MemRef<T, 2> result(std::vector<size_t>{1, capacity}, T(0));
    if (valid < capacity)
      std::fill(result.getData() + valid, result.getData() + capacity - 1,
                T(-65504));
    return result;
  }

public:
  StepResult<T> prefill;
  MemRef<T, 2> mask;
  KvCache(size_t vocab, size_t layers, size_t width, size_t valid,
          size_t capacity)
      : layers(layers), width(width), valid(valid), capacity(capacity),
        prefill(vocab, layers, width, capacity), mask(attentionMask()) {}

  size_t position() const { return valid; }
  bool full() const { return valid == capacity; }

  // Keys are channel-major and values are layer-major. Their time strides
  // change independently when promoting a full short cache.
  void grow(size_t to) {
    if (!full() || to <= capacity)
      throw std::logic_error("Invalid SmolVLM2 cache growth");
    MemRef<T, 2> keys(std::vector<size_t>{layers * width, to}, T(0));
    MemRef<T, 2> values(std::vector<size_t>{layers * to, width}, T(0));
    for (size_t i = 0; i < layers * width; ++i)
      std::copy_n(prefill.keys.getData() + i * capacity, valid,
                  keys.getData() + i * to);
    for (size_t i = 0; i < layers; ++i)
      std::copy_n(prefill.values.getData() + i * capacity * width,
                  valid * width, values.getData() + i * to * width);
    prefill.keys = std::move(keys);
    prefill.values = std::move(values);
    capacity = to;
    mask = attentionMask();
  }

  void append(StepResult<T> &step) {
    if (full())
      throw std::logic_error("SmolVLM2 cache is full");
    for (size_t i = 0; i < layers * width; ++i)
      prefill.keys.getData()[i * capacity + valid] = step.keys.getData()[i];
    for (size_t i = 0; i < layers; ++i)
      std::copy_n(step.values.getData() + i * width, width,
                  prefill.values.getData() + (i * capacity + valid) * width);
    mask.getData()[valid++] = T(0);
  }
};

} // namespace buddy::runtime::smolvlm2

#endif // BUDDY_MODELS_SMOLVLM2_KVCACHE_H

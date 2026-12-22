//===- PaddleOCRKvCacheABI.h -------------------------------------===//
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

#ifndef BUDDY_MODELS_PADDLEOCR_KV_CACHE_ABI_H
#define BUDDY_MODELS_PADDLEOCR_KV_CACHE_ABI_H

#include "buddy/Core/Container.h"
#include <array>
#include <limits>
#include <stdexcept>

namespace buddy::runtime::paddleocr {

// The C wrapper writes complete result descriptors. Check them before using
// the manifest dimensions for flat indexing or memcpy, including at decode.
template <typename T, size_t Rank>
void requireDense(MemRef<T, Rank> &ref, std::array<size_t, Rank> expected) {
  size_t stride = 1;
  for (size_t i = Rank; i-- > 0;) {
    if (!expected[i] ||
        expected[i] > std::numeric_limits<intptr_t>::max() / stride ||
        ref.getSizes()[i] != static_cast<intptr_t>(expected[i]) ||
        ref.getStrides()[i] != static_cast<intptr_t>(stride))
      throw std::runtime_error(
          "PaddleOCRRunner: unexpected KV result shape or stride");
    stride *= expected[i];
  }
  if (!ref.getData())
    throw std::runtime_error("PaddleOCRRunner: null KV result");
}

struct KvForwardResult {
  MemRef<_Float16, 3> logits;
  MemRef<_Float16, 4> k;
  MemRef<_Float16, 4> v;

  void validate(size_t vocab, size_t layers, size_t heads, size_t tokens,
                size_t dim) {
    requireDense(logits, {1, 1, vocab});
    requireDense(k, {layers, heads, tokens, dim});
    requireDense(v, {layers, heads, tokens, dim});
  }
};

using PrefillKvF16Fn = void (*)(KvForwardResult *, MemRef<_Float16, 1> *,
                                MemRef<float, 1> *, MemRef<int64_t, 2> *,
                                MemRef<_Float16, 4> *, MemRef<int64_t, 2> *,
                                MemRef<int64_t, 3> *);

using DecodeKvF16Fn = void (*)(KvForwardResult *, MemRef<_Float16, 1> *,
                               MemRef<float, 1> *, MemRef<int64_t, 2> *,
                               MemRef<int64_t, 3> *, MemRef<_Float16, 4> *,
                               MemRef<_Float16, 4> *, MemRef<_Float16, 4> *);

} // namespace buddy::runtime::paddleocr
#endif

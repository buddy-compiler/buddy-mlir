//===- KVCacheManager.h - KV cache management, RVV RoPE, paging & eviction ===//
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
//
// Model-agnostic KV cache management utilities for transformer inference:
//   1. Scalar and RISC-V RVV 1.0 / Zvfh vectorized f16 <-> f32 conversion and
//      in-place RoPE delta adjustment (`discardKVCache`, `adjustKeyCacheRope`).
//   2. `PagedKVCache<T>`: on-demand fixed-page dynamic KV allocator supporting
//      prefix/speculative rollback truncation without upfront max_ctx waste.
//   3. `SinkWindowTracker`: zero-memmove Attention Sink + circular ring window
//      logical-to-physical slot mapper for unbounded streaming contexts.
//   4. `HeavyHitterEvictor`: H2O / SnapKV cumulative attention-score evictor
//      preserving sink tokens, heavy hitters, and the recent local window.
//   5. `PrefixCacheIndex`: token-sequence longest-common-prefix (LCP) index
//      with LRU byte-budget eviction for multi-turn KV/state reuse.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_RUNTIME_LLM_KVCACHEMANAGER_H
#define BUDDY_RUNTIME_LLM_KVCACHEMANAGER_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace buddy {
namespace kvcache {

namespace detail {

// ── Half-float (IEEE 754 binary16) <-> float conversion ────────────────────

inline float halfToFloat(uint16_t h) {
  uint32_t sign = (h >> 15) & 1;
  uint32_t exp = (h >> 10) & 0x1F;
  uint32_t mant = h & 0x3FF;

  uint32_t f;
  if (exp == 0) {
    if (mant == 0) {
      f = sign << 31;
    } else {
      exp = 127 - 14;
      while ((mant & 0x400) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FF;
      f = (sign << 31) | (exp << 23) | (mant << 13);
    }
  } else if (exp == 0x1F) {
    f = (sign << 31) | 0x7F800000u | (mant << 13);
  } else {
    f = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
  }

  float result;
  std::memcpy(&result, &f, sizeof(float));
  return result;
}

inline uint16_t floatToHalf(float val) {
  uint32_t f;
  std::memcpy(&f, &val, sizeof(float));

  uint32_t sign = (f >> 16) & 0x8000;
  int32_t exp = ((f >> 23) & 0xFF) - 127 + 15;
  uint32_t mant = f & 0x7FFFFF;

  if (exp <= 0) {
    if (exp < -10)
      return static_cast<uint16_t>(sign);
    mant = (mant | 0x800000) >> (1 - exp);
    return static_cast<uint16_t>(sign | (mant >> 13));
  }
  if (exp == 0xFF - 112) {
    if (mant)
      return static_cast<uint16_t>(sign | 0x7C00 | (mant >> 13));
    return static_cast<uint16_t>(sign | 0x7C00);
  }
  if (exp > 30) {
    return static_cast<uint16_t>(sign | 0x7C00);
  }
  return static_cast<uint16_t>(sign | (exp << 10) | (mant >> 13));
}

template <typename T> inline float toFloat(T val) {
  return static_cast<float>(val);
}

template <> inline float toFloat<uint16_t>(uint16_t val) {
  return halfToFloat(val);
}

template <typename T> inline T fromFloat(float val) {
  return static_cast<T>(val);
}

template <> inline uint16_t fromFloat<uint16_t>(float val) {
  return floatToHalf(val);
}

/// Bulk f16 (uint16_t) -> f32 conversion with RVV Zvfh acceleration.
inline void halfToFloatSlice(const uint16_t *src, float *dst, size_t count) {
  size_t i = 0;
#if defined(__riscv_vector) && defined(__riscv_zvfh)
  while (i < count) {
    size_t vl = __riscv_vsetvl_e16m1(count - i);
    vfloat16m1_t vh =
        __riscv_vle16_v_f16m1(reinterpret_cast<const _Float16 *>(src + i), vl);
    vfloat32m2_t vf = __riscv_vfwcvt_f_f_v_f32m2(vh, vl);
    __riscv_vse32_v_f32m2(dst + i, vf, vl);
    i += vl;
  }
#else
  for (; i < count; ++i)
    dst[i] = halfToFloat(src[i]);
#endif
}

/// Bulk f32 -> f16 (uint16_t) conversion with RVV Zvfh acceleration.
inline void floatToHalfSlice(const float *src, uint16_t *dst, size_t count) {
  size_t i = 0;
#if defined(__riscv_vector) && defined(__riscv_zvfh)
  while (i < count) {
    size_t vl = __riscv_vsetvl_e16m1(count - i);
    vfloat32m2_t vf = __riscv_vle32_v_f32m2(src + i, vl);
    vfloat16m1_t vh = __riscv_vfncvt_f_f_w_f16m1(vf, vl);
    __riscv_vse16_v_f16m1(reinterpret_cast<_Float16 *>(dst + i), vh, vl);
    i += vl;
  }
#else
  for (; i < count; ++i)
    dst[i] = floatToHalf(src[i]);
#endif
}

/// Rotate one key token vector [lo | hi] of length 2 * halfSize in place.
template <typename T>
inline void rotateKeyToken(T *tokenPtr, int halfSize, const float *cosValues,
                           const float *sinValues) {
  for (int i = 0; i < halfSize; ++i) {
    const float val1 = toFloat(tokenPtr[i]);
    const float val2 = toFloat(tokenPtr[i + halfSize]);
    tokenPtr[i] = fromFloat<T>(val1 * cosValues[i] - val2 * sinValues[i]);
    tokenPtr[i + halfSize] =
        fromFloat<T>(val1 * sinValues[i] + val2 * cosValues[i]);
  }
}

#if defined(__riscv_vector)
template <>
inline void rotateKeyToken<float>(float *tokenPtr, int halfSize,
                                  const float *cosValues,
                                  const float *sinValues) {
  size_t i = 0;
  const size_t n = static_cast<size_t>(halfSize);
  while (i < n) {
    size_t vl = __riscv_vsetvl_e32m2(n - i);
    vfloat32m2_t v1 = __riscv_vle32_v_f32m2(tokenPtr + i, vl);
    vfloat32m2_t v2 = __riscv_vle32_v_f32m2(tokenPtr + halfSize + i, vl);
    vfloat32m2_t vc = __riscv_vle32_v_f32m2(cosValues + i, vl);
    vfloat32m2_t vs = __riscv_vle32_v_f32m2(sinValues + i, vl);
    vfloat32m2_t out1 = __riscv_vfnmsac_vv_f32m2(
        __riscv_vfmul_vv_f32m2(v1, vc, vl), v2, vs, vl);
    vfloat32m2_t out2 =
        __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(v1, vs, vl), v2, vc, vl);
    __riscv_vse32_v_f32m2(tokenPtr + i, out1, vl);
    __riscv_vse32_v_f32m2(tokenPtr + halfSize + i, out2, vl);
    i += vl;
  }
}
#endif

#if defined(__riscv_vector) && defined(__riscv_zvfh)
template <>
inline void rotateKeyToken<uint16_t>(uint16_t *tokenPtr, int halfSize,
                                     const float *cosValues,
                                     const float *sinValues) {
  size_t i = 0;
  const size_t n = static_cast<size_t>(halfSize);
  auto *lo = reinterpret_cast<_Float16 *>(tokenPtr);
  auto *hi = reinterpret_cast<_Float16 *>(tokenPtr + halfSize);
  while (i < n) {
    size_t vl = __riscv_vsetvl_e16m1(n - i);
    vfloat32m2_t v1 =
        __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(lo + i, vl), vl);
    vfloat32m2_t v2 =
        __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(hi + i, vl), vl);
    vfloat32m2_t vc = __riscv_vle32_v_f32m2(cosValues + i, vl);
    vfloat32m2_t vs = __riscv_vle32_v_f32m2(sinValues + i, vl);
    vfloat32m2_t out1 = __riscv_vfnmsac_vv_f32m2(
        __riscv_vfmul_vv_f32m2(v1, vc, vl), v2, vs, vl);
    vfloat32m2_t out2 =
        __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(v1, vs, vl), v2, vc, vl);
    __riscv_vse16_v_f16m1(lo + i, __riscv_vfncvt_f_f_w_f16m1(out1, vl), vl);
    __riscv_vse16_v_f16m1(hi + i, __riscv_vfncvt_f_f_w_f16m1(out2, vl), vl);
    i += vl;
  }
}
#endif

/// Apply a precomputed rotary delta (cosValues, sinValues) to key caches.
///
/// Key caches are at even indices in kvBuffers (0, 2, 4, ...).
/// Converts elements to float (using RVV / Zvfh when available), applies the
/// rotary transform, and writes back.
template <typename T>
inline void applyRotaryDeltaToSlice(T *kvBuffers[], int numLayers, int headNum,
                                    int maxTokenLen, int hiddenSize,
                                    int startToken, int tokenCount,
                                    const std::vector<float> &cosValues,
                                    const std::vector<float> &sinValues) {
  if (tokenCount <= 0)
    return;

  const size_t headStride = static_cast<size_t>(maxTokenLen) * hiddenSize;
  const int halfSize = hiddenSize / 2;

  for (int idx = 0; idx < numLayers; idx += 2) {
    T *base = kvBuffers[idx];
    for (int h = 0; h < headNum; ++h) {
      T *headBase = base + static_cast<size_t>(h) * headStride;
      for (int t = 0; t < tokenCount; ++t) {
        T *tokenPtr =
            headBase + static_cast<size_t>(startToken + t) * hiddenSize;
        rotateKeyToken(tokenPtr, halfSize, cosValues.data(), sinValues.data());
      }
    }
  }
}

} // namespace detail

/// Public bulk IEEE 754 binary16 <-> float32 slice conversion helpers.
inline void convertHalfToFloat(const uint16_t *src, float *dst, size_t count) {
  detail::halfToFloatSlice(src, dst, count);
}

inline void convertFloatToHalf(const float *src, uint16_t *dst, size_t count) {
  detail::floatToHalfSlice(src, dst, count);
}

/// Precompute inverse RoPE frequencies.
///
/// inverseFreqs[i] = 1 / (theta ^ (2i / hiddenSize))
/// for i in [0, hiddenSize/2).
inline std::vector<float> buildInverseRopeFreqs(float theta, int hiddenSize) {
  const int half = hiddenSize / 2;
  std::vector<float> inverseFreqs(half);
  for (int i = 0; i < half; ++i) {
    const float exponent =
        (2.0f * static_cast<float>(i)) / static_cast<float>(hiddenSize);
    inverseFreqs[i] = 1.0f / static_cast<float>(std::pow(theta, exponent));
  }
  return inverseFreqs;
}

/// Discard tokens from KV cache to maintain fixed window size.
///
/// Keeps the first `keepTokenNum` tokens intact, discards `discardLen` tokens
/// after them, and moves the remaining tail tokens forward. Stale tail regions
/// are zeroed to prevent garbage reads.
template <typename T>
inline void discardKVCache(T *kvBuffers[], int numLayers, int headNum,
                           int maxTokenLen, int hiddenSize, int keepTokenNum,
                           int discardLen, int currentTokenCount) {
  currentTokenCount = std::clamp(currentTokenCount, 0, maxTokenLen);

  if (discardLen <= 0 || keepTokenNum < 0 ||
      keepTokenNum >= currentTokenCount) {
    std::cerr << "[Error] discardKVCache: invalid parameters.\n";
    return;
  }

  const int srcStartIndex = keepTokenNum + discardLen;
  if (srcStartIndex >= currentTokenCount) {
    std::cerr << "[Error] discardKVCache: srcStartIndex (" << srcStartIndex
              << ") >= currentTokenCount (" << currentTokenCount
              << "). Invalid discard length.\n";
    return;
  }

  const int validTailTokens = currentTokenCount - srcStartIndex;
  const size_t stride = static_cast<size_t>(maxTokenLen) * hiddenSize;

  for (int k = 0; k < numLayers; ++k) {
    T *base = kvBuffers[k];
    for (int h = 0; h < headNum; ++h) {
      T *headBase = base + static_cast<size_t>(h) * stride;

      T *dstPtr = headBase + static_cast<size_t>(keepTokenNum) * hiddenSize;
      T *srcPtr = headBase + static_cast<size_t>(srcStartIndex) * hiddenSize;

      const size_t bytesToMove =
          static_cast<size_t>(validTailTokens) * hiddenSize * sizeof(T);
      std::memmove(dstPtr, srcPtr, bytesToMove);

      T *clearPtr = dstPtr + static_cast<size_t>(validTailTokens) * hiddenSize;
      const int clearTokens = maxTokenLen - (keepTokenNum + validTailTokens);
      if (clearTokens > 0) {
        std::memset(clearPtr, 0,
                    static_cast<size_t>(clearTokens) * hiddenSize * sizeof(T));
      }
    }
  }
}

/// Adjust RoPE for cached keys after token discard.
///
/// IMPORTANT: Must be called AFTER discardKVCache(), not before.
template <typename T>
inline void adjustKeyCacheRope(T *kvBuffers[], int numLayers, int headNum,
                               int maxTokenLen, int hiddenSize,
                               int keepTokenNum, int discardLen,
                               int currentTokenCount,
                               const std::vector<float> &inverseFreqs) {
  if (discardLen <= 0)
    return;
  const int srcStartIndex = keepTokenNum + discardLen;
  if (srcStartIndex >= currentTokenCount)
    return;

  const int tokenCount = currentTokenCount - srcStartIndex;
  const int halfSize = hiddenSize / 2;

  std::vector<float> cosValues(halfSize);
  std::vector<float> sinValues(halfSize);
  const float delta = -static_cast<float>(discardLen);
  for (int i = 0; i < halfSize; ++i) {
    const float angle = inverseFreqs[i] * delta;
    cosValues[i] = std::cos(angle);
    sinValues[i] = std::sin(angle);
  }

  detail::applyRotaryDeltaToSlice(kvBuffers, numLayers, headNum, maxTokenLen,
                                  hiddenSize, keepTokenNum, tokenCount,
                                  cosValues, sinValues);
}

// ── 1. PagedKVCache<T>: On-Demand Dynamic Chunked KV Allocator ─────────────
//
// Allocates fixed-size token pages (default 256 tokens/page) lazily as the
// sequence grows, avoiding upfront max_context memory waste on edge devices.
// Layout per page: [kvHeads, pageSize, headDim] for both K and V.

template <typename T> class PagedKVCache {
public:
  struct Page {
    std::vector<T> k;
    std::vector<T> v;
  };

  PagedKVCache(int kvHeads, int headDim, int pageSize = 256)
      : kvHeads_(kvHeads), headDim_(headDim), pageSize_(pageSize) {}

  int kvHeads() const { return kvHeads_; }
  int headDim() const { return headDim_; }
  int pageSize() const { return pageSize_; }
  int length() const { return length_; }
  size_t numPages() const { return pages_.size(); }

  size_t allocatedBytes() const {
    const size_t perPage =
        static_cast<size_t>(kvHeads_) * pageSize_ * headDim_ * sizeof(T) * 2;
    return pages_.size() * perPage;
  }

  /// Ensure storage exists for logical token index `pos`.
  void ensureCapacity(int tokenCount) {
    if (tokenCount <= 0)
      return;
    const size_t needed =
        static_cast<size_t>((tokenCount + pageSize_ - 1) / pageSize_);
    const size_t elems = static_cast<size_t>(kvHeads_) * pageSize_ * headDim_;
    while (pages_.size() < needed) {
      auto page = std::make_unique<Page>();
      page->k.assign(elems, T{});
      page->v.assign(elems, T{});
      pages_.push_back(std::move(page));
    }
  }

  /// Write one token's K and V across all `kvHeads` at logical position `pos`.
  /// `kRow` / `vRow` layout: [kvHeads, headDim].
  void writeToken(int pos, const T *kRow, const T *vRow) {
    ensureCapacity(pos + 1);
    const size_t pIdx = static_cast<size_t>(pos / pageSize_);
    const size_t offset = static_cast<size_t>(pos % pageSize_);
    const size_t headStride = static_cast<size_t>(pageSize_) * headDim_;
    auto &page = *pages_[pIdx];
    for (int h = 0; h < kvHeads_; ++h) {
      std::memcpy(page.k.data() + static_cast<size_t>(h) * headStride +
                      offset * headDim_,
                  kRow + static_cast<size_t>(h) * headDim_,
                  static_cast<size_t>(headDim_) * sizeof(T));
      std::memcpy(page.v.data() + static_cast<size_t>(h) * headStride +
                      offset * headDim_,
                  vRow + static_cast<size_t>(h) * headDim_,
                  static_cast<size_t>(headDim_) * sizeof(T));
    }
    if (pos + 1 > length_)
      length_ = pos + 1;
  }

  const T *keyPtr(int head, int pos) const {
    const size_t pIdx = static_cast<size_t>(pos / pageSize_);
    const size_t offset = static_cast<size_t>(pos % pageSize_);
    const size_t headStride = static_cast<size_t>(pageSize_) * headDim_;
    return pages_[pIdx]->k.data() + static_cast<size_t>(head) * headStride +
           offset * headDim_;
  }

  const T *valuePtr(int head, int pos) const {
    const size_t pIdx = static_cast<size_t>(pos / pageSize_);
    const size_t offset = static_cast<size_t>(pos % pageSize_);
    const size_t headStride = static_cast<size_t>(pageSize_) * headDim_;
    return pages_[pIdx]->v.data() + static_cast<size_t>(head) * headStride +
           offset * headDim_;
  }

  T *mutableKeyPtr(int head, int pos) {
    return const_cast<T *>(keyPtr(head, pos));
  }

  T *mutableValuePtr(int head, int pos) {
    return const_cast<T *>(valuePtr(head, pos));
  }

  /// Truncate logical length (e.g. speculative decode rollback or prefix reset)
  /// and release any completely unused trailing pages.
  void truncate(int newLength) {
    length_ = std::max(0, std::min(newLength, length_));
    const size_t keepPages =
        length_ == 0
            ? 0
            : static_cast<size_t>((length_ + pageSize_ - 1) / pageSize_);
    if (pages_.size() > keepPages)
      pages_.resize(keepPages);
  }

  void clear() {
    length_ = 0;
    pages_.clear();
  }

private:
  int kvHeads_;
  int headDim_;
  int pageSize_;
  int length_ = 0;
  std::vector<std::unique_ptr<Page>> pages_;
};

// ── 2. SinkWindowTracker: Zero-Memmove Attention Sink + Ring Window ────────
//
// Pins physical slots [0 .. sinkTokens) permanently and maps subsequent tokens
// into a circular ring [sinkTokens .. capacity), avoiding O(N) memmove overhead
// while supporting unbounded streaming generation.

class SinkWindowTracker {
public:
  SinkWindowTracker(int capacity, int sinkTokens)
      : capacity_(capacity), sinkTokens_(std::clamp(sinkTokens, 0, capacity)),
        ringSize_(capacity - std::clamp(sinkTokens, 0, capacity)) {}

  int capacity() const { return capacity_; }
  int sinkTokens() const { return sinkTokens_; }
  int activeCount() const { return std::min(totalSeen_, capacity_); }
  int totalSeen() const { return totalSeen_; }

  /// Allocate the physical slot for the next incoming token and return it.
  int pushNext() {
    int physSlot;
    if (totalSeen_ < capacity_) {
      physSlot = totalSeen_;
    } else if (ringSize_ > 0) {
      physSlot = sinkTokens_ + ((totalSeen_ - sinkTokens_) % ringSize_);
    } else {
      physSlot = capacity_ - 1;
    }
    ++totalSeen_;
    return physSlot;
  }

  /// Map logical chronological index `logicalIdx` in [0 .. activeCount())
  /// to its physical slot in [0 .. capacity()).
  int logicalToPhysical(int logicalIdx) const {
    if (logicalIdx < sinkTokens_ || totalSeen_ <= capacity_ || ringSize_ <= 0)
      return logicalIdx;
    const int ringStart = (totalSeen_ - sinkTokens_) % ringSize_;
    return sinkTokens_ + ((ringStart + (logicalIdx - sinkTokens_)) % ringSize_);
  }

  /// Original absolute stream position of logical index `logicalIdx`.
  int logicalToStreamPosition(int logicalIdx) const {
    if (logicalIdx < sinkTokens_ || totalSeen_ <= capacity_)
      return logicalIdx;
    return (totalSeen_ - capacity_) + logicalIdx;
  }

  void reset() { totalSeen_ = 0; }

private:
  int capacity_;
  int sinkTokens_;
  int ringSize_;
  int totalSeen_ = 0;
};

// ── 3. HeavyHitterEvictor: H2O / SnapKV Attention-Score Sparse Evictor ─────
//
// Tracks cumulative (or exponentially decayed) attention importance per active
// KV slot. When active slots exceed `budget`, protects [0 .. sinkTokens) and
// the most recent `recentWindow` slots, evicting the lowest-importance middle
// tokens to bound long-context decode attention cost to O(budget).

class HeavyHitterEvictor {
public:
  HeavyHitterEvictor(int budget, int sinkTokens, int recentWindow,
                     float decay = 1.0f)
      : budget_(budget), sinkTokens_(sinkTokens), recentWindow_(recentWindow),
        decay_(decay) {}

  void onTokenAdded(int streamPos) {
    if (decay_ < 1.0f) {
      for (float &s : scores_)
        s *= decay_;
    }
    scores_.push_back(0.0f);
    streamPositions_.push_back(streamPos);
  }

  /// Accumulate attention weights for currently active slots.
  void updateScores(const float *attnWeights, size_t count) {
    const size_t n = std::min(count, scores_.size());
    for (size_t i = 0; i < n; ++i)
      scores_[i] += attnWeights[i];
  }

  int activeCount() const { return static_cast<int>(scores_.size()); }
  const std::vector<int> &streamPositions() const { return streamPositions_; }
  const std::vector<float> &scores() const { return scores_; }

  /// If activeCount() > budget, select slots to evict and compact internal
  /// metadata. Returns sorted physical slot indices that were evicted so the
  /// caller can compact its KV buffers in lock-step.
  std::vector<int> selectAndCompactEvictions() {
    std::vector<int> evicted;
    const int n = activeCount();
    if (n <= budget_)
      return evicted;

    const int evictCount = n - budget_;
    const int recentStart = std::max(sinkTokens_, n - recentWindow_);

    std::vector<int> candidates;
    candidates.reserve(
        static_cast<size_t>(std::max(0, recentStart - sinkTokens_)));
    for (int i = sinkTokens_; i < recentStart; ++i)
      candidates.push_back(i);

    const int take = std::min(evictCount, static_cast<int>(candidates.size()));
    std::stable_sort(candidates.begin(), candidates.end(), [&](int a, int b) {
      if (scores_[a] != scores_[b])
        return scores_[a] < scores_[b];
      return a < b;
    });

    evicted.assign(candidates.begin(), candidates.begin() + take);
    std::sort(evicted.begin(), evicted.end());

    // Compact metadata arrays removing evicted slots in order.
    std::vector<float> nextScores;
    std::vector<int> nextPos;
    nextScores.reserve(static_cast<size_t>(n - take));
    nextPos.reserve(static_cast<size_t>(n - take));
    size_t eIdx = 0;
    for (int i = 0; i < n; ++i) {
      if (eIdx < evicted.size() && evicted[eIdx] == i) {
        ++eIdx;
        continue;
      }
      nextScores.push_back(scores_[i]);
      nextPos.push_back(streamPositions_[i]);
    }
    scores_.swap(nextScores);
    streamPositions_.swap(nextPos);
    return evicted;
  }

  void clear() {
    scores_.clear();
    streamPositions_.clear();
  }

private:
  int budget_;
  int sinkTokens_;
  int recentWindow_;
  float decay_;
  std::vector<float> scores_;
  std::vector<int> streamPositions_;
};

// ── 4. PrefixCacheIndex: Longest-Common-Prefix Token Index with LRU Budget ─
//
// Maps cached token prefixes to opaque state handles (e.g. KV slice or hybrid
// GDN+KV checkpoint IDs). Supports O(entries * LCP) lookup, exact-match
// backup-by-1 so the final prompt token always computes logits, and LRU
// eviction under a strict byte budget.

class PrefixCacheIndex {
public:
  struct Match {
    uint64_t handle = 0;
    size_t matchedTokens = 0;
    bool hit() const { return handle != 0 && matchedTokens > 0; }
  };

  explicit PrefixCacheIndex(size_t maxBytes) : maxBytes_(maxBytes) {}

  size_t usedBytes() const { return usedBytes_; }
  size_t size() const { return entries_.size(); }

  /// Insert or refresh a prefix entry. Returns handles evicted to satisfy
  /// `maxBytes_` so the caller can release associated KV/state buffers.
  std::vector<uint64_t> insert(uint64_t handle, std::vector<int64_t> tokens,
                               size_t bytes) {
    std::vector<uint64_t> evicted;
    if (handle == 0 || tokens.empty() || bytes > maxBytes_)
      return evicted;

    remove(handle);
    while (!entries_.empty() && usedBytes_ + bytes > maxBytes_) {
      auto oldest = std::min_element(
          entries_.begin(), entries_.end(),
          [](const Entry &a, const Entry &b) { return a.lastUse < b.lastUse; });
      evicted.push_back(oldest->handle);
      usedBytes_ -= oldest->bytes;
      entries_.erase(oldest);
    }

    entries_.push_back({handle, std::move(tokens), bytes, ++clock_});
    usedBytes_ += bytes;
    return evicted;
  }

  /// Find the entry with the longest common prefix for `prompt`.
  /// When `requireFullPrefix` is true (required for non-invertible recurrent
  /// states such as Gated DeltaNet checkpoints), an entry matches only if its
  /// entire stored token sequence is a prefix of `prompt`.
  /// When `reserveLastToken` is true, caps `matchedTokens` at `prompt.size()-1`
  /// so at least one prompt token is still processed to produce next-token
  /// logits.
  Match findLongestPrefix(const std::vector<int64_t> &prompt,
                          bool requireFullPrefix = false,
                          bool reserveLastToken = true) {
    Match best;
    if (prompt.empty())
      return best;
    const size_t maxMatch = reserveLastToken && prompt.size() > 1
                                ? prompt.size() - 1
                                : prompt.size();
    Entry *bestEntry = nullptr;
    for (auto &e : entries_) {
      const size_t lim = std::min(e.tokens.size(), maxMatch);
      size_t lcp = 0;
      while (lcp < lim && e.tokens[lcp] == prompt[lcp])
        ++lcp;
      if (requireFullPrefix && lcp < e.tokens.size())
        continue;
      if (lcp > best.matchedTokens) {
        best.handle = e.handle;
        best.matchedTokens = lcp;
        bestEntry = &e;
      }
    }
    if (bestEntry)
      bestEntry->lastUse = ++clock_;
    return best;
  }

  bool remove(uint64_t handle) {
    auto it =
        std::find_if(entries_.begin(), entries_.end(),
                     [handle](const Entry &e) { return e.handle == handle; });
    if (it == entries_.end())
      return false;
    usedBytes_ -= it->bytes;
    entries_.erase(it);
    return true;
  }

  void clear() {
    entries_.clear();
    usedBytes_ = 0;
  }

private:
  struct Entry {
    uint64_t handle;
    std::vector<int64_t> tokens;
    size_t bytes;
    uint64_t lastUse;
  };

  size_t maxBytes_;
  size_t usedBytes_ = 0;
  uint64_t clock_ = 0;
  std::vector<Entry> entries_;
};

} // namespace kvcache
} // namespace buddy

#endif // BUDDY_RUNTIME_LLM_KVCACHEMANAGER_H

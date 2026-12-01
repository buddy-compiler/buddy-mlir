//===- Sampler.h ----------------------------------------------------------===//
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
// Token sampler for LLM inference.
//
// Supports greedy (argmax), temperature scaling, top-K (O(V) partial
// selection via std::nth_element), top-P (nucleus), min-P pre-pruning,
// repetition penalty, RISC-V RVV 1.0 acceleration, and optional logit-mask
// constrained decoding (e.g., RFC 8259 JSON grammar via JsonGrammar.h).
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_RUNTIME_LLM_SAMPLER_H
#define BUDDY_RUNTIME_LLM_SAMPLER_H

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace buddy {

struct SamplerConfig {
  float temperature = 0.0f;   // 0.0 = greedy (argmax)
  int topK = 0;               // 0 = disabled
  float topP = 1.0f;          // 1.0 = disabled
  float minP = 0.0f;          // 0.0 = disabled
  float repeatPenalty = 1.0f; // 1.0 = disabled
  int repeatLastN = 64;       // window size for repeat penalty
  uint64_t seed = 0;          // 0 = use random device
};

class Sampler {
public:
  explicit Sampler(SamplerConfig config) : config_(config) {
    if (config_.seed != 0) {
      rng_.seed(config_.seed);
    } else {
      std::random_device rd;
      rng_.seed(rd());
    }
  }

  /// Use an explicitly selected seed, including zero. The one-argument
  /// constructor retains its historical zero-means-random behavior.
  Sampler(SamplerConfig config, uint64_t explicitSeed)
      : config_(config), rng_(explicitSeed) {
    config_.seed = explicitSeed;
  }

  /// Select next token from a logits array of the given vocabSize.
  /// recentTokens provides a window of recently generated token IDs
  /// used for repetition penalty.
  int sample(const float *logits, size_t vocabSize,
             const std::vector<int> &recentTokens) {
    assert(logits && "logits pointer must not be null");
    assert(vocabSize > 0 && "vocabSize must be positive");

    const bool applyPenalty =
        config_.repeatPenalty != 1.0f && !recentTokens.empty();

    // Fast greedy path when logits do not need mutation.
    if (config_.temperature == 0.0f && !applyPenalty) {
      return greedySample(logits, vocabSize);
    }

    // Copy logits for in-place mutation.
    std::vector<float> work(logits, logits + vocabSize);

    // Step 1: Repetition penalty.
    if (applyPenalty) {
      applyRepeatPenalty(work, recentTokens);
    }

    // Greedy path after penalties have been applied.
    if (config_.temperature == 0.0f) {
      return greedySample(work.data(), vocabSize);
    }

    // Step 2: Temperature scaling.
    applyTemperature(work);

    // Step 3-5: Filtering (min-P, top-K, top-P) + softmax + sampling.
    return filteredSample(work);
  }

  /// Constrained decoding overload: masks disallowed tokens (where
  /// `allowedMask[i] == 0`) to -infinity before greedy or filtered sampling.
  /// If `allowedMask` is empty or masks out every token, falls back to
  /// unconstrained sampling to avoid NaN probabilities.
  int sample(const float *logits, size_t vocabSize,
             const std::vector<int> &recentTokens,
             const std::vector<uint8_t> &allowedMask) {
    assert(logits && "logits pointer must not be null");
    assert(vocabSize > 0 && "vocabSize must be positive");

    if (allowedMask.empty()) {
      return sample(logits, vocabSize, recentTokens);
    }
    assert(allowedMask.size() >= vocabSize &&
           "allowedMask must cover vocabSize");

    bool anyAllowed = false;
    for (size_t i = 0; i < vocabSize; ++i) {
      if (allowedMask[i]) {
        anyAllowed = true;
        break;
      }
    }
    if (!anyAllowed) {
      return sample(logits, vocabSize, recentTokens);
    }

    std::vector<float> work(logits, logits + vocabSize);
    const bool applyPenalty =
        config_.repeatPenalty != 1.0f && !recentTokens.empty();
    if (applyPenalty) {
      applyRepeatPenalty(work, recentTokens);
    }

    const float negInf = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < vocabSize; ++i) {
      if (!allowedMask[i]) {
        work[i] = negInf;
      }
    }

    if (config_.temperature == 0.0f) {
      return greedySample(work.data(), vocabSize);
    }

    applyTemperature(work);
    return filteredSample(work);
  }

  const SamplerConfig &config() const { return config_; }

private:
  SamplerConfig config_;
  std::mt19937 rng_;

  /// Index of the largest logit: the first one if several are equal, and 0
  /// if logits[0] is NaN (a NaN never compares greater). This is the index
  /// std::max_element returns.
  int greedySample(const float *logits, size_t vocabSize) {
    if (vocabSize == 0)
      return 0;

#if defined(__riscv_vector)
    if (std::isnan(logits[0]))
      return 0;

    const size_t vlmax = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t vmax = __riscv_vfmv_v_f_f32m4(logits[0], vlmax);
    size_t i = 0;
    while (i < vocabSize) {
      const size_t vl = __riscv_vsetvl_e32m4(vocabSize - i);
      vfloat32m4_t v = __riscv_vle32_v_f32m4(logits + i, vl);
      vmax = __riscv_vfmax_vv_f32m4_tu(vmax, vmax, v, vl);
      i += vl;
    }
    vfloat32m1_t vscalar = __riscv_vfmv_s_f_f32m1(logits[0], 1);
    vscalar = __riscv_vfredmax_vs_f32m4_f32m1(vmax, vscalar, vlmax);
    const float best = __riscv_vfmv_f_s_f32m1_f32(vscalar);

    i = 0;
    while (i < vocabSize) {
      const size_t vl = __riscv_vsetvl_e32m4(vocabSize - i);
      vfloat32m4_t v = __riscv_vle32_v_f32m4(logits + i, vl);
      vbool8_t eq = __riscv_vmfeq_vf_f32m4_b8(v, best, vl);
      const long first = __riscv_vfirst_m_b8(eq, vl);
      if (first >= 0)
        return static_cast<int>(i + static_cast<size_t>(first));
      i += vl;
    }
    return 0;
#else
    constexpr size_t kLanes = 64;

    // The maximum.
    float lane[kLanes];
    std::fill(lane, lane + kLanes, logits[0]);
    size_t i = 0;
    for (; i + kLanes <= vocabSize; i += kLanes)
      for (size_t j = 0; j < kLanes; ++j)
        lane[j] = logits[i + j] > lane[j] ? logits[i + j] : lane[j];
    float best = lane[0];
    for (size_t j = 1; j < kLanes; ++j)
      best = lane[j] > best ? lane[j] : best;
    for (; i < vocabSize; ++i)
      best = logits[i] > best ? logits[i] : best;

    // Its first index: skip the blocks of kLanes logits that do not hold it.
    i = 0;
    for (; i + kLanes <= vocabSize; i += kLanes) {
      bool found = false;
      for (size_t j = 0; j < kLanes; ++j)
        found |= logits[i + j] == best;
      if (found)
        for (size_t j = 0; j < kLanes; ++j)
          if (logits[i + j] == best)
            return static_cast<int>(i + j);
    }
    for (; i < vocabSize; ++i)
      if (logits[i] == best)
        return static_cast<int>(i);
    return 0;
#endif
  }

  /// Apply repetition penalty to tokens in the recent window.
  /// Positive logits are divided by penalty; negative logits are multiplied.
  void applyRepeatPenalty(std::vector<float> &logits,
                          const std::vector<int> &recentTokens) {
    size_t windowStart = 0;
    if (config_.repeatLastN > 0 &&
        recentTokens.size() > static_cast<size_t>(config_.repeatLastN)) {
      windowStart = recentTokens.size() - config_.repeatLastN;
    }
    for (size_t i = windowStart; i < recentTokens.size(); ++i) {
      int tokenId = recentTokens[i];
      if (tokenId < 0 || tokenId >= static_cast<int>(logits.size()))
        continue;
      if (logits[tokenId] > 0.0f) {
        logits[tokenId] /= config_.repeatPenalty;
      } else {
        logits[tokenId] *= config_.repeatPenalty;
      }
    }
  }

  void applyTemperature(std::vector<float> &logits) {
    const float invTemp = 1.0f / config_.temperature;
#if defined(__riscv_vector)
    float *data = logits.data();
    const size_t n = logits.size();
    size_t i = 0;
    while (i < n) {
      const size_t vl = __riscv_vsetvl_e32m4(n - i);
      vfloat32m4_t v = __riscv_vle32_v_f32m4(data + i, vl);
      v = __riscv_vfmul_vf_f32m4(v, invTemp, vl);
      __riscv_vse32_v_f32m4(data + i, v, vl);
      i += vl;
    }
#else
    for (float &val : logits) {
      val *= invTemp;
    }
#endif
  }

  /// Combined min-P, top-K (O(V) partial selection), and top-P filtering
  /// followed by softmax and weighted sampling.
  int filteredSample(std::vector<float> &logits) {
    const size_t vocabSize = logits.size();
    const int bestIdx = greedySample(logits.data(), vocabSize);
    const float maxLogit = logits[bestIdx];

    // Pre-prune candidates in O(V) before sorting:
    //  - Exclude -inf masked tokens whenever maxLogit is finite (exact, since
    //    exp(-inf - maxLogit) == 0).
    //  - When minP in (0, 1), exp(l - maxLogit) >= minP iff
    //    l >= maxLogit + log(minP). This drops >99% of a 150K vocabulary
    //    before sorting while preserving the exact candidate set.
    const bool finiteMax = std::isfinite(maxLogit);
    const bool useMinPThreshold =
        finiteMax && config_.minP > 0.0f && config_.minP < 1.0f;
    const float minLogitThreshold =
        useMinPThreshold ? (maxLogit + std::log(config_.minP))
                         : -std::numeric_limits<float>::infinity();

    std::vector<std::pair<int, float>> candidates;
    if (useMinPThreshold) {
      candidates.reserve(std::min<size_t>(vocabSize, 1024));
      for (size_t i = 0; i < vocabSize; ++i) {
        if (logits[i] >= minLogitThreshold) {
          candidates.push_back({static_cast<int>(i), logits[i]});
        }
      }
    } else if (finiteMax) {
      candidates.reserve(vocabSize);
      const float negInf = -std::numeric_limits<float>::infinity();
      for (size_t i = 0; i < vocabSize; ++i) {
        if (logits[i] > negInf) {
          candidates.push_back({static_cast<int>(i), logits[i]});
        }
      }
    }

    if (candidates.empty()) {
      candidates.resize(vocabSize);
      for (size_t i = 0; i < vocabSize; ++i) {
        candidates[i] = {static_cast<int>(i), logits[i]};
      }
    }

    auto descOrder = [](const std::pair<int, float> &a,
                        const std::pair<int, float> &b) {
      if (a.second != b.second)
        return a.second > b.second;
      return a.first < b.first;
    };

    // Top-K: O(N) partial partition via std::nth_element, then sort only the
    // surviving K candidates in O(K log K) instead of sorting the full vocab.
    size_t limit = candidates.size();
    if (config_.topK > 0 && static_cast<size_t>(config_.topK) < limit) {
      limit = static_cast<size_t>(config_.topK);
      std::nth_element(candidates.begin(), candidates.begin() + limit,
                       candidates.end(), descOrder);
      candidates.resize(limit);
    }
    std::sort(candidates.begin(), candidates.end(), descOrder);

    // Softmax over the kept candidates for probability computation.
    const float topLogit = candidates[0].second;
    std::vector<float> probs(limit);
    float sumExp = 0.0f;
    for (size_t i = 0; i < limit; ++i) {
      probs[i] = std::exp(candidates[i].second - topLogit);
      sumExp += probs[i];
    }
    for (size_t i = 0; i < limit; ++i) {
      probs[i] /= sumExp;
    }

    // Min-P guard (handles edge cases like minP >= 1.0f or rounding at the
    // boundary).
    if (config_.minP > 0.0f) {
      const float threshold = config_.minP * probs[0];
      size_t newLimit = limit;
      for (size_t i = 0; i < limit; ++i) {
        if (probs[i] < threshold) {
          newLimit = i;
          break;
        }
      }
      if (newLimit > 0)
        limit = newLimit;
    }

    // Top-P (nucleus): keep until cumulative probability >= topP.
    if (config_.topP < 1.0f) {
      float cumProb = 0.0f;
      size_t newLimit = limit;
      for (size_t i = 0; i < limit; ++i) {
        cumProb += probs[i];
        if (cumProb >= config_.topP) {
          newLimit = i + 1;
          break;
        }
      }
      limit = newLimit;
    }

    // Re-normalize probabilities over the final candidate set.
    float finalSum = 0.0f;
    for (size_t i = 0; i < limit; ++i) {
      finalSum += probs[i];
    }
    for (size_t i = 0; i < limit; ++i) {
      probs[i] /= finalSum;
    }

    // Weighted random sampling.
    std::discrete_distribution<int> dist(probs.begin(), probs.begin() + limit);
    int chosen = dist(rng_);
    return candidates[chosen].first;
  }
};

} // namespace buddy

#endif // BUDDY_RUNTIME_LLM_SAMPLER_H

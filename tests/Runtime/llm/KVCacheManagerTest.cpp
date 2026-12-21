//===- KVCacheManagerTest.cpp - Unit tests for KVCacheManager utilities ---===//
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

// RUN: buddy-kv-cache-manager-test 2>&1 | FileCheck %s

#include "buddy/runtime/llm/KVCacheManager.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace buddy::kvcache;

namespace {
void require(bool cond, const char *msg) {
  if (!cond)
    throw std::runtime_error(msg);
}

void testRopeAdjustF32AndF16() {
  constexpr int kLayers = 2; // 1 K + 1 V
  constexpr int kHeads = 2;
  constexpr int kMaxLen = 16;
  constexpr int kDim = 16;
  constexpr int kKeep = 2;
  constexpr int kDiscard = 4;
  constexpr int kCur = 10;

  const auto invFreq = buildInverseRopeFreqs(10000.0f, kDim);
  const size_t total = static_cast<size_t>(kHeads) * kMaxLen * kDim;
  std::vector<float> kF32(total, 0.0f), vF32(total, 0.0f);
  std::vector<uint16_t> kF16(total, 0), vF16(total, 0);

  // Fill with deterministic values representing rotated keys.
  for (int h = 0; h < kHeads; ++h) {
    for (int t = 0; t < kCur; ++t) {
      for (int d = 0; d < kDim; ++d) {
        size_t idx = (static_cast<size_t>(h) * kMaxLen + t) * kDim + d;
        float kv = std::sin(static_cast<float>(idx) * 0.17f);
        float vv = std::cos(static_cast<float>(idx) * 0.13f);
        kF32[idx] = kv;
        vF32[idx] = vv;
      }
    }
  }
  convertFloatToHalf(kF32.data(), kF16.data(), total);
  convertFloatToHalf(vF32.data(), vF16.data(), total);

  // Reference check: round-trip bulk conversion.
  std::vector<float> roundTrip(total);
  convertHalfToFloat(kF16.data(), roundTrip.data(), total);
  for (size_t i = 0; i < total; ++i)
    require(std::fabs(roundTrip[i] - kF32[i]) < 1e-2f, "f16 round-trip error");

  float *ptrsF32[kLayers] = {kF32.data(), vF32.data()};
  uint16_t *ptrsF16[kLayers] = {kF16.data(), vF16.data()};

  discardKVCache(ptrsF32, kLayers, kHeads, kMaxLen, kDim, kKeep, kDiscard,
                 kCur);
  adjustKeyCacheRope(ptrsF32, kLayers, kHeads, kMaxLen, kDim, kKeep, kDiscard,
                     kCur, invFreq);

  discardKVCache(ptrsF16, kLayers, kHeads, kMaxLen, kDim, kKeep, kDiscard,
                 kCur);
  adjustKeyCacheRope(ptrsF16, kLayers, kHeads, kMaxLen, kDim, kKeep, kDiscard,
                     kCur, invFreq);

  // Compare f16 RoPE-adjusted keys against f32 reference.
  convertHalfToFloat(kF16.data(), roundTrip.data(), total);
  for (size_t i = 0; i < total; ++i)
    require(std::fabs(roundTrip[i] - kF32[i]) < 2e-2f,
            "f16 vs f32 RoPE adjustment mismatch");
  std::cout << "PASS rope f32/f16\n";
}

void testPagedKVCache() {
  PagedKVCache<uint16_t> cache(/*kvHeads=*/2, /*headDim=*/8, /*pageSize=*/4);
  require(cache.numPages() == 0 && cache.allocatedBytes() == 0,
          "initial paged cache not empty");

  std::vector<uint16_t> kRow(16), vRow(16);
  for (int pos = 0; pos < 10; ++pos) {
    for (int i = 0; i < 16; ++i) {
      kRow[i] = static_cast<uint16_t>(pos * 100 + i);
      vRow[i] = static_cast<uint16_t>(pos * 100 + i + 1);
    }
    cache.writeToken(pos, kRow.data(), vRow.data());
  }
  require(cache.length() == 10 && cache.numPages() == 3,
          "unexpected page count after 10 tokens");
  require(cache.keyPtr(1, 9)[3] == 9 * 100 + 8 + 3, "paged key read mismatch");
  require(cache.valuePtr(0, 5)[2] == 5 * 100 + 2 + 1,
          "paged value read mismatch");

  // Speculative rollback across page boundary frees trailing page.
  cache.truncate(4);
  require(cache.length() == 4 && cache.numPages() == 1,
          "truncate did not reclaim trailing pages");
  std::cout << "PASS paged kv\n";
}

void testSinkWindowTracker() {
  SinkWindowTracker ring(/*capacity=*/8, /*sinkTokens=*/2);
  std::vector<int> slots;
  for (int i = 0; i < 11; ++i)
    slots.push_back(ring.pushNext());
  // First 8 fill 0..7; tokens 8,9,10 overwrite ring slots 2,3,4 (sinks 0,1
  // safe).
  require(slots[8] == 2 && slots[9] == 3 && slots[10] == 4,
          "ring wrap slots wrong");
  require(ring.activeCount() == 8, "ring active count wrong");
  require(ring.logicalToPhysical(0) == 0 && ring.logicalToPhysical(1) == 1,
          "sink tokens moved");
  require(ring.logicalToPhysical(2) == 5, "oldest ring slot wrong");
  require(ring.logicalToStreamPosition(2) == 5 &&
              ring.logicalToStreamPosition(7) == 10,
          "stream position mapping wrong");
  std::cout << "PASS sink ring\n";
}

void testHeavyHitterEvictor() {
  HeavyHitterEvictor h2o(/*budget=*/6, /*sinkTokens=*/2, /*recentWindow=*/2);
  for (int p = 0; p < 8; ++p)
    h2o.onTokenAdded(p);
  // Sinks: 0,1; middle candidates: 2,3,4,5; recent: 6,7.
  // Give tokens 3 and 5 high scores so tokens 2 and 4 must be evicted.
  const float weights[8] = {0.5f, 0.5f, 0.01f, 0.90f, 0.02f, 0.80f, 0.1f, 0.1f};
  h2o.updateScores(weights, 8);
  auto evicted = h2o.selectAndCompactEvictions();
  require(evicted.size() == 2 && evicted[0] == 2 && evicted[1] == 4,
          "H2O did not evict lowest-score middle tokens");
  require(h2o.activeCount() == 6, "H2O compacted count wrong");
  const std::vector<int> expectedPos = {0, 1, 3, 5, 6, 7};
  require(h2o.streamPositions() == expectedPos,
          "H2O surviving positions wrong");
  std::cout << "PASS h2o evictor\n";
}

void testPrefixCacheIndex() {
  PrefixCacheIndex index(/*maxBytes=*/200);
  auto ev1 = index.insert(1, {10, 20, 30, 40}, 100);
  require(ev1.empty(), "unexpected eviction on first insert");
  auto ev2 = index.insert(2, {10, 20, 30, 40, 50, 60}, 100);
  require(ev2.empty(), "unexpected eviction on second insert");

  // Pure-attention partial LCP match.
  auto m1 = index.findLongestPrefix({10, 20, 30, 40, 50, 99},
                                    /*requireFullPrefix=*/false);
  require(m1.hit() && m1.handle == 2 && m1.matchedTokens == 5,
          "partial LCP match failed");

  // Hybrid checkpoint mode requires full stored prefix match (entry 1 of len
  // 4).
  auto m2 = index.findLongestPrefix({10, 20, 30, 40, 50, 99},
                                    /*requireFullPrefix=*/true);
  require(m2.hit() && m2.handle == 1 && m2.matchedTokens == 4,
          "full-prefix checkpoint match failed");

  // Exact prompt match reserves final token for logits.
  auto m3 = index.findLongestPrefix({10, 20, 30, 40},
                                    /*requireFullPrefix=*/false,
                                    /*reserveLastToken=*/true);
  require(m3.hit() && m3.matchedTokens == 3, "exact-match backup-by-1 failed");

  // LRU eviction: entry 1 was touched most recently (m2/m3), so entry 2 evicts!
  auto ev3 = index.insert(3, {70, 80}, 100);
  require(ev3.size() == 1 && ev3[0] == 2, "LRU evicted wrong entry");
  std::cout << "PASS prefix cache\n";
}
} // namespace

int main() {
  // CHECK: PASS rope f32/f16
  testRopeAdjustF32AndF16();
  // CHECK: PASS paged kv
  testPagedKVCache();
  // CHECK: PASS sink ring
  testSinkWindowTracker();
  // CHECK: PASS h2o evictor
  testHeavyHitterEvictor();
  // CHECK: PASS prefix cache
  testPrefixCacheIndex();
  return 0;
}

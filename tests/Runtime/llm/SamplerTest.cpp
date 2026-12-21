//===- SamplerTest.cpp ----------------------------------------------------===//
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
// This is the LLM sampler test file: greedy sampling must pick the index
// std::max_element picks (the first maximum; 0 if logits[0] is NaN), filtered
// sampling must honor top-K/min-P/top-P without full vocabulary sorting, and
// JsonGrammar constrained decoding must guarantee valid RFC 8259 JSON output.
//
//===----------------------------------------------------------------------===//

// RUN: buddy-sampler-test 2>&1 | FileCheck %s

#include <buddy/runtime/llm/JsonGrammar.h>
#include <buddy/runtime/llm/Sampler.h>

#include <algorithm>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

using buddy::JsonGrammar;
using buddy::Sampler;
using buddy::SamplerConfig;

static int greedy(const std::vector<float> &logits) {
  Sampler sampler(SamplerConfig{}); // temperature 0: greedy
  return sampler.sample(logits.data(), logits.size(), {});
}

static int reference(const std::vector<float> &logits) {
  return static_cast<int>(std::distance(
      logits.begin(), std::max_element(logits.begin(), logits.end())));
}

int main() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();

  //===--------------------------------------------------------------------===//
  // Hand-written cases.
  //===--------------------------------------------------------------------===//
  // CHECK: single: 0
  fprintf(stderr, "single: %d\n", greedy({-1.0f}));
  // CHECK: ties: 2
  fprintf(stderr, "ties: %d\n", greedy({0.0f, 1.0f, 3.0f, 3.0f, 2.0f, 3.0f}));
  // CHECK: signed zeros: 1
  fprintf(stderr, "signed zeros: %d\n", greedy({-1.0f, -0.0f, 0.0f}));
  // CHECK: all -inf: 0
  fprintf(stderr, "all -inf: %d\n", greedy({-inf, -inf, -inf}));
  // CHECK: nan first: 0
  fprintf(stderr, "nan first: %d\n", greedy({nan, 1.0f, 2.0f}));
  // CHECK: nan later: 2
  fprintf(stderr, "nan later: %d\n", greedy({1.0f, nan, 2.0f, nan}));

  // A vocabulary-sized input, the maximum in the tail (not a multiple of the
  // block size) and, separately, a tie between a block and the tail.
  std::vector<float> vocab(151936, -1.0f);
  vocab[151935] = 5.0f;
  // CHECK: vocab, max last: 151935
  fprintf(stderr, "vocab, max last: %d\n", greedy(vocab));
  vocab[1000] = 5.0f;
  // CHECK: vocab, tie: 1000
  fprintf(stderr, "vocab, tie: %d\n", greedy(vocab));

  //===--------------------------------------------------------------------===//
  // Random inputs: sizes around the block size, few distinct values (many
  // ties), signed zeros, infinities and NaNs.
  //===--------------------------------------------------------------------===//
  std::mt19937 rng(42);
  std::uniform_int_distribution<int> size(1, 300), value(-3, 3), kind(0, 9);
  int mismatches = 0;
  for (int t = 0; t < 20000; ++t) {
    std::vector<float> logits(size(rng));
    for (float &x : logits) {
      int k = kind(rng);
      x = k == 0   ? nan
          : k == 1 ? -0.0f
          : k == 2 ? inf
          : k == 3 ? -inf
                   : static_cast<float>(value(rng));
    }
    if (greedy(logits) != reference(logits))
      ++mismatches;
  }
  // CHECK: random: 0 mismatches
  fprintf(stderr, "random: %d mismatches\n", mismatches);

  //===--------------------------------------------------------------------===//
  // Greedy sampling after a repetition penalty (the copied-logits path).
  //===--------------------------------------------------------------------===//
  SamplerConfig penalized;
  penalized.repeatPenalty = 2.0f;
  Sampler sampler(penalized);
  std::vector<float> logits = {1.0f, 4.0f, 3.0f};
  // 4.0 at index 1 was generated recently: 4.0 / 2 = 2.0 < 3.0.
  // CHECK: penalized: 2
  fprintf(stderr, "penalized: %d\n",
          sampler.sample(logits.data(), logits.size(), {1}));

  //===--------------------------------------------------------------------===//
  // Partial top-K (std::nth_element) & min-P pre-pruning on 151,936 vocab.
  //===--------------------------------------------------------------------===//
  {
    std::vector<float> large(151936, -10.0f);
    for (int k = 0; k < 40; ++k) {
      large[100000 + k * 7] = 5.0f - static_cast<float>(k) * 0.02f;
    }
    SamplerConfig cfg;
    cfg.temperature = 0.8f;
    cfg.topK = 40;
    cfg.minP = 0.05f;
    cfg.topP = 0.95f;
    cfg.seed = 12345;
    Sampler fastSampler(cfg);
    int outOfTopK = 0;
    for (int step = 0; step < 64; ++step) {
      int id = fastSampler.sample(large.data(), large.size(), {});
      if (id < 100000 || id > 100000 + 39 * 7 || (id - 100000) % 7 != 0)
        ++outOfTopK;
    }
    // CHECK: filtered 150k topK+minP: 0 violations
    fprintf(stderr, "filtered 150k topK+minP: %d violations\n", outOfTopK);
  }

  //===--------------------------------------------------------------------===//
  // Constrained decoding via allowedMask (greedy & filtered paths).
  //===--------------------------------------------------------------------===//
  {
    std::vector<float> l = {10.0f, 9.0f, 2.0f, 8.0f};
    std::vector<uint8_t> mask = {0, 0, 1, 0};
    Sampler greedyConstrained(SamplerConfig{});
    // CHECK: constrained greedy: 2
    fprintf(stderr, "constrained greedy: %d\n",
            greedyConstrained.sample(l.data(), l.size(), {}, mask));

    SamplerConfig tempCfg;
    tempCfg.temperature = 1.0f;
    tempCfg.topP = 0.9f;
    tempCfg.seed = 7;
    Sampler filteredConstrained(tempCfg);
    // CHECK: constrained filtered: 2
    fprintf(stderr, "constrained filtered: %d\n",
            filteredConstrained.sample(l.data(), l.size(), {}, mask));
  }

  //===--------------------------------------------------------------------===//
  // JsonGrammar incremental RFC 8259 validation & tool-call schema decoding.
  //===--------------------------------------------------------------------===//
  {
    JsonGrammar g;
    const bool validObj =
        g.advance(
            R"({"tool":"run","count":-42.5e+1,"ok":true,"arr":[1,null,"a\"b\u0041"]})") &&
        g.isComplete();
    g.reset();
    const bool badTrailingComma = !g.advance(R"({"a":1,})");
    g.reset();
    const bool badLeadingZero = !g.advance(R"({"a":01})");
    g.reset();
    const bool badControlChar = !g.advance("{\"a\":\"\n\"}");
    // CHECK: json rfc8259: valid=1 reject=1/1/1
    fprintf(stderr, "json rfc8259: valid=%d reject=%d/%d/%d\n",
            validObj ? 1 : 0, badTrailingComma ? 1 : 0, badLeadingZero ? 1 : 0,
            badControlChar ? 1 : 0);

    // Adversarial decoding loop: invalid prose ("Sure!") has highest logit,
    // unknown key ("evil") beats allowed keys ("tool", "args"), yet grammar
    // masking forces strictly valid schema-conforming JSON.
    const std::vector<std::string> pieces = {
        "<eos>",    // 0: EOS
        "Sure! ",   // 1: illegal prose
        "{",        // 2
        "}",        // 3
        "\"evil\"", // 4: disallowed top-level key
        "\"tool\"", // 5: allowed key
        "\"args\"", // 6: allowed key
        ":",        // 7
        ",",        // 8
        "\"ping\"", // 9
        "[1, 2]",   // 10
    };
    JsonGrammar schema;
    schema.setAllowedTopLevelKeys({"tool", "args"});

    SamplerConfig cfg;
    cfg.temperature = 0.0f;
    Sampler constrainedSampler(cfg);

    // Step-by-step adversarial logits: prose & disallowed key always boosted.
    const std::vector<std::vector<float>> stepLogits = {
        {9.0f, 10.0f, 3.0f, 8.0f, 8.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
         1.0f}, // expect '{'
        {9.0f, 10.0f, 1.0f, 1.0f, 9.5f, 5.0f, 4.0f, 1.0f, 1.0f, 1.0f,
         1.0f}, // expect '"tool"'
        {9.0f, 10.0f, 1.0f, 8.0f, 8.0f, 1.0f, 1.0f, 4.0f, 8.0f, 8.0f,
         1.0f}, // expect ':'
        {9.0f, 10.0f, 1.0f, 8.0f, 1.0f, 1.0f, 1.0f, 1.0f, 8.0f, 6.0f,
         2.0f}, // expect '"ping"'
        {9.0f, 10.0f, 1.0f, 2.0f, 8.0f, 1.0f, 1.0f, 1.0f, 6.0f, 1.0f,
         1.0f}, // expect ','
        {9.0f, 10.0f, 1.0f, 8.0f, 9.5f, 2.0f, 6.0f, 1.0f, 1.0f, 1.0f,
         1.0f}, // expect '"args"'
        {9.0f, 10.0f, 1.0f, 8.0f, 1.0f, 1.0f, 1.0f, 5.0f, 8.0f, 1.0f,
         1.0f}, // expect ':'
        {9.0f, 10.0f, 1.0f, 8.0f, 1.0f, 1.0f, 1.0f, 1.0f, 8.0f, 2.0f,
         7.0f}, // expect '[1, 2]'
        {9.0f, 10.0f, 1.0f, 7.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
         1.0f}, // expect '}'
        {9.0f, 10.0f, 8.0f, 8.0f, 8.0f, 8.0f, 8.0f, 8.0f, 8.0f, 8.0f,
         8.0f}, // expect EOS
    };

    std::string generated;
    bool hitEos = false;
    for (const auto &l : stepLogits) {
      std::vector<uint8_t> mask = schema.computeTokenMask(pieces, /*eos=*/0);
      int tok = constrainedSampler.sample(l.data(), l.size(), {}, mask);
      if (tok == 0) {
        hitEos = true;
        break;
      }
      generated += pieces[tok];
      if (!schema.advance(pieces[tok])) {
        generated = "INVALID";
        break;
      }
    }
    // CHECK: json constrained: {"tool":"ping","args":[1, 2]} complete=1 eos=1
    fprintf(stderr, "json constrained: %s complete=%d eos=%d\n",
            generated.c_str(), schema.isComplete() ? 1 : 0, hitEos ? 1 : 0);
  }

  return 0;
}

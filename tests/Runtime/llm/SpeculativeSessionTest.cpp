//===- SpeculativeSessionTest.cpp ----------------------------------------===//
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
//===----------------------------------------------------------------------===//

// RUN: buddy-speculative-session-test \
// RUN:   %S/Inputs/speculative-session/vocab.txt 2>&1 | FileCheck %s

#include "buddy/runtime/llm/SpeculativeSession.h"
#include "buddy/runtime/llm/ServingGeneration.h"
#include "buddy/runtime/llm/TextGeneration.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <tuple>
#include <utility>

using namespace buddy::runtime;

namespace {

constexpr int kVocab = 9;
using Prompt = buddy::Text<size_t, 2>;
using State = uint32_t;
using Logits = std::array<float, kVocab>;
using Events = std::vector<std::pair<int, std::string>>;

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::logic_error(message);
}

State advance(State state, int token) {
  state ^= static_cast<State>(token + 1) * 2654435761u;
  state = (state << 7) | (state >> 25);
  return state * 16777619u + 11;
}

Logits score(State recurrent, int token, int previous, State salt) {
  Logits logits;
  for (int id = 0; id < kVocab; ++id) {
    State pair = static_cast<State>(token * 131 + previous * 31 + id * 7 + 1) *
                     2246822519u ^
                 salt;
    pair ^= pair >> 15;
    State history = (recurrent ^ static_cast<State>(id) * 40503u) * 3266489917u;
    history ^= history >> 16;
    logits[id] = (pair % 1000) / 160.0f + (history % 1000) / 500.0f;
  }
  return logits;
}

int greedy(const float *logits) {
  return std::max_element(logits, logits + kVocab) - logits;
}

void fillPrompt(Prompt &prompt, const std::vector<int> &ids, int context) {
  static_cast<MemRef<size_t, 2> &>(prompt) = MemRef<size_t, 2>(
      std::vector<size_t>{1, static_cast<size_t>(context)}, size_t{0});
  std::copy(ids.begin(), ids.end(), prompt.getData());
  prompt.setTokenCnt(ids.size());
}

class FakeTarget final : public SpecTarget {
public:
  FakeTarget(int context, int drafts, State salt)
      : context_(context), drafts_(drafts), salt_(salt) {}

  void loadWeights(const std::vector<std::string> &) override {}

  void resetPosition() override {
    position_ = 0;
    recurrent_ = 1;
    pending_ = false;
  }

  void prefill(Prompt &prompt) override {
    resetPosition();
    for (size_t i = 0; i < prompt.getTokenCnt(); ++i)
      decode(prompt.getData()[i]);
  }

  void decode(int token) override {
    require(!pending_, "decode before committing the verified batch");
    write(position_, token);
    logits_ = scoreRow(recurrent_, position_);
    ++position_;
  }

  void verify(const std::vector<int> &tokens) override {
    require(!pending_, "verify before committing the verified batch");
    require(tokens.size() == static_cast<size_t>(drafts_ + 1),
            "verify did not receive a full batch");
    State scratch = recurrent_;
    verifyRows_.clear();
    for (size_t i = 0; i < tokens.size(); ++i) {
      const int row = position_ + static_cast<int>(i);
      write(row, tokens[i]);
      verifyRows_.push_back(scoreRow(scratch, row));
    }
    pending_ = true;
  }

  void commit(int rows) override {
    require(pending_ && rows >= 1 && rows <= drafts_ + 1, "invalid commit");
    for (int i = 0; i < rows; ++i)
      recurrent_ = advance(recurrent_, kv_[position_ + i]);
    position_ += rows;
    pending_ = false;
  }

  int position() const override { return position_; }
  int contextLength() const override { return context_; }
  int maxDrafts() const override { return drafts_; }
  int vocabSize() const override { return kVocab; }
  const float *logitsData(int) const override { return logits_.data(); }
  const float *verifyLogits(int row) const override {
    return verifyRows_.at(row).data();
  }

  bool handleKVCacheOverflow(int, float) override {
    throw std::runtime_error("context full");
  }

  State recurrent() const { return recurrent_; }
  State salt() const { return salt_; }
  bool hasPendingVerification() const { return pending_; }

  bool matchesCommittedText(const std::vector<int> &text) const {
    return text.size() == static_cast<size_t>(position_) &&
           std::equal(text.begin(), text.end(), kv_.begin());
  }

private:
  void write(int row, int token) {
    require(row < context_, "wrote a row outside the context");
    // Rejected candidate rows remain in the buffer until overwritten.
    if (static_cast<size_t>(row) >= kv_.size())
      kv_.resize(row + 1);
    kv_[row] = token;
  }

  Logits scoreRow(State &state, int row) const {
    state = advance(state, kv_[row]);
    return score(state, kv_[row], row == 0 ? -1 : kv_[row - 1], salt_);
  }

  const int context_;
  const int drafts_;
  const State salt_;
  int position_ = 0;
  State recurrent_ = 1;
  bool pending_ = false;
  std::vector<int> kv_;
  Logits logits_{};
  std::vector<Logits> verifyRows_;
};

enum class Guesses { Random, Correct, Wrong };

class FakeDrafter final : public Drafter {
public:
  FakeDrafter(FakeTarget &target, unsigned seed, double greedyProbability,
              Guesses mode = Guesses::Random)
      : target_(target), random_(seed), greedyProbability_(greedyProbability),
        mode_(mode) {}

  void reset() override {
    text_.clear();
    pending_.clear();
  }

  void prefill(Prompt &prompt) override {
    reset();
    text_.assign(prompt.getData(), prompt.getData() + prompt.getTokenCnt());
  }

  void accept(int rows) override {
    require(rows >= 1 && static_cast<size_t>(rows) <= pending_.size(),
            "drafter accepted a padded row");
    text_.insert(text_.end(), pending_.begin(), pending_.begin() + rows);
    require(target_.matchesCommittedText(text_),
            "drafter committed wrong text");
  }

  std::vector<int> draft(int token, int n) override {
    require(target_.matchesCommittedText(text_), "drafter lost committed text");
    require(n == target_.maxDrafts(), "wrong number of requested drafts");
    const int count = mode_ == Guesses::Random ? random_() % (n + 1) : n;
    emptyBatches += count == 0;
    shortBatches += count > 0 && count < n;
    pending_ = {token};
    State state = target_.recurrent();
    int previous = text_.empty() ? -1 : text_.back();
    for (int i = 0; i < count; ++i) {
      const int current = pending_.back();
      state = advance(state, current);
      const auto logits = score(state, current, previous, target_.salt());
      int guess = greedy(logits.data());
      if (mode_ == Guesses::Wrong)
        guess = (guess + 1) % kVocab;
      else if (mode_ == Guesses::Random &&
               std::uniform_real_distribution<>(0, 1)(random_) >=
                   greedyProbability_)
        guess = random_() % kVocab;
      pending_.push_back(guess);
      previous = current;
    }
    return {pending_.begin() + 1, pending_.end()};
  }

  int emptyBatches = 0;
  int shortBatches = 0;

private:
  FakeTarget &target_;
  std::mt19937 random_;
  const double greedyProbability_;
  const Guesses mode_;
  std::vector<int> text_;
  std::vector<int> pending_;
};

auto runServing(LLMSession &session, const std::vector<int> &prompt,
                int context, const SamplingParams &sampling,
                size_t cancelAfter) {
  ServingTextCodec codec;
  codec.contextLength = context;
  codec.encode = [&](const std::string &) { return prompt; };
  codec.tokenBytes = [](int token) { return std::string(1, 'a' + token); };
  Events events;
  const auto result = runServingGeneration(
      "prompt", session, sampling, codec, [&](const CompletionChunk &chunk) {
        events.emplace_back(chunk.tokenId, chunk.delta);
        return events.size() != cancelAfter;
      });
  return std::make_tuple(std::move(events), result.content, result.finishReason,
                         result.usage.completionTokens);
}

auto runLegacy(LLMSession &session, const std::vector<int> &prompt, int context,
               const SamplingParams &sampling, size_t cancelAfter,
               const std::string &vocab) {
  TextCodec codec;
  codec.maxTokenLen = context;
  codec.tokenize = [&](Prompt &tokens, const std::string &) {
    fillPrompt(tokens, prompt, context);
  };
  codec.detokenize = [](Prompt &tokens) {
    std::string text;
    for (size_t i = 0; i < tokens.getTokenCnt(); ++i)
      text.push_back('a' + tokens.getData()[i]);
    return text;
  };
  auto config = sampling.samplerConfig;
  config.seed = sampling.fixedSeed;
  buddy::Sampler sampler(config);
  const int maxTotal =
      sampling.maxNewTokens < 0
          ? 0
          : static_cast<int>(prompt.size()) + sampling.maxNewTokens;
  Events events;
  GenerationResult result;
  bool full = false;
  try {
    result =
        runGeneration("prompt", session, vocab, maxTotal, sampling.stopTokenIds,
                      sampler, codec, true, [&](const GenerationChunk &chunk) {
                        events.emplace_back(chunk.tokenId, chunk.delta);
                        return events.size() != cancelAfter;
                      });
  } catch (const std::runtime_error &error) {
    if (std::string(error.what()) != "context full")
      throw;
    full = true;
  }
  return std::make_tuple(std::move(events), result.text, result.generatedTokens,
                         result.hitTokenLimit, result.cancelled, full);
}

void checkRandomRequests(const std::string &vocab) {
  constexpr int requests = 3000;
  std::mt19937 random(11);
  int empty = 0;
  int shortBatches = 0;
  long accepted = 0;
  for (int request = 0; request < requests; ++request) {
    const State salt = random();
    const int context = 6 + random() % 150;
    std::vector<int> prompt(1 + random() % std::min(12, context));
    for (int &token : prompt)
      token = random() % kVocab;

    SamplingParams sampling;
    sampling.maxNewTokens = static_cast<int>(random() % 120) - 1;
    sampling.seedPolicy = SamplingSeedPolicy::Fixed;
    sampling.fixedSeed = 1 + random() % 1000;
    auto &config = sampling.samplerConfig;
    config.temperature = random() % 4 ? 0.3f + (random() % 10) / 10.0f : 0;
    if (random() % 2)
      config.topP = 0.8f;
    if (random() % 3 == 0)
      config.topK = 3;
    if (random() % 2) {
      config.repeatPenalty = 1.3f;
      config.repeatLastN = 1 + random() % 20;
    }
    if (random() % 3 == 0)
      sampling.stopTokenIds = {static_cast<long long>(random() % kVocab)};
    if (random() % 4 == 0)
      sampling.stop = {"ab", "cde"};
    const size_t cancelAfter = random() % 6 == 0 ? 1 + random() % 9 : 0;

    FakeTarget plain(context, 2, salt);
    FakeTarget target(context, 1 + random() % 4, salt);
    const unsigned draftSeed = random();
    const double greedyProbability = (random() % 11) / 10.0;
    FakeDrafter drafter(target, draftSeed, greedyProbability);
    const double minimum = random() % 2 ? 1.9 : 0;
    SpeculativeSession spec(target, drafter, minimum, 1 + random() % 32);
    const auto serving =
        runServing(plain, prompt, context, sampling, cancelAfter);
    require(runServing(spec, prompt, context, sampling, cancelAfter) == serving,
            "serving request differed: " + std::to_string(request));
    const auto legacy =
        runLegacy(plain, prompt, context, sampling, cancelAfter, vocab);
    require(runLegacy(spec, prompt, context, sampling, cancelAfter, vocab) ==
                legacy,
            "legacy request differed: " + std::to_string(request));
    empty += drafter.emptyBatches;
    shortBatches += drafter.shortBatches;
    accepted += spec.stats().accepted;
  }
  require(empty > 0 && shortBatches > 0 && accepted > 0,
          "random requests missed variable-length or correct drafts");
  std::cout << requests << " random requests matched in both loops\n";
}

void greedyDecode(LLMSession &session, int steps) {
  for (int i = 0; i < steps; ++i)
    session.decode(greedy(session.logitsData()));
}

void checkDisableAndRestart() {
  constexpr int context = 100;
  FakeTarget target(context, 2, 0);
  FakeDrafter drafter(target, 0, 0, Guesses::Wrong);
  SpeculativeSession spec(target, drafter, 1.9, 32);
  Prompt prompt;
  fillPrompt(prompt, {1, 2, 3}, context);
  spec.prefill(prompt);
  greedyDecode(spec, 32);
  require(spec.stats().rounds == 32 && spec.stats().plain == 0 &&
              spec.stats().disableRound == 0,
          "verification ended before the 32-round window");
  greedyDecode(spec, 10);
  require(spec.stats().rounds == 32 && spec.stats().plain == 10 &&
              spec.stats().accepted == 0 && spec.stats().disableRound == 32 &&
              spec.stats().disableWindowTokens == 32,
          "wrong drafts should disable verification after exactly 32 rounds");
  spec.resetPosition();
  spec.prefill(prompt);
  greedyDecode(spec, 1);
  require(spec.stats().rounds == 1 && spec.stats().plain == 0 &&
              spec.stats().disableRound == 0 &&
              spec.stats().disableWindowTokens == 0,
          "verification did not restart for the next request");
  std::cout << "Disabled after 32 rounds and restarted for the next request\n";
}

void checkRepeatedRequests(const std::string &vocab) {
  constexpr int context = 64;
  constexpr State salt = 13;
  FakeTarget target(context, 2, salt);
  FakeDrafter drafter(target, 0, 1, Guesses::Correct);
  SpeculativeSession spec(target, drafter);
  SamplingParams sampling;
  sampling.maxNewTokens = 10;
  sampling.samplerConfig.temperature = 0;
  for (int request = 0; request < 3; ++request) {
    FakeTarget plain(context, 2, salt);
    const std::vector<int> prompt{1, request + 2, 5};
    const size_t cancelAfter = request == 1 ? 2 : 0;
    const auto ordinary =
        runLegacy(plain, prompt, context, sampling, cancelAfter, vocab);
    const auto speculative =
        runLegacy(spec, prompt, context, sampling, cancelAfter, vocab);
    require(speculative == ordinary, "reused session differed from plain");
    const auto &events = std::get<0>(ordinary);
    const long steps =
        std::count_if(events.begin(), events.end(),
                      [](const auto &event) { return event.first >= 0; }) -
        1;
    const long expectedRounds = (steps + 2) / 3;
    require(spec.stats().rounds == expectedRounds &&
                spec.stats().accepted == steps - expectedRounds &&
                spec.stats().plain == 0,
            "request statistics do not describe this turn");
    if (request == 1)
      require(target.hasPendingVerification() && std::get<4>(speculative),
              "cancellation must leave a verification round open");
  }
  std::cout << "Three requests matched plain decoding after cancellation\n";
}

void checkContextTail() {
  constexpr int context = 9;
  FakeTarget target(context, 2, 0);
  FakeDrafter drafter(target, 0, 1, Guesses::Correct);
  SpeculativeSession spec(target, drafter);
  Prompt prompt;
  fillPrompt(prompt, {1, 2, 3, 4}, context);
  spec.prefill(prompt);
  greedyDecode(spec, 5);
  require(spec.position() == context && target.position() == context &&
              spec.stats().rounds == 1 && spec.stats().accepted == 2 &&
              spec.stats().plain == 2,
          "last two positions must use ordinary decode");
  std::cout << "Ordinary decode filled the two remaining context positions\n";
}

} // namespace

int main(int argc, char **argv) {
  require(argc == 2 && static_cast<bool>(std::ifstream(argv[1])),
          "the legacy generation vocabulary is required");
  checkRandomRequests(argv[1]);
  checkDisableAndRestart();
  checkRepeatedRequests(argv[1]);
  checkContextTail();
}

// CHECK: 3000 random requests matched in both loops
// CHECK-NEXT: Disabled after 32 rounds and restarted for the next request
// CHECK-NEXT: Three requests matched plain decoding after cancellation
// CHECK-NEXT: Ordinary decode filled the two remaining context positions

//===- SpeculativeSession.h - Draft verification for LLMs -----------------===//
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
// Adapts batched draft verification to the one-token LLMSession interface.
// A model implements SpecTarget to expose candidate logits and commit the
// accepted prefix, and Drafter to propose tokens and track committed text.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_RUNTIME_LLM_SPECULATIVESESSION_H
#define BUDDY_RUNTIME_LLM_SPECULATIVESESSION_H

#include "buddy/runtime/llm/LLMSession.h"

#include <deque>
#include <vector>

namespace buddy {
namespace runtime {

/// A main-model session that can verify a fixed number of candidate rows.
class SpecTarget : public LLMSession {
public:
  /// Number of draft rows after the confirmed token.
  virtual int maxDrafts() const = 0;
  virtual int contextLength() const = 0;
  /// Evaluate exactly maxDrafts() + 1 tokens without committing them.
  virtual void verify(const std::vector<int> &tokens) = 0;
  virtual const float *verifyLogits(int row) const = 0;
  /// Commit the first `rows` tokens of the last verification.
  virtual void commit(int rows) = 0;
};

/// A source of guesses that tracks the main model's committed text.
class Drafter {
public:
  virtual ~Drafter() = default;
  virtual void reset() = 0;
  virtual void prefill(Text<size_t, 2> &prompt) = 0;
  /// Keep the first `rows` tokens from the confirmed token and its guesses.
  virtual void accept(int rows) = 0;
  /// Guess at most `n` tokens that follow `token`.
  virtual std::vector<int> draft(int token, int n) = 0;
};

/// Present verified logits through the ordinary one-token session interface.
/// The caller still samples each token using the main model's logits.
class SpeculativeSession : public LLMSession {
public:
  /// Disable verification for the rest of a request if the average over
  /// `window` committed rounds drops below `minTokensPerRound`.
  SpeculativeSession(SpecTarget &target, Drafter &drafter,
                     double minTokensPerRound = 0, int window = 32)
      : target_(target), drafter_(drafter), minTokens_(minTokensPerRound),
        window_(window) {}

  struct Stats {
    long rounds = 0;       ///< Verification calls.
    long drafts = 0;       ///< Draft tokens checked.
    long accepted = 0;     ///< Draft tokens accepted.
    long plain = 0;        ///< Ordinary decode steps.
    long disableRound = 0; ///< Verification call that crossed the threshold.
    int disableWindowTokens = 0; ///< Tokens in that acceptance window.
  };

  /// Counters for the current request.
  const Stats &stats() const { return stats_; }

  void loadWeights(const std::vector<std::string> &paths) override {
    target_.loadWeights(paths);
  }

  void resetPosition() override {
    target_.resetPosition();
    drafter_.reset();
    start();
  }

  void prefill(Text<size_t, 2> &tokens) override {
    start();
    target_.prefill(tokens);
    drafter_.prefill(tokens);
  }

  void decode(int token) override {
    if (open_ && row_ < static_cast<int>(drafts_.size()) &&
        drafts_[row_] == token) {
      ++row_;
      ++stats_.accepted;
      return;
    }

    close();
    const int rows = target_.maxDrafts() + 1;
    // The verify graph writes every row, so the full batch must fit.
    if (active_ && target_.position() + rows <= target_.contextLength()) {
      drafts_ = drafter_.draft(token, rows - 1);
      std::vector<int> batch{token};
      batch.insert(batch.end(), drafts_.begin(), drafts_.end());
      batch.resize(rows, token);
      target_.verify(batch);
      open_ = true;
      row_ = 0;
      ++stats_.rounds;
      stats_.drafts += drafts_.size();
      return;
    }

    // The drafter does not see ordinary decode steps.
    active_ = false;
    target_.decode(token);
    ++stats_.plain;
  }

  int position() const override {
    return target_.position() + (open_ ? row_ + 1 : 0);
  }

  const float *logitsData(int offset = 0) const override {
    return open_ ? target_.verifyLogits(row_) : target_.logitsData(offset);
  }

  int vocabSize() const override { return target_.vocabSize(); }

  bool handleKVCacheOverflow(int keep, float ropeTheta) override {
    close();
    return target_.handleKVCacheOverflow(keep, ropeTheta);
  }

private:
  void start() {
    open_ = false;
    active_ = true;
    recent_.clear();
    recentSum_ = 0;
    stats_ = {};
  }

  void close() {
    if (!open_)
      return;
    const int rows = row_ + 1;
    target_.commit(rows);
    drafter_.accept(rows);
    open_ = false;
    recent_.push_back(rows);
    recentSum_ += rows;
    if (static_cast<int>(recent_.size()) < window_)
      return;
    if (recentSum_ < minTokens_ * window_) {
      active_ = false;
      stats_.disableRound = stats_.rounds;
      stats_.disableWindowTokens = recentSum_;
    }
    recentSum_ -= recent_.front();
    recent_.pop_front();
  }

  SpecTarget &target_;
  Drafter &drafter_;
  const double minTokens_;
  const int window_;
  std::vector<int> drafts_;
  int row_ = 0;
  bool open_ = false;
  bool active_ = true;
  std::deque<int> recent_;
  int recentSum_ = 0;
  Stats stats_;
};

} // namespace runtime
} // namespace buddy

#endif // BUDDY_RUNTIME_LLM_SPECULATIVESESSION_H

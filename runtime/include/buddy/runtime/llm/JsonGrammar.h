//===- JsonGrammar.h ------------------------------------------------------===//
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
// Zero-dependency incremental RFC 8259 JSON pushdown automaton for constrained
// LLM decoding.
//
// Given a candidate token's decoded byte piece, JsonGrammar validates whether
// appending that piece keeps the output on a valid JSON prefix (and optionally
// enforces an allowlist of top-level object keys for structured tool calls).
// Disallowed tokens can be masked to -infinity before sampling in Sampler.h.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_RUNTIME_LLM_JSONGRAMMAR_H
#define BUDDY_RUNTIME_LLM_JSONGRAMMAR_H

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace buddy {

/// Incremental RFC 8259 JSON grammar validator for constrained decoding.
class JsonGrammar {
public:
  explicit JsonGrammar(size_t maxDepth = 64) : maxDepth_(maxDepth) {}

  /// Restrict top-level JSON object keys to the provided allowlist.
  /// Passing an empty vector disables key restriction (any valid JSON string
  /// key is accepted).
  void setAllowedTopLevelKeys(std::vector<std::string> keys) {
    allowedTopLevelKeys_ = std::move(keys);
    if (!allowedTopLevelKeys_.empty())
      requireRootObject_ = true;
  }

  /// Require the root JSON document to be an object (`{...}`).
  void setRequireRootObject(bool require) { requireRootObject_ = require; }

  /// Reset parser state to the start of a JSON document.
  void reset() {
    mode_ = Mode::ExpectValue;
    containers_.clear();
    literalTarget_ = nullptr;
    literalPos_ = 0;
    unicodeRemaining_ = 0;
    collectingKey_ = false;
    currentKey_.clear();
    failed_ = false;
  }

  /// Attempt to advance the grammar by a single byte. Returns false and enters
  /// a permanent failed state if the byte violates RFC 8259 JSON syntax.
  bool advanceChar(char ch) {
    if (failed_)
      return false;

    const unsigned char c = static_cast<unsigned char>(ch);
    switch (mode_) {
    case Mode::ExpectValue:
      return handleExpectValue(c);
    case Mode::ExpectObjectKeyOrEnd:
      return handleExpectObjectKeyOrEnd(c);
    case Mode::ExpectObjectKey:
      return handleExpectObjectKey(c);
    case Mode::ExpectColon:
      if (isWs(c))
        return true;
      if (c == ':') {
        mode_ = Mode::ExpectValue;
        return true;
      }
      return fail();
    case Mode::ExpectArrayValueOrEnd:
      if (isWs(c))
        return true;
      if (c == ']') {
        containers_.pop_back();
        finishValue();
        return true;
      }
      return handleExpectValue(c);
    case Mode::AfterValue:
      return handleAfterValue(c);
    case Mode::InString:
      return handleInString(c);
    case Mode::InStringEscape:
      return handleInStringEscape(c);
    case Mode::InStringUnicode:
      if (isHex(c)) {
        if (--unicodeRemaining_ == 0)
          mode_ = Mode::InString;
        return true;
      }
      return fail();
    case Mode::InNumberSign:
      if (c == '0') {
        mode_ = Mode::InNumberZero;
        return true;
      }
      if (c >= '1' && c <= '9') {
        mode_ = Mode::InNumberInt;
        return true;
      }
      return fail();
    case Mode::InNumberZero:
      if (c == '.') {
        mode_ = Mode::InNumberFracStart;
        return true;
      }
      if (c == 'e' || c == 'E') {
        mode_ = Mode::InNumberExpStart;
        return true;
      }
      return finishNumberAndReprocess(c);
    case Mode::InNumberInt:
      if (c >= '0' && c <= '9')
        return true;
      if (c == '.') {
        mode_ = Mode::InNumberFracStart;
        return true;
      }
      if (c == 'e' || c == 'E') {
        mode_ = Mode::InNumberExpStart;
        return true;
      }
      return finishNumberAndReprocess(c);
    case Mode::InNumberFracStart:
      if (c >= '0' && c <= '9') {
        mode_ = Mode::InNumberFrac;
        return true;
      }
      return fail();
    case Mode::InNumberFrac:
      if (c >= '0' && c <= '9')
        return true;
      if (c == 'e' || c == 'E') {
        mode_ = Mode::InNumberExpStart;
        return true;
      }
      return finishNumberAndReprocess(c);
    case Mode::InNumberExpStart:
      if (c == '+' || c == '-') {
        mode_ = Mode::InNumberExpSign;
        return true;
      }
      if (c >= '0' && c <= '9') {
        mode_ = Mode::InNumberExp;
        return true;
      }
      return fail();
    case Mode::InNumberExpSign:
      if (c >= '0' && c <= '9') {
        mode_ = Mode::InNumberExp;
        return true;
      }
      return fail();
    case Mode::InNumberExp:
      if (c >= '0' && c <= '9')
        return true;
      return finishNumberAndReprocess(c);
    case Mode::InLiteral:
      if (literalTarget_ && literalTarget_[literalPos_] == ch) {
        ++literalPos_;
        if (literalTarget_[literalPos_] == '\0') {
          literalTarget_ = nullptr;
          literalPos_ = 0;
          finishValue();
        }
        return true;
      }
      return fail();
    case Mode::Done:
      return isWs(c) ? true : fail();
    }
    return fail();
  }

  /// Advance the grammar across all bytes of `text`.
  bool advance(std::string_view text) {
    for (char ch : text) {
      if (!advanceChar(ch))
        return false;
    }
    return true;
  }

  /// Non-mutating check: returns true if appending `piece` keeps the document
  /// on a valid RFC 8259 JSON prefix.
  bool canAccept(std::string_view piece) const {
    if (failed_ || piece.empty())
      return false;
    JsonGrammar copy(*this);
    return copy.advance(piece);
  }

  /// Returns true if the current state represents a complete JSON value
  /// (ready to emit EOS).
  bool isComplete() const {
    if (failed_)
      return false;
    if (mode_ == Mode::Done)
      return true;
    // A root-level number terminates cleanly on EOS if it has at least one
    // digit in its active integer/fraction/exponent section.
    if (containers_.empty() &&
        (mode_ == Mode::InNumberZero || mode_ == Mode::InNumberInt ||
         mode_ == Mode::InNumberFrac || mode_ == Mode::InNumberExp)) {
      return true;
    }
    return false;
  }

  bool isValidPrefix() const { return !failed_; }

  /// Build a byte mask (`1` = allowed, `0` = disallowed) over all vocabulary
  /// pieces. `eosTokenId` is allowed if and only if `isComplete()` is true.
  std::vector<uint8_t>
  computeTokenMask(const std::vector<std::string> &vocabPieces,
                   int eosTokenId = -1) const {
    std::vector<uint8_t> mask(vocabPieces.size(), 0);
    const bool complete = isComplete();
    for (size_t i = 0; i < vocabPieces.size(); ++i) {
      if (static_cast<int>(i) == eosTokenId) {
        mask[i] = complete ? 1 : 0;
        continue;
      }
      if (!vocabPieces[i].empty() && canAccept(vocabPieces[i]))
        mask[i] = 1;
    }
    return mask;
  }

  /// Set disallowed logits to -infinity in-place. If `mask` is empty or masks
  /// out every token, logits are left unchanged to prevent NaN sampling.
  static void applyLogitMask(float *logits, size_t vocabSize,
                             const std::vector<uint8_t> &mask) {
    if (!logits || vocabSize == 0 || mask.size() < vocabSize)
      return;
    bool anyAllowed = false;
    for (size_t i = 0; i < vocabSize; ++i) {
      if (mask[i]) {
        anyAllowed = true;
        break;
      }
    }
    if (!anyAllowed)
      return;
    const float negInf = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < vocabSize; ++i) {
      if (!mask[i])
        logits[i] = negInf;
    }
  }

private:
  enum class Mode : uint8_t {
    ExpectValue,
    ExpectObjectKeyOrEnd,
    ExpectObjectKey,
    ExpectColon,
    ExpectArrayValueOrEnd,
    AfterValue,
    InString,
    InStringEscape,
    InStringUnicode,
    InNumberSign,
    InNumberZero,
    InNumberInt,
    InNumberFracStart,
    InNumberFrac,
    InNumberExpStart,
    InNumberExpSign,
    InNumberExp,
    InLiteral,
    Done,
  };

  enum class Container : uint8_t { Object, Array };

  static bool isWs(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
  }

  static bool isHex(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
           (c >= 'A' && c <= 'F');
  }

  bool fail() {
    failed_ = true;
    return false;
  }

  bool isTopLevelKeyContext() const {
    return !allowedTopLevelKeys_.empty() && containers_.size() == 1 &&
           containers_.back() == Container::Object;
  }

  bool matchesAnyAllowedKeyPrefix(const std::string &prefix) const {
    for (const std::string &k : allowedTopLevelKeys_) {
      if (k.size() >= prefix.size() &&
          k.compare(0, prefix.size(), prefix) == 0) {
        return true;
      }
    }
    return false;
  }

  bool matchesExactAllowedKey(const std::string &key) const {
    for (const std::string &k : allowedTopLevelKeys_) {
      if (k == key)
        return true;
    }
    return false;
  }

  void finishValue() {
    if (containers_.empty()) {
      mode_ = Mode::Done;
    } else {
      mode_ = Mode::AfterValue;
    }
  }

  bool handleExpectValue(unsigned char c) {
    if (isWs(c))
      return true;
    if (c == '{') {
      if (containers_.size() >= maxDepth_)
        return fail();
      containers_.push_back(Container::Object);
      mode_ = Mode::ExpectObjectKeyOrEnd;
      return true;
    }
    if (containers_.empty() && requireRootObject_)
      return fail();
    if (c == '[') {
      if (containers_.size() >= maxDepth_)
        return fail();
      containers_.push_back(Container::Array);
      mode_ = Mode::ExpectArrayValueOrEnd;
      return true;
    }
    if (c == '"') {
      collectingKey_ = false;
      currentKey_.clear();
      mode_ = Mode::InString;
      return true;
    }
    if (c == '-') {
      mode_ = Mode::InNumberSign;
      return true;
    }
    if (c == '0') {
      mode_ = Mode::InNumberZero;
      return true;
    }
    if (c >= '1' && c <= '9') {
      mode_ = Mode::InNumberInt;
      return true;
    }
    if (c == 't') {
      literalTarget_ = "true";
      literalPos_ = 1;
      mode_ = Mode::InLiteral;
      return true;
    }
    if (c == 'f') {
      literalTarget_ = "false";
      literalPos_ = 1;
      mode_ = Mode::InLiteral;
      return true;
    }
    if (c == 'n') {
      literalTarget_ = "null";
      literalPos_ = 1;
      mode_ = Mode::InLiteral;
      return true;
    }
    return fail();
  }

  bool handleExpectObjectKeyOrEnd(unsigned char c) {
    if (isWs(c))
      return true;
    if (c == '}') {
      containers_.pop_back();
      finishValue();
      return true;
    }
    return handleExpectObjectKey(c);
  }

  bool handleExpectObjectKey(unsigned char c) {
    if (isWs(c))
      return true;
    if (c == '"') {
      collectingKey_ = true;
      currentKey_.clear();
      mode_ = Mode::InString;
      return true;
    }
    return fail();
  }

  bool handleAfterValue(unsigned char c) {
    if (isWs(c))
      return true;
    if (containers_.empty())
      return fail();
    const Container top = containers_.back();
    if (c == ',') {
      mode_ = (top == Container::Object) ? Mode::ExpectObjectKey
                                         : Mode::ExpectValue;
      return true;
    }
    if (top == Container::Object && c == '}') {
      containers_.pop_back();
      finishValue();
      return true;
    }
    if (top == Container::Array && c == ']') {
      containers_.pop_back();
      finishValue();
      return true;
    }
    return fail();
  }

  bool handleInString(unsigned char c) {
    if (c < 0x20)
      return fail(); // Unescaped control characters are illegal in RFC 8259.
    if (c == '"') {
      if (collectingKey_) {
        if (isTopLevelKeyContext() && !matchesExactAllowedKey(currentKey_))
          return fail();
        collectingKey_ = false;
        currentKey_.clear();
        mode_ = Mode::ExpectColon;
      } else {
        finishValue();
      }
      return true;
    }
    if (c == '\\') {
      if (collectingKey_ && isTopLevelKeyContext())
        return fail(); // Allowlisted keys are plain unescaped strings.
      mode_ = Mode::InStringEscape;
      return true;
    }
    if (collectingKey_ && isTopLevelKeyContext()) {
      currentKey_.push_back(static_cast<char>(c));
      if (!matchesAnyAllowedKeyPrefix(currentKey_))
        return fail();
    }
    return true;
  }

  bool handleInStringEscape(unsigned char c) {
    switch (c) {
    case '"':
    case '\\':
    case '/':
    case 'b':
    case 'f':
    case 'n':
    case 'r':
    case 't':
      mode_ = Mode::InString;
      return true;
    case 'u':
      unicodeRemaining_ = 4;
      mode_ = Mode::InStringUnicode;
      return true;
    default:
      return fail();
    }
  }

  bool finishNumberAndReprocess(unsigned char c) {
    finishValue();
    return advanceChar(static_cast<char>(c));
  }

  size_t maxDepth_ = 64;
  Mode mode_ = Mode::ExpectValue;
  std::vector<Container> containers_;
  const char *literalTarget_ = nullptr;
  size_t literalPos_ = 0;
  uint8_t unicodeRemaining_ = 0;
  bool collectingKey_ = false;
  std::string currentKey_;
  std::vector<std::string> allowedTopLevelKeys_;
  bool requireRootObject_ = false;
  bool failed_ = false;
};

} // namespace buddy

#endif // BUDDY_RUNTIME_LLM_JSONGRAMMAR_H

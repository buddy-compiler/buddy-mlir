//===- ColBERTv2Tokenizer.h - WordPiece tokenization and masks ---===//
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

#ifndef BUDDY_MODELS_COLBERTV2_TOKENIZER_H
#define BUDDY_MODELS_COLBERTV2_TOKENIZER_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace buddy::runtime::colbertv2 {

// Normalization and punctuation boundaries come from the snapshot's
// BertNormalizer and WordPiece vocabulary, packaged by the importer.
class Tokenizer {
  std::unordered_map<std::string, int64_t> vocab;
  std::unordered_map<std::string, std::string> normal;
  std::vector<std::string> specials;
  std::unordered_set<int64_t> skip;
  size_t limit;
  static size_t next(const std::string &s, size_t i) {
    do {
      ++i;
    } while (i < s.size() && (s[i] & 0xc0) == 0x80);
    return i;
  }
  void wordPiece(const std::string &word, std::vector<int64_t> &ids) const {
    if (word.empty())
      return;
    std::vector<size_t> offsets{0};
    for (size_t i = 0; i < word.size() && offsets.size() <= limit;) {
      i = next(word, i);
      offsets.push_back(i);
    }
    size_t saved = ids.size();
    if (offsets.size() <= limit + 1 && offsets.back() == word.size()) {
      size_t start = 0;
      while (start + 1 < offsets.size()) {
        size_t end = offsets.size() - 1;
        for (; end > start; --end) {
          auto token =
              (start ? "##" : "") +
              word.substr(offsets[start], offsets[end] - offsets[start]);
          auto it = vocab.find(token);
          if (it != vocab.end()) {
            ids.push_back(it->second);
            break;
          }
        }
        if (end == start)
          break;
        start = end;
      }
      if (start + 1 == offsets.size())
        return;
    }
    ids.resize(saved);
    ids.push_back(vocab.at("[UNK]"));
  }

public:
  explicit Tokenizer(const std::string &path) {
    auto buf = llvm::MemoryBuffer::getFile(path);
    if (!buf)
      throw std::runtime_error("Cannot read ColBERTv2 tokenizer");
    auto value = llvm::json::parse((*buf)->getBuffer());
    if (!value)
      throw std::runtime_error(llvm::toString(value.takeError()));
    auto *obj = value->getAsObject();
    if (!obj || !obj->getObject("vocab") || !obj->getObject("normalization") ||
        !obj->getArray("special") || !obj->getInteger("limit"))
      throw std::runtime_error("Invalid ColBERTv2 tokenizer");
    limit = *obj->getInteger("limit");
    for (auto &kv : *obj->getObject("vocab"))
      vocab.emplace(kv.first.str(), kv.second.getAsInteger().value());
    for (auto &kv : *obj->getObject("normalization"))
      normal.emplace(kv.first.str(), kv.second.getAsString().value().str());
    for (auto &v : *obj->getArray("special")) {
      auto token = v.getAsString();
      if (!token || token->empty() || !vocab.count(token->str()))
        throw std::runtime_error("Invalid ColBERTv2 special token");
      specials.push_back(token->str());
    }
    skip.insert(vocab.at("[PAD]"));
    for (char c : std::string("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"))
      skip.insert(vocab.at(std::string(1, c)));
  }

  // Return the unpadded length, including both markers and the separator.
  size_t encode(const std::string &s, bool query,
                llvm::MutableArrayRef<int64_t> ids,
                llvm::MutableArrayRef<float> bias,
                llvm::MutableArrayRef<float> valid) const {
    const size_t n = ids.size();
    if (n < 3 || bias.size() != n || valid.size() != n)
      throw std::invalid_argument("Invalid ColBERTv2 input sizes");
    std::vector<int64_t> tokens{vocab.at("[CLS]"),
                                vocab.at(query ? "[unused0]" : "[unused1]")};
    std::string word;
    auto flush = [&] {
      wordPiece(word, tokens);
      word.clear();
    };
    for (size_t i = 0; i < s.size() && tokens.size() < n - 1;) {
      if (s[i] == '[') {
        auto match = std::find_if(
            specials.begin(), specials.end(), [&](const auto &special) {
              return s.compare(i, special.size(), special) == 0;
            });
        if (match != specials.end()) {
          flush();
          tokens.push_back(vocab.at(*match));
          i += match->size();
          continue;
        }
      }
      size_t end = next(s, i);
      auto c = s.substr(i, end - i);
      auto it = normal.find(c);
      for (char byte : it == normal.end() ? c : it->second) {
        if (byte == ' ')
          flush();
        else
          word += byte;
      }
      i = end;
    }
    flush();
    if (tokens.size() > n - 1)
      tokens.resize(n - 1);
    tokens.push_back(vocab.at("[SEP]"));
    for (size_t i = 0; i < n; ++i) {
      auto id = i < tokens.size() ? tokens[i] : vocab.at("[PAD]");
      // Augmented query positions participate in MaxSim, not attention keys.
      if (query && id == vocab.at("[PAD]"))
        id = vocab.at("[MASK]");
      ids[i] = id;
      bias[i] = i < tokens.size() ? 0.0f : -10000.0f;
      valid[i] = query || !skip.count(id);
    }
    return tokens.size();
  }
};

} // namespace buddy::runtime::colbertv2

#endif // BUDDY_MODELS_COLBERTV2_TOKENIZER_H

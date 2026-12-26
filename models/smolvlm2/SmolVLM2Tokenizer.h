//===- SmolVLM2Tokenizer.h - Prompt encoding and incremental decoding ===//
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

#ifndef BUDDY_MODELS_SMOLVLM2_TOKENIZER_H
#define BUDDY_MODELS_SMOLVLM2_TOKENIZER_H

#include "buddy/LLM/ByteLevelBPE.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include <algorithm>
#include <cstdint>
#include <regex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace buddy::runtime::smolvlm2 {

// SmolLM2 uses Digits followed by GPT-2 byte-level BPE. Keep merge ranks
// separate from token IDs; the snapshot also declares chat tokens separately.
class Tokenizer {
  std::unordered_map<std::string, int64_t> vocab;
  std::unordered_map<std::string, size_t> ranks;
  std::unordered_map<std::string, unsigned char> byteValues;
  std::vector<std::string> byId;
  const std::regex pieces{
      R"('s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z\x80-\xff]+| ?[^A-Za-z0-9\s\x80-\xff]+|\s+(?!\S)|\s+)"};

  void encode(const std::string &s, std::vector<int64_t> &ids) const {
    // Digits runs before ByteLevel. The whitespace lookahead must see an
    // end of span before each digit, so e.g. both spaces in "a  1" merge.
    auto begin = s.begin();
    while (begin != s.end()) {
      auto digit = std::find_if(begin, s.end(),
                                [](char c) { return c >= '0' && c <= '9'; });
      for (std::sregex_iterator it(begin, digit, pieces), end; it != end; ++it)
        encodePiece(it->str(), ids);
      if (digit == s.end())
        break;
      ids.push_back(
          vocab.at(byteLevelBPEAlphabet()[static_cast<unsigned char>(*digit)]));
      begin = digit + 1;
    }
  }

  void encodePiece(const std::string &piece, std::vector<int64_t> &ids) const {
    std::vector<std::string> words;
    for (unsigned char c : piece)
      words.push_back(byteLevelBPEAlphabet()[c]);
    while (words.size() > 1) {
      size_t best = ranks.size(), pos = 0;
      for (size_t i = 1; i < words.size(); ++i) {
        auto rank = ranks.find(words[i - 1] + " " + words[i]);
        if (rank != ranks.end() && rank->second < best) {
          best = rank->second;
          pos = i;
        }
      }
      if (!pos)
        break;
      words[pos - 1] += words[pos];
      words.erase(words.begin() + pos);
    }
    for (const auto &w : words)
      ids.push_back(vocab.at(w));
  }

public:
  Tokenizer(const std::string &path, size_t vocabSize) : byId(vocabSize) {
    auto buf = llvm::MemoryBuffer::getFile(path);
    if (!buf)
      throw std::runtime_error("Cannot open tokenizer.json");
    auto parsed = llvm::json::parse((*buf)->getBuffer());
    if (!parsed)
      throw std::runtime_error(llvm::toString(parsed.takeError()));
    auto *root = parsed->getAsObject();
    auto *model = root ? root->getObject("model") : nullptr;
    if (!model || !model->getObject("vocab") || !model->getArray("merges") ||
        !root->getArray("added_tokens"))
      throw std::runtime_error("Expected SmolVLM2 BPE tokenizer");
    for (const auto &e : *model->getObject("vocab")) {
      auto id = e.second.getAsInteger().value();
      vocab.emplace(e.first.str(), id);
      byId.at(id) = e.first.str();
    }
    for (const auto &e : *root->getArray("added_tokens")) {
      auto *obj = e.getAsObject();
      if (!obj)
        throw std::runtime_error("Invalid added token");
      auto id = obj->getInteger("id").value();
      vocab.emplace(obj->getString("content").value().str(), id);
      // Chat markers remain in the ID trace but have no visible text.
      if (obj->getBoolean("special").value_or(false))
        byId.at(id).clear();
    }
    for (const auto &e : *model->getArray("merges")) {
      const auto *pair = e.getAsArray();
      if (!pair || pair->size() != 2)
        throw std::runtime_error("Invalid BPE merge pair");
      ranks.emplace((*pair)[0].getAsString().value().str() + " " +
                        (*pair)[1].getAsString().value().str(),
                    ranks.size());
    }
    const auto &bytes = byteLevelBPEAlphabet();
    for (unsigned c = 0; c < bytes.size(); ++c)
      byteValues.emplace(bytes[c], static_cast<unsigned char>(c));
  }

  int64_t eos() const { return vocab.at("<end_of_utterance>"); }

  // The byte alphabet above uses only one- and two-byte UTF-8 code points.
  // The original UTF-8 sequence can span several generated token IDs.
  std::string decodeBytes(int token) const {
    const auto &piece = byId.at(token);
    std::string decoded;
    for (size_t i = 0; i < piece.size();) {
      size_t len = static_cast<unsigned char>(piece[i]) < 128 ? 1 : 2;
      decoded += static_cast<char>(byteValues.at(piece.substr(i, len)));
      i += len;
    }
    return decoded;
  }

  std::string decode(int token, std::string &pending, bool done) const {
    pending += decodeBytes(token);
    if (!llvm::json::isUTF8(pending)) {
      if (!done)
        return {};
      pending = llvm::json::fixUTF8(pending);
    }
    std::string delta;
    delta.swap(pending);
    return delta;
  }

  std::vector<int64_t> prompt(const std::string &s, size_t capacity) const {
    if (s.empty() || s.size() > capacity * 128 ||
        s.find("<image>") != std::string::npos)
      throw std::runtime_error(
          "Expected one plain text prompt after the image");
    std::vector<int64_t> ids{vocab.at("<|im_start|>")};
    encode("User:", ids);
    ids.push_back(vocab.at("<fake_token_around_image>"));
    ids.push_back(vocab.at("<global-img>"));
    if (ids.size() != 5)
      throw std::runtime_error("Unexpected SmolVLM2 image prefix");
    // The text graph inserts the projected features here.
    ids.push_back(vocab.at("<fake_token_around_image>"));
    encode(s, ids);
    ids.push_back(eos());
    encode("\nAssistant:", ids);
    if (ids.size() > capacity)
      throw std::runtime_error(
          "Prompt exceeds the compiled SmolVLM2 sequence length");
    return ids;
  }
};

} // namespace buddy::runtime::smolvlm2

#endif // BUDDY_MODELS_SMOLVLM2_TOKENIZER_H

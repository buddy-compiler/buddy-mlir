//===- KimiAudioTokenizer.h - Native tiktoken.model BPE tokenizer ---------===//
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

#ifndef BUDDY_RUNTIME_MODELS_KIMIAUDIOTOKENIZER_H
#define BUDDY_RUNTIME_MODELS_KIMIAUDIOTOKENIZER_H

#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace buddy::runtime::kimi {

class TiktokenBPE {
public:
  static constexpr int64_t kBosId = 151643;
  static constexpr int64_t kEosId = 151644;
  static constexpr int64_t kImMsgEndId = 151645;
  static constexpr int64_t kImUserStartId = 151646;
  static constexpr int64_t kImAssistantStartId = 151647;
  static constexpr int64_t kKimiaTextBlankId = 151666;
  static constexpr int64_t kKimiaTextEosId = 151667;
  static constexpr int64_t kPadId = 152063;
  static constexpr int64_t kTextVocabLimit = 152064;

  void load(const std::string &path) {
    std::ifstream in(path);
    if (!in)
      throw std::runtime_error("KimiAudioTokenizer: cannot open " + path);

    tokenToId_.clear();
    idToToken_.clear();
    std::string line;
    int64_t maxId = -1;
    while (std::getline(in, line)) {
      if (line.empty())
        continue;
      auto sp = line.find(' ');
      if (sp == std::string::npos)
        continue;
      std::string bytes = base64Decode(line.substr(0, sp));
      int64_t id = std::stoll(line.substr(sp + 1));
      tokenToId_[bytes] = id;
      if (id > maxId)
        maxId = id;
    }
    if (maxId < 0)
      throw std::runtime_error("KimiAudioTokenizer: empty tiktoken file: " +
                               path);
    idToToken_.resize(static_cast<size_t>(maxId + 1));
    for (const auto &kv : tokenToId_)
      idToToken_[static_cast<size_t>(kv.second)] = kv.first;

    specialToId_["[BOS]"] = kBosId;
    specialToId_["[EOS]"] = kEosId;
    specialToId_["<|im_msg_end|>"] = kImMsgEndId;
    specialToId_["<|im_user_msg_start|>"] = kImUserStartId;
    specialToId_["<|im_assistant_msg_start|>"] = kImAssistantStartId;
    specialToId_["<|im_kimia_text_blank|>"] = kKimiaTextBlankId;
    specialToId_["<|im_kimia_text_eos|>"] = kKimiaTextEosId;
  }

  /// Byte-level BPE encoding using exact tiktoken merge ranks.
  std::vector<int64_t> encode(const std::string &text) const {
    std::vector<int64_t> out;
    size_t pos = 0;
    while (pos < text.size()) {
      // Check for literal special tokens first.
      bool matchedSpecial = false;
      for (const auto &sp : specialToId_) {
        const auto &tok = sp.first;
        if (pos + tok.size() <= text.size() &&
            text.compare(pos, tok.size(), tok) == 0) {
          out.push_back(sp.second);
          pos += tok.size();
          matchedSpecial = true;
          break;
        }
      }
      if (matchedSpecial)
        continue;

      // Consume a chunk up to the next special token or whitespace boundary.
      size_t end = nextChunkEnd(text, pos);
      encodeChunkBpe(text.substr(pos, end - pos), out);
      pos = end;
    }
    return out;
  }

  std::string decode(const std::vector<int64_t> &ids) const {
    std::string out;
    for (int64_t id : ids) {
      if (id >= 0 && static_cast<size_t>(id) < idToToken_.size())
        out += idToToken_[static_cast<size_t>(id)];
    }
    return out;
  }

  std::string decodeOne(int64_t id) const {
    if (id >= 0 && static_cast<size_t>(id) < idToToken_.size())
      return idToToken_[static_cast<size_t>(id)];
    return "";
  }

private:
  std::unordered_map<std::string, int64_t> tokenToId_;
  std::vector<std::string> idToToken_;
  std::unordered_map<std::string, int64_t> specialToId_;

  size_t nextChunkEnd(const std::string &s, size_t start) const {
    // Simple word/space/punctuation segmentation approximating cl100k/tiktoken.
    size_t n = s.size();
    size_t i = start;
    auto isAsciiAlpha = [](unsigned char c) {
      return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    };
    auto isAsciiDigit = [](unsigned char c) { return c >= '0' && c <= '9'; };
    auto startsSpecial = [&](size_t p) {
      for (const auto &sp : specialToId_) {
        if (p + sp.first.size() <= n &&
            s.compare(p, sp.first.size(), sp.first) == 0)
          return true;
      }
      return false;
    };

    if (s[i] == ' ' && i + 1 < n && !startsSpecial(i + 1) &&
        (isAsciiAlpha(static_cast<unsigned char>(s[i + 1])) ||
         static_cast<unsigned char>(s[i + 1]) >= 0x80)) {
      ++i;
      while (i < n && !startsSpecial(i) &&
             (isAsciiAlpha(static_cast<unsigned char>(s[i])) ||
              static_cast<unsigned char>(s[i]) >= 0x80)) {
        ++i;
      }
      return i;
    }
    if (isAsciiAlpha(static_cast<unsigned char>(s[i])) ||
        static_cast<unsigned char>(s[i]) >= 0x80) {
      while (i < n && !startsSpecial(i) &&
             (isAsciiAlpha(static_cast<unsigned char>(s[i])) ||
              static_cast<unsigned char>(s[i]) >= 0x80)) {
        ++i;
      }
      return i;
    }
    if (isAsciiDigit(static_cast<unsigned char>(s[i]))) {
      return i + 1;
    }
    return i + 1;
  }

  void encodeChunkBpe(const std::string &chunk,
                      std::vector<int64_t> &out) const {
    if (chunk.empty())
      return;
    auto exact = tokenToId_.find(chunk);
    if (exact != tokenToId_.end()) {
      out.push_back(exact->second);
      return;
    }
    std::vector<std::string> parts;
    parts.reserve(chunk.size());
    for (unsigned char c : chunk)
      parts.emplace_back(1, static_cast<char>(c));

    while (parts.size() > 1) {
      int64_t bestRank = std::numeric_limits<int64_t>::max();
      size_t bestIdx = parts.size();
      for (size_t i = 0; i + 1 < parts.size(); ++i) {
        std::string merged = parts[i] + parts[i + 1];
        auto it = tokenToId_.find(merged);
        if (it != tokenToId_.end() && it->second < bestRank) {
          bestRank = it->second;
          bestIdx = i;
        }
      }
      if (bestIdx == parts.size())
        break;
      parts[bestIdx] += parts[bestIdx + 1];
      parts.erase(parts.begin() + static_cast<ptrdiff_t>(bestIdx + 1));
    }
    for (const auto &p : parts) {
      auto it = tokenToId_.find(p);
      if (it == tokenToId_.end())
        throw std::runtime_error(
            "KimiAudioTokenizer: byte token missing from vocab");
      out.push_back(it->second);
    }
  }

  static std::string base64Decode(const std::string &in) {
    static const int8_t kTable[256] = {
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, 62, -1, -1, -1, 63, 52, 53, 54, 55, 56, 57,
        58, 59, 60, 61, -1, -1, -1, -1, -1, -1, -1, 0,  1,  2,  3,  4,  5,  6,
        7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        25, -1, -1, -1, -1, -1, -1, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36,
        37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1};
    std::string out;
    out.reserve(in.size() * 3 / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
      if (kTable[c] == -1)
        break;
      val = (val << 6) + kTable[c];
      valb += 6;
      if (valb >= 0) {
        out.push_back(static_cast<char>((val >> valb) & 0xFF));
        valb -= 8;
      }
    }
    return out;
  }
};

} // namespace buddy::runtime::kimi

#endif // BUDDY_RUNTIME_MODELS_KIMIAUDIOTOKENIZER_H

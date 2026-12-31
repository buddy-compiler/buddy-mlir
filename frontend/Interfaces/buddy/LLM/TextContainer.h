//===- TextContainer.h ----------------------------------------------------===//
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
// Text container descriptor.
//
// TODO-LOW: Add a generic tokenizer.
//
//===----------------------------------------------------------------------===//

#ifndef FRONTEND_INTERFACES_BUDDY_LLM_TEXTCONTAINER
#define FRONTEND_INTERFACES_BUDDY_LLM_TEXTCONTAINER

#include "buddy/Core/Container.h"
#include "buddy/LLM/UnicodeData.h"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <new>
#include <stdexcept>
#include <unordered_map>

namespace buddy {

// Text container.
// - T represents the type of the elements.
// - N represents the number of dimensions.
template <typename T, size_t N> class Text : public MemRef<T, N> {
public:
  // Default Constructor.
  Text() : str(""), tokenCnt(0) {
    this->allocated = static_cast<T *>(malloc(InitialSize * sizeof(T)));
    if (!this->allocated) {
      throw std::bad_alloc();
    }
    this->aligned = this->allocated;
    this->sizes[0] = 1;
    this->sizes[1] = InitialSize;
    this->setStrides();
  };
  // Text Constructor with string.
  // This constructor initializes a Text object with the provided string.
  // The provided string is stored internally for tokenization and processing.
  Text(const std::string &str);
  // Bert Tokenizer
  // Tokenize an input string based on vocabulary and container size.
  // This function initializes the necessary memory references and sets up the
  // structure for storing tokenized data.
  // The vocabulary file is read to build a token-to-id map for efficient token
  // processing.
  // The input string is iterated character by character, and tokens are
  // extracted based on whitespace and punctuation.
  // Tokens are processed using the `processToken` function and stored in the
  // allocated memory.
  // Special tokens (e.g., [CLS] and [SEP]) are added at the beginning and end
  // of the tokenized sequence.
  void tokenizeBert(const std::string &vocab, size_t length, bool lower = true,
                    bool affix = false);
  // LLAMA Tokenizer
  // This function initializes the necessary memory references and sets up the
  // structure for storing tokenized data.
  // Different from the base tokenizer, this function implements the tokenize
  // by scoring the substring and select the best matching token.
  // Read the string at once, and replace all whitespace with a special
  // mark — thick underline.
  void tokenizeLlama(const std::string &vocab, size_t length);
  // Stable Diffusion Tokenizer
  // This function is designed for tokenizing input text for Stable Diffusion
  // models.
  void tokenizeStableDiffusion(const std::string &vocab, size_t length);
  // DeepSeekR1 Tokenizer
  // Encode text without adding a conversation template.
  // Throws std::length_error if the token sequence exceeds length.
  void tokenizeDeepSeekR1(const std::string &vocab, size_t length);
  // Qwen3 Tokenizer
  // This function is designed for tokenizing input text for Qwen3 models.
  void tokenizeQwen3(const std::string &vocab, size_t length);
  // Qwen3-VL Tokenizer
  // Tokenizes the free-form prompt text with the same byte-level BPE encoder
  // as tokenizeQwen3(), and wraps it in the fixed single-image chat-template
  // scaffold: <|im_start|>user\n<|vision_start|>{numImageTokens x
  // <|image_pad|>}<|vision_end|>{prompt}<|im_end|>\n<|im_start|>assistant\n
  void tokenizeQwen3VL(const std::string &vocab, size_t length,
                       size_t numImageTokens);
  // Qwen4 Tokenizer
  // Encodes each turn's text with the Qwen4 byte-level BPE tokenizer and
  // wraps it in the Qwen4 chat scaffold:
  // <|im_start|>system\nReasoning effort is set to
  // {effort}.<|im_end|>\n[<|im_start|>system\n{systemPrompt}<|im_end|>\n]
  // <|im_start|>user\n{prompt}<|im_end|>\n
  // <|im_start|>assistant\n<think>, followed by </think> when the effort is
  // "off" (no reasoning). The optional system prompt is its own turn after
  // the reasoning effort turn, empty: no turn. `reasoningEffort`: "off",
  // "low", "high", "xhigh". An invalid effort, a prompt of more than
  // `length` tokens or one the vocabulary cannot encode throws, and the
  // container keeps its tokens.
  void tokenizeQwen4(const std::string &vocab, size_t length,
                     const std::string &reasoningEffort = "off",
                     const std::string &systemPrompt = "");
  // Gemma4 Tokenizer
  // This function is designed for tokenizing input text for Gemma4 models.
  // Uses SentencePiece-style BPE with '▁' as the space replacement character.
  void tokenizeGemma4(const std::string &vocab, size_t length);

  // Revert the ids into tokens.
  // This function initializes the conversion from Text memref to a string.
  // Tokens are identified by ids and thick underlines are replaced with
  // whitespaces.
  std::string revertLlama();
  std::string revertWhisper();
  std::string revertDeepSeekR1();
  std::string revertQwen3();
  // The byte-level BPE decoding of revertQwen3(), up to Qwen4's
  // <|endoftext|> (248044).
  std::string revertQwen4();
  std::string revertGemma4();

  // Get sequence length
  size_t getTokenCnt() { return this->tokenCnt; }
  // Set sequence length
  void setTokenCnt(size_t cnt) { this->tokenCnt = cnt; }
  // Get the token string by index
  std::string getStr(size_t idx) {
    std::string str = this->idToTokenVec[idx];
    return str;
  }
  // Append token index.
  void appendTokenIdx(size_t idx) {
    if (tokenCnt >= this->getSize()) {
      resize();
    }
    this->aligned[tokenCnt++] = idx;
  }
  // Load vocab into class
  void loadVocab(const std::string &token);

private:
  // Check if a char is component of multi-bytes string.
  // Using lookup table to determine the number of bytes of a character.
  // If the number of bytes is 1, return false(0), otherwise return the
  // number of bytes.
  int isMutiBytesChar(char s) {
    const size_t lookup[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
    int8_t highbits = static_cast<uint8_t>(s) >> 4;
    if (lookup[highbits] == 1) {
      return 0;
    } else
      return lookup[highbits];
  }
  // Replace all " " with "▁"
  std::string replaceAllSpace(const std::string &str) {
    std::string res;
    int index = 0;
    std::string replace = "▁";
    res.append(replace);
    for (char c : str) {
      if (c != ' ') {
        res.push_back(c);
      }
      if (c == ' ' && (index == 0 || str[index - 1] != ' ')) {
        res.append(replace);
      }
      index++;
    }
    return res;
  }

  static const size_t InitialSize = 10;

  // Resizes the allocated memory for the array by doubling its size.
  // This method uses realloc to expand the memory block, aiming to
  // accommodate more elements without losing the existing data.
  // TODO: improve this method.
  void resize() {
    size_t size = this->getSize() * 2;
    this->allocated =
        static_cast<T *>(realloc(this->allocated, size * sizeof(T)));
    this->aligned = this->allocated;
    this->sizes[1] = size;
    this->setStrides();
  }

  unsigned char revert_single_bpe_char(unsigned int code);

  // Converts the input raw string into a BPE-encoded string (handles spaces,
  // newlines, and multi-byte characters)
  std::string bytes_to_bpe_string(const std::string &input);

  // The token ids of `text` (raw UTF-8) by the DP longest-match search over
  // its byte-level BPE string that tokenizeQwen3() uses; the vocabulary must
  // be loaded. Bytes the vocabulary cannot cover are dropped.
  std::vector<size_t> encodeBpeDP(const std::string &text);
  // The class of a code point (UnicodeData.h).
  static unicode::CharClass charClass(uint32_t cp);
  // The pieces of `text` (UTF-8) that encodeBpe encodes one by one, as the
  // offsets of their ends: the split of the "pre_tokenizer" of Qwen4's
  // tokenizer.json,
  //   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N}
  //   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
  // A byte that is not part of a UTF-8 character counts as a character of
  // class Other.
  static std::vector<size_t> splitQwen4Pieces(const std::string &text);
  // The token ids of `text` (raw UTF-8) by byte-level BPE, as HF tokenizers
  // computes them; the vocabulary must be loaded. The ids from firstSpecial on
  // are special tokens, recognized in the text; the others are in the order of
  // their merges, so the id of a token is also the rank of its merge. Throws
  // std::runtime_error when the vocabulary has no token for a byte.
  std::vector<size_t> encodeBpe(const std::string &text, size_t firstSpecial);
  // The id of a byte-level BPE string that is a token but no special one, else
  // noToken.
  size_t findBpe(const std::string &token, size_t firstSpecial) const;
  static constexpr size_t noToken = -1;
  // The byte-level BPE string `bpe` with the pair of the lowest rank merged
  // until no pair has one: where each token starts, then the size of `bpe`.
  // rank(begin, middle, end) is that of merging the tokens at begin and middle,
  // noToken for a pair without a merge.
  template <typename Rank>
  static std::vector<size_t> mergeBpe(const std::string &bpe, Rank rank);
  // Where the merge that gives token `id` splits it, 0 if it has none. The
  // vocabulary does not list the merges; those of tokenizer.json are the pairs
  // that merging the text of a token leaves when the token itself is not used.
  // A few tokens are left in more than two parts: they have no merge.
  size_t splitBpe(size_t id, size_t firstSpecial) const;
  // The ids of the Qwen4 chat scaffold around `str` into `ids`
  // (tokenizeQwen4); throws if they need more than `length`.
  void encodeQwen4(std::vector<size_t> &ids, const std::string &reasoningEffort,
                   size_t length, const std::string &systemPrompt);
  // Decodes token ids to UTF-8 by the byte-level BPE mapping, stopping at
  // the id `stopId`.
  std::string decodeBpe(int stopId);

  // Process a token and store its corresponding value in the container.
  // This function takes a token as input and find its corresponding value in
  // the token-to-id map.
  // The option affix decides if function tokenize string by affix.
  // The longest string matching strategy is adopted for word segmentation using
  // root affixes. If the root affix method is not used, the function adopt the
  // following strategy: If the token exists in the map, the corresponding value
  // is stored in the container at the current token count index. If the token
  // is not found in the map, the value 100 (corresponding to the unknown token
  // [UKN]) is stored in the container. Finally, the token count is incremented.
  void processToken(const std::string &token, size_t &tokenCnt,
                    bool affix = false);
  void tokenizeWithAffix(const std::string &token, size_t &tokenCnt);
  std::string findLongestSubToken(const std::string &token, size_t start);
  void assignTokenId(const std::string &token, size_t &tokenCnt);
  void assignTokenIdSD(const std::string &token, size_t &tokenCnt);
  // [UNK] NLP Padding Marker
  int pad;
  // [UNK] NLP Unknown Marker
  int unk;
  // [CLS] NLP Classification Marker
  int cls;
  // [SEP] NLP Separator Marker
  int sep;
  // [BOS] NLP Begin of Sentence Marker
  int bos;
  // [EOS] NLP End of Sentence Marker
  int eos;
  // The maximum number of input characters that can be accepted in one word.
  size_t maxInputChars = 200;
  // The string member of the text container.
  std::string str;
  // Token-ID map holds the given vocabulary.
  // Since the map is only used for quick lookups and not iterating through it
  // in a specific order, using `std::unordered_map` for faster lookups.
  std::unordered_map<std::string, size_t> tokenToIdMap;
  // ID-Token vector holds the given vocabulary.
  // It is faster to find elements by index.
  std::vector<std::string> idToTokenVec;
  // Record token count (none before a tokenization).
  size_t tokenCnt = 0;
};

// Text Constructor with string.
template <typename T, size_t N>
Text<T, N>::Text(const std::string &str) : MemRef<T, N>(), str(str) {}

// LLaMA Tokenizer
template <typename T, size_t N>
void Text<T, N>::tokenizeLlama(const std::string &vocab, size_t length) {
  // Initialize MemRef container members.
  this->offset = 0;
  this->sizes[0] = 1;
  this->sizes[1] = length;
  this->setStrides();
  size_t size = this->product(this->sizes);
  this->allocated = (T *)malloc(sizeof(T) * size);
  this->aligned = this->allocated;
  this->unk = 0;
  this->cls = 1;
  this->sep = 2;
  this->pad = 2;
  // Load Vocab
  loadVocab(vocab);
  str = replaceAllSpace(str);

  int len = str.length();
  std::vector<size_t> res;
  std::vector<float> score(len + 1, 0);
  std::vector<size_t> prev(len + 1, 0);
  // Reserve space for the results.
  res.reserve(len);

  // Forward pass
  // Use dynamic programming as the main algorithm to adapt the longest
  // charactors.
  for (int i = 0; i < len; i++) {
    for (int sub_len = 1; sub_len <= len - i; sub_len++) {
      auto iter_start = str.begin() + i;
      auto iter_end = iter_start + sub_len;
      auto token = tokenToIdMap.find(std::string(iter_start, iter_end));
      if (token != tokenToIdMap.end()) {
        int token_score = sub_len * sub_len;
        int local_score = score[i] + token_score;
        int next = i + sub_len;
        if (score[next] < local_score) {
          score[next] = local_score;
          prev[next] = token->second;
        }
      }
    }
  }
  // Backward pass
  int i = len;
  while (i > 0) {
    size_t token_id = prev[i];
    res.push_back(token_id);
    i -= idToTokenVec[token_id].length();
  }

  this->aligned[0] = cls;
  tokenCnt = 1;
  // Directly fill this->aligned in reverse order.
  for (auto it = res.rbegin(); it != res.rend(); ++it) {
    this->aligned[tokenCnt++] = *it;
  }

  for (size_t i = tokenCnt; i < length; i++) {
    this->aligned[i] = pad;
  }
}

// Bert Tokenizer
template <typename T, size_t N>
void Text<T, N>::tokenizeBert(const std::string &vocab, size_t length,
                              bool lower, bool affix) {
  // Initialize MemRef container members.
  this->offset = 0;
  this->sizes[0] = 1;
  this->sizes[1] = length;
  this->setStrides();
  size_t size = this->product(this->sizes);
  this->allocated = (T *)malloc(sizeof(T) * size);
  this->aligned = this->allocated;
  this->pad = 102;
  this->unk = 100;
  this->cls = 101;
  this->sep = 102;
  loadVocab(vocab);
  // Tokenize string and convert to MemRef container object.
  // Mark the beginning of our token.
  this->aligned[0] = cls;
  tokenCnt = 1;
  std::string token;
  for (size_t i = 0; i < str.size(); i++) {
    char s = str[i];
    if (lower) {
      s = tolower(s);
    }
    if (isspace(s) || ispunct(s) || isMutiBytesChar(s)) {
      if (!token.empty()) {
        processToken(token, tokenCnt, affix);
        token.clear();
      }
      if (ispunct(s)) {
        token = s;
        processToken(token, tokenCnt, false);
        token.clear();
      }
      if (int bytes = isMutiBytesChar(s)) {
        token.append(str, i, bytes);
        // If it doesn't divide by affix, divide the Chinese words one by one.
        if (!affix) {
          processToken(token, tokenCnt, false);
          token.clear();
        }
        i += bytes - 1;
      }
    } else {
      token += s;
    }
  }

  // Parse the last token if exists.
  if (!token.empty()) {
    processToken(token, tokenCnt, affix);
  }

  // Mark the end of token stream.
  this->aligned[tokenCnt++] = sep;
  // Padding the rest text container.
  for (size_t i = tokenCnt; i < length; i++) {
    this->aligned[i] = pad;
  }
}

// StableDiffusion Tokenizer
template <typename T, size_t N>
void Text<T, N>::tokenizeStableDiffusion(const std::string &vocab,
                                         size_t length) {
  // Initialize MemRef container members.
  this->offset = 0;
  this->sizes[0] = 1;
  this->sizes[1] = length;
  this->setStrides();
  size_t size = this->product(this->sizes);
  this->allocated = (T *)malloc(sizeof(T) * size);
  this->aligned = this->allocated;
  this->pad = 0;
  this->unk = 49407;
  this->bos = 49406;
  this->eos = 49407;
  loadVocab(vocab);
  // Tokenize string and convert to MemRef container object.
  // Mark the beginning of our token.
  this->aligned[0] = bos;
  tokenCnt = 1;
  std::string token;

  for (size_t i = 0; i < str.size(); ++i) {
    char c = tolower(str[i]);
    // Special match cases
    if (str.substr(i, 15) == "<|startoftext|>" ||
        str.substr(i, 13) == "<|endoftext|>") {
      if (!token.empty()) {
        assignTokenIdSD(token, tokenCnt);
        token.clear();
      }
      size_t len = (str.substr(i, 15) == "<|startoftext|>") ? 15 : 13;
      assignTokenIdSD(str.substr(i, len), tokenCnt);
      i += len - 1;
    }
    // Handle contractions
    else if (c == '\'' &&
             (str.substr(i, 2) == "'s" || str.substr(i, 2) == "'t" ||
              str.substr(i, 3) == "'re" || str.substr(i, 3) == "'ve" ||
              str.substr(i, 2) == "'m" || str.substr(i, 3) == "'ll" ||
              str.substr(i, 2) == "'d")) {
      if (!token.empty()) {
        assignTokenIdSD(token, tokenCnt);
        token.clear();
      }
      size_t len = (str.substr(i, 3) == "'re" || str.substr(i, 3) == "'ve" ||
                    str.substr(i, 3) == "'ll")
                       ? 3
                       : 2;
      assignTokenIdSD(str.substr(i, len), tokenCnt);
      i += len - 1;
    }
    // Handle letters
    else if (std::isalpha(static_cast<unsigned char>(c))) {
      token += c;
    }
    // Handle digits
    else if (std::isdigit(static_cast<unsigned char>(c))) {
      token += c;
    }
    // Handle other characters
    else {
      if (!token.empty()) {
        assignTokenIdSD(token, tokenCnt);
        token.clear();
      }
      token += c;
      if (token != " ")
        assignTokenIdSD(token, tokenCnt);
      token.clear();
    }
  }
  // Parse the last token if exists.
  if (!token.empty()) {
    assignTokenIdSD(token, tokenCnt);
  }

  // Mark the end of token stream.
  this->aligned[tokenCnt++] = eos;
  // Padding the rest text container.
  for (size_t i = tokenCnt; i < length; i++) {
    this->aligned[i] = pad;
  }
}

// DeepSeekR1 Tokenizer
template <typename T, size_t N>
void Text<T, N>::tokenizeDeepSeekR1(const std::string &vocab, size_t length) {
  // Initialize MemRef container members.
  this->offset = 0;
  this->sizes[0] = 1;
  this->sizes[1] = length;
  this->setStrides();
  size_t size = this->product(this->sizes);
  this->allocated = (T *)malloc(sizeof(T) * size);
  this->aligned = this->allocated;
  this->bos = 151646;
  this->eos = 151643;
  this->pad = 151643;
  tokenCnt = 0;

  // Load Vocab
  loadVocab(vocab);

  // Replace space with Ġ.
  std::string strWithoutSpace;
  std::string replace = "Ġ";
  for (int i = 0; i < (int)str.size(); i++) {
    if (str[i] != ' ')
      strWithoutSpace.push_back(str[i]);
    if (str[i] == ' ' && str[i - 1] != ' ')
      strWithoutSpace.append(replace);
  }

  int len = strWithoutSpace.length();
  std::vector<size_t> res;
  std::vector<float> score(len + 1, 0);
  std::vector<size_t> prev(len + 1, 0);
  // Reserve space for the results.
  res.reserve(len);

  // Forward pass
  // Use dynamic programming as the main algorithm to adapt the longest
  // charactors.
  for (int i = 0; i < len; i++) {
    for (int sub_len = 1; sub_len <= len - i; sub_len++) {
      auto iter_start = strWithoutSpace.begin() + i;
      auto iter_end = iter_start + sub_len;
      auto token = tokenToIdMap.find(std::string(iter_start, iter_end));
      if (token != tokenToIdMap.end()) {
        int token_score = sub_len * sub_len;
        int local_score = score[i] + token_score;
        int next = i + sub_len;
        if (score[next] < local_score) {
          score[next] = local_score;
          prev[next] = token->second;
        }
      }
    }
  }
  // Backward pass
  int i = len;
  while (i > 0) {
    size_t token_id = prev[i];
    res.push_back(token_id);
    i -= idToTokenVec[token_id].length();
  }

  if (res.size() > length)
    throw std::length_error("DeepSeek R1 text exceeds token capacity");

  // Directly fill this->aligned in reverse order.
  for (auto it = res.rbegin(); it != res.rend(); ++it) {
    this->aligned[tokenCnt++] = *it;
  }

  for (size_t i = tokenCnt; i < length; i++) {
    this->aligned[i] = pad;
  }
}

// Qwen3 Tokenizer
template <typename T, size_t N>
void Text<T, N>::tokenizeQwen3(const std::string &vocab, size_t length) {
  // 1. Initialize container members
  this->offset = 0;
  this->sizes[0] = 1;
  this->sizes[1] = length;
  this->setStrides();
  size_t size = this->product(this->sizes);
  this->allocated = (T *)malloc(sizeof(T) * size);
  this->aligned = this->allocated;

  // Standard Special Token IDs for the Qwen series
  this->bos = 151644;
  this->eos = 151645;
  this->pad = 151643;
  const int userToken = 872;
  const int assistantToken = 77091;
  const int newlineToken = 198;

  tokenCnt = 0;
  this->aligned[tokenCnt++] = bos;
  this->aligned[tokenCnt++] = userToken;
  this->aligned[tokenCnt++] = newlineToken;

  // 2. Load the vocabulary
  loadVocab(vocab);

  // 3. The byte-level BPE string of the prompt (e.g. "你好 😊" becomes
  // "ä½ å¥½ðŁĺĬ"), split by the DP longest-match search (encodeBpeDP)
  std::vector<size_t> res = encodeBpeDP(this->str);

  // 4. Fill in results
  for (size_t id : res) {
    if (tokenCnt < length - 5) { // Reserve space for the termination sequence
      this->aligned[tokenCnt++] = id;
    }
  }

  // 5. Append Assistant Prompt tokens
  this->aligned[tokenCnt++] = eos;
  this->aligned[tokenCnt++] = newlineToken;
  this->aligned[tokenCnt++] = bos;
  this->aligned[tokenCnt++] = assistantToken;
  this->aligned[tokenCnt++] = newlineToken;

  // 6. Padding
  for (size_t i = tokenCnt; i < length; i++) {
    this->aligned[i] = pad;
  }
}

// Qwen3-VL Tokenizer
template <typename T, size_t N>
void Text<T, N>::tokenizeQwen3VL(const std::string &vocab, size_t length,
                                 size_t numImageTokens) {
  // 1. Initialize container members.
  this->offset = 0;
  this->sizes[0] = 1;
  this->sizes[1] = length;
  this->setStrides();
  size_t size = this->product(this->sizes);
  this->allocated = (T *)malloc(sizeof(T) * size);
  this->aligned = this->allocated;

  // Qwen3-VL special token IDs (shared with the Qwen3 text vocabulary).
  this->bos = 151644; // <|im_start|>
  this->eos = 151645; // <|im_end|>
  this->pad = 151643;
  const int userToken = 872;        // "user"
  const int assistantToken = 77091; // "assistant"
  const int newlineToken = 198;     // "\n"
  const int visionStartToken = 151652;
  const int visionEndToken = 151653;
  const int imagePadToken = 151655;

  tokenCnt = 0;
  // Header: <|im_start|>user\n<|vision_start|>
  this->aligned[tokenCnt++] = bos;
  this->aligned[tokenCnt++] = userToken;
  this->aligned[tokenCnt++] = newlineToken;
  this->aligned[tokenCnt++] = visionStartToken;

  // Single fixed-grid image block: numImageTokens x <|image_pad|>, followed
  // by <|vision_end|>. The grid is pinned at compile time, so this count is
  // a model constant, not something derived from the query.
  for (size_t i = 0; i < numImageTokens && tokenCnt < length; i++)
    this->aligned[tokenCnt++] = imagePadToken;
  if (tokenCnt < length)
    this->aligned[tokenCnt++] = visionEndToken;

  // 2. Load the vocabulary.
  loadVocab(vocab);

  // 3. Convert the raw UTF-8 prompt to a BPE-encoded string.
  std::string bpeEncodedStr = this->bytes_to_bpe_string(this->str);

  // 4. Tokenize the prompt text with the same DP longest-match BPE search
  // used by tokenizeQwen3().
  int n = bpeEncodedStr.length();
  std::vector<float> score(n + 1, -1e10);
  std::vector<size_t> prev_token_id(n + 1, 0);
  std::vector<int> prev_pos(n + 1, 0);
  score[0] = 0;

  for (int i = 0; i < n; i++) {
    if (score[i] < -1e9)
      continue;
    for (int sub_len = 1; sub_len <= std::min(64, n - i); sub_len++) {
      std::string sub = bpeEncodedStr.substr(i, sub_len);
      auto it = tokenToIdMap.find(sub);
      if (it != tokenToIdMap.end()) {
        float token_score = (float)sub_len * sub_len;
        float current_score = score[i] + token_score;
        int next_idx = i + sub_len;
        if (current_score > score[next_idx]) {
          score[next_idx] = current_score;
          prev_token_id[next_idx] = it->second;
          prev_pos[next_idx] = i;
        }
      }
    }
  }

  std::vector<size_t> res;
  int curr = n;
  while (curr > 0) {
    if (score[curr] < -1e9) {
      curr--;
      continue;
    }
    res.push_back(prev_token_id[curr]);
    curr = prev_pos[curr];
  }

  // 5. Fill in the prompt tokens (reverse the backward pass), reserving room
  // for the closing scaffold.
  for (auto it = res.rbegin(); it != res.rend(); ++it) {
    if (tokenCnt < length - 5) {
      this->aligned[tokenCnt++] = *it;
    }
  }

  // 6. Tail: <|im_end|>\n<|im_start|>assistant\n
  this->aligned[tokenCnt++] = eos;
  this->aligned[tokenCnt++] = newlineToken;
  this->aligned[tokenCnt++] = bos;
  this->aligned[tokenCnt++] = assistantToken;
  this->aligned[tokenCnt++] = newlineToken;

  // 7. Padding.
  for (size_t i = tokenCnt; i < length; i++) {
    this->aligned[i] = pad;
  }
}

template <typename T, size_t N>
std::string Text<T, N>::bytes_to_bpe_string(const std::string &input) {
  // Byte-to-BPE character mapping logic (strictly corresponds to Python's
  // bytes_to_unicode)
  auto get_byte_to_unicode = [](unsigned char b) -> std::string {
    static const std::unordered_map<unsigned char, std::string> b2u = []() {
      std::unordered_map<unsigned char, std::string> m;
      auto bytes_to_unicode_map = [](unsigned char b) -> unsigned int {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174))
          return b;
        static const std::vector<unsigned char> bs = []() {
          std::vector<unsigned char> res;
          for (int b = 0; b < 256; b++)
            if (!((b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
                  (b >= 174 && b <= 255)))
              res.push_back(b);
          return res;
        }();
        for (size_t i = 0; i < bs.size(); i++)
          if (bs[i] == b)
            return 256 + i;
        return b;
      };

      for (int i = 0; i < 256; i++) {
        unsigned int code = bytes_to_unicode_map(i);
        // Convert the code point to a UTF-8 string
        std::string utf8_char;
        if (code < 0x80)
          utf8_char += (char)code;
        else {
          utf8_char += (char)(0xC0 | (code >> 6));
          utf8_char += (char)(0x80 | (code & 0x3F));
        }
        m[i] = utf8_char;
      }
      return m;
    }();
    return b2u.at(b);
  };

  std::string result;
  for (unsigned char b : input) {
    result += get_byte_to_unicode(b);
  }
  return result;
}

// The revert function is used to convert the tokenized sequence back to a
// full string.
template <typename T, size_t N> std::string Text<T, N>::revertLlama() {
  std::string dst;

  const int PAD_ID = 0;
  const int CLS_ID = 1;
  const int SEP_ID = 2;

  for (size_t i = 0; i < this->tokenCnt; i++) {
    int id = this->aligned[i];
    if (id == PAD_ID || id == CLS_ID)
      continue;
    if (id == SEP_ID)
      break;
    // Replace each "▁" with a space.
    std::string token = this->idToTokenVec[id];
    size_t pos = token.find("▁");
    while (pos != std::string::npos) {
      token.replace(pos, 3, " ");
      pos = token.find("▁", pos + 1);
    }
    dst.append(token);
  }
  if (dst[0] == ' ') {
    dst.erase(0, 1);
  }
  return dst;
}

template <typename T, size_t N> std::string Text<T, N>::revertWhisper() {
  std::string dst;

  const int PAD_ID = 50257;
  const int CLS_ID = 50258;
  const int SEP_ID = 50257;
  const int TRAN_ID = 50359;
  const int NOTIMESTAMPS_ID = 50363;

  for (size_t i = 0; i < this->tokenCnt; i++) {
    int id = this->aligned[i];
    // pad / start / type timestamps / language
    if (id == PAD_ID || id == CLS_ID || id == TRAN_ID ||
        id == NOTIMESTAMPS_ID || (id >= 50259 && id <= 50357))
      continue;
    if (id == SEP_ID)
      break;
    // Replace each "▁" with a space.
    std::string token = this->idToTokenVec[id];
    size_t pos = token.find("Ġ");
    while (pos != std::string::npos) {
      token.replace(pos, 2, " ");
      pos = token.find("Ġ", pos + 1);
    }
    dst.append(token);
  }
  if (dst[0] == ' ') {
    dst.erase(0, 1);
  }
  return dst;
}

template <typename T, size_t N> std::string Text<T, N>::revertDeepSeekR1() {
  // DeepSeek R1 Distill uses Qwen's byte-level BPE tokenizer.
  // Reuse the same BPE-to-byte decoding logic as revertQwen3().
  return revertQwen3();
}

template <typename T, size_t N> std::string Text<T, N>::revertQwen3() {
  std::string dst = decodeBpe(151643); // <|endoftext|>
  // Remove leading space if present
  if (!dst.empty() && (unsigned char)dst[0] == 32) {
    dst.erase(0, 1);
  }
  return dst;
}

template <typename T, size_t N>
std::vector<size_t> Text<T, N>::encodeBpeDP(const std::string &text) {
  const std::string bpe = this->bytes_to_bpe_string(text);
  const int n = bpe.length();
  std::vector<float> score(n + 1, -1e10);
  std::vector<size_t> prevTokenId(n + 1, 0);
  std::vector<int> prevPos(n + 1, 0);
  score[0] = 0;
  for (int i = 0; i < n; i++) {
    if (score[i] < -1e9)
      continue;
    for (int subLen = 1; subLen <= std::min(64, n - i); subLen++) {
      auto it = tokenToIdMap.find(bpe.substr(i, subLen));
      if (it == tokenToIdMap.end())
        continue;
      const float current = score[i] + (float)subLen * subLen;
      if (current > score[i + subLen]) {
        score[i + subLen] = current;
        prevTokenId[i + subLen] = it->second;
        prevPos[i + subLen] = i;
      }
    }
  }
  std::vector<size_t> res;
  for (int curr = n; curr > 0;) {
    if (score[curr] < -1e9) {
      curr--; // uncovered: dropped
      continue;
    }
    res.push_back(prevTokenId[curr]);
    curr = prevPos[curr];
  }
  return std::vector<size_t>(res.rbegin(), res.rend());
}

template <typename T, size_t N>
size_t Text<T, N>::findBpe(const std::string &token,
                           size_t firstSpecial) const {
  auto it = tokenToIdMap.find(token);
  return it == tokenToIdMap.end() || it->second >= firstSpecial ? noToken
                                                                : it->second;
}

template <typename T, size_t N>
template <typename Rank>
std::vector<size_t> Text<T, N>::mergeBpe(const std::string &bpe, Rank rank) {
  // The start of each token, and the rank of its merge with the next one
  std::vector<size_t> begins, ranks;
  // a byte is one character of one or two UTF-8 bytes
  for (size_t i = 0; i < bpe.size();
       i += static_cast<unsigned char>(bpe[i]) < 0x80 ? 1 : 2)
    begins.push_back(i);
  begins.push_back(bpe.size());
  auto rankOf = [&](size_t i) {
    return i + 2 < begins.size() ? rank(begins[i], begins[i + 1], begins[i + 2])
                                 : noToken;
  };
  for (size_t i = 0; i < begins.size(); i++)
    ranks.push_back(rankOf(i));
  while (true) {
    // the first of the pairs of the lowest rank
    const size_t i =
        std::min_element(ranks.begin(), ranks.end()) - ranks.begin();
    if (ranks[i] == noToken)
      return begins;
    begins.erase(begins.begin() + i + 1);
    ranks.erase(ranks.begin() + i + 1);
    ranks[i] = rankOf(i);
    if (i > 0)
      ranks[i - 1] = rankOf(i - 1);
  }
}

template <typename T, size_t N>
size_t Text<T, N>::splitBpe(size_t id, size_t firstSpecial) const {
  const std::string &token = idToTokenVec[id];
  const std::vector<size_t> begins =
      mergeBpe(token, [&](size_t begin, size_t, size_t end) {
        const size_t merged =
            findBpe(token.substr(begin, end - begin), firstSpecial);
        return merged == id ? noToken : merged;
      });
  return begins.size() == 3 ? begins[1] : 0;
}

template <typename T, size_t N>
unicode::CharClass Text<T, N>::charClass(uint32_t cp) {
  const auto *r = std::upper_bound(
      std::begin(unicode::charRanges), std::end(unicode::charRanges), cp,
      [](uint32_t c, const unicode::CharRange &x) { return c < x.first; });
  if (r == std::begin(unicode::charRanges) || cp > (--r)->last)
    return unicode::CharClass::Other;
  return r->cls;
}

template <typename T, size_t N>
std::vector<size_t> Text<T, N>::splitQwen4Pieces(const std::string &text) {
  using unicode::CharClass;
  struct Char {
    uint32_t cp;
    CharClass cls;
    size_t end;
  };
  std::vector<Char> chars;
  for (size_t i = 0; i < text.size();) {
    const auto lead = static_cast<unsigned char>(text[i]);
    size_t size = lead < 0x80   ? 1
                  : lead < 0xC0 ? 0
                  : lead < 0xE0 ? 2
                  : lead < 0xF0 ? 3
                  : lead < 0xF8 ? 4
                                : 0;
    uint32_t cp = size == 1 ? lead : lead & (0x7F >> size);
    bool valid = size != 0 && i + size <= text.size();
    for (size_t j = 1; valid && j < size; j++) {
      const auto byte = static_cast<unsigned char>(text[i + j]);
      valid = (byte & 0xC0) == 0x80;
      cp = cp << 6 | (byte & 0x3F);
    }
    if (!valid)
      size = 1;
    i += size;
    chars.push_back(
        {valid ? cp : 0xFFFD, valid ? charClass(cp) : CharClass::Other, i});
  }

  const size_t n = chars.size();
  auto is = [&](size_t i, CharClass cls) {
    return i < n && chars[i].cls == cls;
  };
  auto isNewline = [&](size_t i) {
    return i < n && (chars[i].cp == '\r' || chars[i].cp == '\n');
  };
  // The first position from i on that is not of class cls
  auto skip = [&](size_t i, CharClass cls) {
    while (is(i, cls))
      i++;
    return i;
  };
  auto lower = [&](size_t i) -> uint32_t {
    if (i >= n)
      return 0;
    const uint32_t cp = chars[i].cp;
    // U+017F (long s) matches s in a case-insensitive expression
    return cp >= 'A' && cp <= 'Z' ? cp + 32 : cp == 0x17F ? 's' : cp;
  };
  auto contraction = [&](size_t i) -> size_t {
    if (chars[i].cp != '\'')
      return 0;
    const uint32_t a = lower(i + 1), b = lower(i + 2);
    if (a == 's' || a == 't' || a == 'm' || a == 'd')
      return 2;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') ||
        (a == 'l' && b == 'l'))
      return 3;
    return 0;
  };

  std::vector<size_t> ends;
  for (size_t i = 0; i < n;) {
    size_t end;
    if (size_t size = contraction(i)) {
      end = i + size;
    } else if (is(i, CharClass::Letter) ||
               (!is(i, CharClass::Number) && !isNewline(i) &&
                is(i + 1, CharClass::Letter))) {
      end = skip(i + 1, CharClass::Letter);
    } else if (is(i, CharClass::Number)) {
      end = i + 1;
    } else if (is(i, CharClass::Other) ||
               (chars[i].cp == ' ' && is(i + 1, CharClass::Other))) {
      end = skip(i + 1, CharClass::Other);
      while (isNewline(end))
        end++;
    } else {
      // Spaces: up to the last line break among them, else all but the one
      // before the next word
      const size_t stop = skip(i, CharClass::Space);
      end = stop;
      while (end > i && !isNewline(end - 1))
        end--;
      if (end == i)
        end = stop < n && stop - i > 1 ? stop - 1 : stop;
    }
    ends.push_back(chars[end - 1].end);
    i = end;
  }
  return ends;
}

template <typename T, size_t N>
std::vector<size_t> Text<T, N>::encodeBpe(const std::string &text,
                                          size_t firstSpecial) {
  std::vector<size_t> ids;
  std::unordered_map<size_t, size_t> splits; // splitBpe of the tokens met
  auto encodePiece = [&](const std::string &piece) {
    const std::string bpe = this->bytes_to_bpe_string(piece);
    // A whole piece that is a token needs no merges ("ignore_merges" of
    // tokenizer.json): the tokens without a merge are only found this way.
    if (const size_t whole = findBpe(bpe, firstSpecial); whole != noToken) {
      ids.push_back(whole);
      return;
    }
    const std::vector<size_t> begins =
        mergeBpe(bpe, [&](size_t begin, size_t middle, size_t end) {
          const size_t id =
              findBpe(bpe.substr(begin, end - begin), firstSpecial);
          if (id == noToken)
            return noToken;
          auto it = splits.find(id);
          if (it == splits.end())
            it = splits.emplace(id, splitBpe(id, firstSpecial)).first;
          return it->second == middle - begin ? id : noToken;
        });
    for (size_t i = 0; i + 1 < begins.size(); i++) {
      ids.push_back(findBpe(bpe.substr(begins[i], begins[i + 1] - begins[i]),
                            firstSpecial));
      if (ids.back() == noToken)
        throw std::runtime_error(
            "byte-level BPE: the vocabulary has no token for a byte of \"" +
            piece + "\"");
    }
  };
  auto encode = [&](size_t begin, size_t end) {
    const std::string part = text.substr(begin, end - begin);
    size_t from = 0;
    for (size_t to : splitQwen4Pieces(part)) {
      encodePiece(part.substr(from, to - from));
      from = to;
    }
  };
  size_t done = 0;
  for (size_t i = 0; i < text.size();) {
    size_t special = 0, size = 0;
    for (size_t id = firstSpecial; id < idToTokenVec.size(); id++) {
      const std::string &token = idToTokenVec[id];
      if (token.size() > size && text.compare(i, token.size(), token) == 0) {
        special = id;
        size = token.size();
      }
    }
    if (size == 0) {
      i++;
      continue;
    }
    encode(done, i);
    ids.push_back(special);
    done = i += size;
  }
  encode(done, text.size());
  return ids;
}

template <typename T, size_t N>
void Text<T, N>::encodeQwen4(std::vector<size_t> &ids,
                             const std::string &reasoningEffort, size_t length,
                             const std::string &systemPrompt) {
  const size_t firstSpecial = 248044, imStart = 248045, imEnd = 248046;
  const size_t newline = 198;
  const size_t thinkOpen = 248068, thinkClose = 248069;
  auto text = [&](const std::string &s) {
    for (size_t id : encodeBpe(s, firstSpecial))
      ids.push_back(id);
  };
  ids.push_back(imStart);
  text("system\nReasoning effort is set to " + reasoningEffort + ".");
  ids.push_back(imEnd);
  ids.push_back(newline);
  if (!systemPrompt.empty()) {
    ids.push_back(imStart);
    text("system\n" + systemPrompt);
    ids.push_back(imEnd);
    ids.push_back(newline);
  }
  ids.push_back(imStart);
  text("user\n" + this->str);
  ids.push_back(imEnd);
  ids.push_back(newline);
  ids.push_back(imStart);
  text("assistant\n");
  ids.push_back(thinkOpen);
  if (reasoningEffort == "off")
    ids.push_back(thinkClose);
  if (ids.size() > length)
    throw std::length_error("Qwen4 prompt of " + std::to_string(ids.size()) +
                            " tokens exceeds " + std::to_string(length));
}

template <typename T, size_t N>
void Text<T, N>::tokenizeQwen4(const std::string &vocab, size_t length,
                               const std::string &reasoningEffort,
                               const std::string &systemPrompt) {
  if (reasoningEffort != "off" && reasoningEffort != "low" &&
      reasoningEffort != "high" && reasoningEffort != "xhigh")
    throw std::invalid_argument("Qwen4 reasoning effort must be off, low, "
                                "high or xhigh, not " +
                                reasoningEffort);
  // The vocabulary of the earlier tokens, back in place if this call is
  // refused (they must still decode).
  auto oldTokenToId = std::move(tokenToIdMap);
  auto oldIdToToken = std::move(idToTokenVec);
  std::vector<size_t> ids;
  T *data = nullptr;
  try {
    loadVocab(vocab);
    encodeQwen4(ids, reasoningEffort, length, systemPrompt);
    data = (T *)malloc(sizeof(T) * length);
    if (!data)
      throw std::bad_alloc();
  } catch (...) {
    tokenToIdMap = std::move(oldTokenToId);
    idToTokenVec = std::move(oldIdToToken);
    throw;
  }

  // Only now replace the container's tokens: a refused call leaves them as
  // they were.
  this->releaseAllocatedStorage();
  this->offset = 0;
  this->sizes[0] = 1;
  this->sizes[1] = length;
  this->setStrides();
  this->allocated = data;
  this->aligned = data;
  this->bos = 248045; // <|im_start|>
  this->eos = 248046; // <|im_end|>
  this->pad = 248044; // <|endoftext|>
  tokenCnt = 0;
  for (size_t id : ids)
    this->aligned[tokenCnt++] = id;
  for (size_t i = tokenCnt; i < length; i++)
    this->aligned[i] = this->pad;
}

template <typename T, size_t N> std::string Text<T, N>::revertQwen4() {
  return decodeBpe(248044);
}

template <typename T, size_t N> std::string Text<T, N>::decodeBpe(int stopId) {
  // Maximum code point used by the GPT-2/Qwen BPE byte mapping.
  // Direct: 33-126, 161-172, 174-255 (188 bytes).
  // Remapped: 0-32, 127-160, 173 (68 bytes) → code points 256-323.
  constexpr unsigned int kMaxBpeCodePoint = 323;
  std::vector<unsigned char> bytes;
  for (size_t i = 0; i < this->tokenCnt; i++) {
    const int id = this->aligned[i];
    if (id == stopId)
      break;
    if (id < 0 || (size_t)id >= this->idToTokenVec.size())
      continue;
    const std::string &token = this->idToTokenVec[id];
    for (size_t j = 0; j < token.length();) {
      const unsigned char c = (unsigned char)token[j];
      unsigned int code = 0;
      size_t len = 0;
      if (c < 0x80) {
        code = c;
        len = 1;
      } else if ((c & 0xE0) == 0xC0) {
        len = 2;
        code = (c & 0x1F) << 6;
      } else if ((c & 0xF0) == 0xE0) {
        len = 3;
        code = (c & 0x0F) << 12;
      } else if ((c & 0xF8) == 0xF0) {
        len = 4;
        code = (c & 0x07) << 18;
      } else {
        j++;
        continue;
      }
      if (j + len > token.length())
        break;
      for (size_t k = 1; k < len; ++k)
        code |= (unsigned int)(token[j + k] & 0x3F) << (6 * (len - 1 - k));
      if (code <= kMaxBpeCodePoint) {
        bytes.push_back(this->revert_single_bpe_char(code));
      } else {
        for (size_t k = 0; k < len; ++k)
          bytes.push_back((unsigned char)token[j + k]);
      }
      j += len;
    }
  }
  return std::string(bytes.begin(), bytes.end());
}

template <typename T, size_t N>
unsigned char Text<T, N>::revert_single_bpe_char(unsigned int code) {
  if ((code >= 33 && code <= 126) || (code >= 161 && code <= 172) ||
      (code >= 174 && code <= 255)) {
    return (unsigned char)code;
  }

  static const std::unordered_map<unsigned int, unsigned char> extra_map =
      []() {
        std::unordered_map<unsigned int, unsigned char> m;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
          if (!((b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
                (b >= 174 && b <= 255))) {
            m[256 + n] = (unsigned char)b;
            n++;
          }
        }
        return m;
      }();

  auto it = extra_map.find(code);
  return (it != extra_map.end()) ? it->second : (unsigned char)code;
}

template <typename T, size_t N>
void Text<T, N>::tokenizeGemma4(const std::string &vocab, size_t length) {
  this->offset = 0;
  this->sizes[0] = 1;
  this->sizes[1] = length;
  this->setStrides();
  size_t size = this->product(this->sizes);
  this->allocated = (T *)malloc(sizeof(T) * size);
  this->aligned = this->allocated;

  this->bos = 2;
  this->eos = 1;
  this->pad = 0;

  const int turnToken = 105;
  const int userToken = 2364;
  const int newlineToken = 107;
  const int modelToken = 4368;

  loadVocab(vocab);

  // Unescape newline tokens: vocab.txt stores actual newlines as literal \n
  for (size_t i = 0; i < idToTokenVec.size(); i++) {
    std::string &tok = idToTokenVec[i];
    std::string unescaped;
    bool changed = false;
    for (size_t j = 0; j < tok.size(); j++) {
      if (j + 1 < tok.size() && tok[j] == '\\' && tok[j + 1] == 'n') {
        unescaped.push_back('\n');
        j++;
        changed = true;
      } else {
        unescaped.push_back(tok[j]);
      }
    }
    if (changed) {
      tokenToIdMap.erase(tok);
      tokenToIdMap[unescaped] = i;
      tok = unescaped;
    }
  }

  // Chat template: <bos><|turn>user\n{message}<|turn>model\n
  tokenCnt = 0;
  this->aligned[tokenCnt++] = bos;
  this->aligned[tokenCnt++] = turnToken;
  this->aligned[tokenCnt++] = userToken;
  this->aligned[tokenCnt++] = newlineToken;

  // Tokenize user message using DP longest match.
  // Replace internal spaces with '▁' but do NOT prepend '▁' at the start,
  // because the message follows a newline token, not a space.
  std::string processed;
  std::string spaceReplace = "\xe2\x96\x81"; // UTF-8 for '▁'
  for (size_t ci = 0; ci < str.length(); ci++) {
    if (str[ci] == ' ') {
      processed.append(spaceReplace);
    } else {
      processed.push_back(str[ci]);
    }
  }

  int len = processed.length();
  std::vector<float> score(len + 1, -1e10);
  std::vector<size_t> prev_token_id(len + 1, 0);
  std::vector<int> prev_pos(len + 1, 0);
  score[0] = 0;

  for (int i = 0; i < len; i++) {
    if (score[i] < -1e9)
      continue;
    for (int sub_len = 1; sub_len <= std::min(64, len - i); sub_len++) {
      std::string sub = processed.substr(i, sub_len);
      auto it = tokenToIdMap.find(sub);
      if (it != tokenToIdMap.end()) {
        float token_score = (float)sub_len * sub_len;
        float current_score = score[i] + token_score;
        int next_idx = i + sub_len;
        if (current_score > score[next_idx]) {
          score[next_idx] = current_score;
          prev_token_id[next_idx] = it->second;
          prev_pos[next_idx] = i;
        }
      }
    }
  }

  std::vector<size_t> res;
  int curr = len;
  while (curr > 0) {
    if (score[curr] < -1e9) {
      curr--;
      continue;
    }
    res.push_back(prev_token_id[curr]);
    curr = prev_pos[curr];
  }

  for (auto it = res.rbegin(); it != res.rend(); ++it) {
    if (tokenCnt < length - 3) {
      this->aligned[tokenCnt++] = *it;
    }
  }

  // Append assistant prompt: <|turn>model\n
  this->aligned[tokenCnt++] = turnToken;
  this->aligned[tokenCnt++] = modelToken;
  this->aligned[tokenCnt++] = newlineToken;

  for (size_t i = tokenCnt; i < length; i++) {
    this->aligned[i] = pad;
  }
}

template <typename T, size_t N> std::string Text<T, N>::revertGemma4() {
  std::string dst;
  const int EOS_ID = 1;
  const int BOS_ID = 2;
  const int PAD_ID = 0;

  for (size_t i = 0; i < this->tokenCnt; i++) {
    int id = this->aligned[i];
    if (id == PAD_ID || id == BOS_ID)
      continue;
    if (id == EOS_ID)
      break;
    std::string token = this->idToTokenVec[id];
    size_t pos = token.find("\xe2\x96\x81"); // UTF-8 for '▁'
    while (pos != std::string::npos) {
      token.replace(pos, 3, " ");
      pos = token.find("\xe2\x96\x81", pos + 1);
    }
    dst.append(token);
  }
  if (!dst.empty() && dst[0] == ' ') {
    dst.erase(0, 1);
  }
  return dst;
}

template <typename T, size_t N>
void Text<T, N>::loadVocab(const std::string &vocab) {
  // TODO-LOW: If in the future, there are more vocab file types to support,
  // consider implementing a more advanced mechanism to determine
  // and process each file type.
  std::ifstream fin(vocab);
  if (!fin.is_open()) {
    throw std::runtime_error("Failed to open vocab file: " + vocab);
  }

  // A new vocabulary replaces the one of an earlier call (else the id-to-token
  // table grows by a copy each call).
  tokenToIdMap.clear();
  idToTokenVec.clear();
  std::string token;
  size_t index = 0;

  while (getline(fin, token)) {
    tokenToIdMap[token] = index++;
    idToTokenVec.push_back(token);
  }
  fin.close();
}

template <typename T, size_t N>
void Text<T, N>::processToken(const std::string &token, size_t &tokenCnt,
                              bool affix) {
  if (affix) {
    tokenizeWithAffix(token, tokenCnt);
  } else {
    assignTokenId(token, tokenCnt);
  }
}

template <typename T, size_t N>
void Text<T, N>::tokenizeWithAffix(const std::string &token, size_t &tokenCnt) {
  if (token.size() > maxInputChars) {
    this->aligned[tokenCnt++] = unk;
    return;
  }
  size_t start = 0;
  while (start < token.size()) {
    std::string subToken = findLongestSubToken(token, start);
    if (subToken.empty()) {
      this->aligned[tokenCnt++] = unk;
      return;
    }
    this->aligned[tokenCnt++] = tokenToIdMap[subToken];
    start += subToken.size();
  }
}

template <typename T, size_t N>
std::string Text<T, N>::findLongestSubToken(const std::string &token,
                                            size_t start) {
  size_t end = token.size();
  while (start < end) {
    std::string substr = token.substr(start, end - start);
    if (start > 0) {
      substr = "##" + substr;
    }
    if (tokenToIdMap.count(substr)) {
      return substr;
    }
    end--;
  }
  return "";
}

template <typename T, size_t N>
void Text<T, N>::assignTokenId(const std::string &token, size_t &tokenCnt) {
  if (tokenToIdMap.count(token)) {
    this->aligned[tokenCnt++] = tokenToIdMap[token];
  } else {
    this->aligned[tokenCnt++] = unk;
  }
}

template <typename T, size_t N>
void Text<T, N>::assignTokenIdSD(const std::string &token, size_t &tokenCnt) {
  const std::string token_suffixed = token + "</w>";
  if (tokenToIdMap.count(token_suffixed)) {
    this->aligned[tokenCnt++] = tokenToIdMap[token_suffixed];
  } else {
    // The BPE encoding needs to be implemented here.
    this->aligned[tokenCnt++] = unk;
  }
}

} // namespace buddy

#endif // FRONTEND_INTERFACES_BUDDY_LLM_TEXTCONTAINER

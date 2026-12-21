//===- PaddleocrRunner.cpp - PaddleOCR-VL single-shot OCR runner ----------===//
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
// The FP16 KV package contains fixed prompt and position tensors. Pixel
// values are generated from the caller's image at runtime. The F32 variant
// retains the fixed-shape synthetic single-forward smoke test.

#include "buddy/runtime/models/PaddleocrRunner.h"
#include "buddy/runtime/core/ModelManifest.h"

#include "PaddleocrKv.h"
#include "buddy/Core/Container.h"
#include "llvm/Support/JSON.h"

#define STB_IMAGE_IMPLEMENTATION
#include "PaddleocrImagePreprocess.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace buddy {
namespace runtime {

namespace {

// Defaults from models/paddleocr/specs/f32.json (overridden by manifest attrs).
constexpr size_t kDefaultParamsSize = 905601730;
constexpr size_t kDefaultMaxSeqLen = 982;
constexpr size_t kDefaultHiddenSize = 1024;
constexpr size_t kDefaultVocabSize = 103424;
constexpr size_t kDefaultNumImagePatches = 3888;
constexpr size_t kDefaultPatchSize = 14;
constexpr size_t kNumImageTokens = 972;   // (54*72) / (2*2) = 3888/4
constexpr int64_t kImageTokenId = 100295; // config.image_token_id
constexpr int64_t kPadTokenId = 1;        // traced text-token id

/// Forward function pointer for the single-result ABI:
///   void forward(logits*, weights*, input_ids*, pixel_values*,
///                attention_mask*, position_ids*)
template <typename Scalar>
using ForwardFn = void (*)(MemRef<Scalar, 3> *, MemRef<Scalar, 1> *,
                           MemRef<int64_t, 2> *, MemRef<Scalar, 4> *,
                           MemRef<int64_t, 2> *, MemRef<int64_t, 3> *);

using ForwardF16Fn = void (*)(MemRef<_Float16, 3> *, MemRef<_Float16, 1> *,
                              MemRef<float, 1> *, MemRef<int64_t, 2> *,
                              MemRef<_Float16, 4> *, MemRef<int64_t, 2> *,
                              MemRef<int64_t, 3> *);

template <typename Scalar> struct KvForwardResult {
  MemRef<Scalar, 3> logits;
  MemRef<Scalar, 4> k;
  MemRef<Scalar, 4> v;

  void validate(size_t vocab, size_t layers, size_t heads, size_t tokens,
                size_t dim) {
    paddleocr::requireDense(logits, {1, 1, vocab});
    paddleocr::requireDense(k, {layers, heads, tokens, dim});
    paddleocr::requireDense(v, {layers, heads, tokens, dim});
  }
};

using PrefillKvF16Fn = void (*)(KvForwardResult<_Float16> *,
                                MemRef<_Float16, 1> *, MemRef<float, 1> *,
                                MemRef<int64_t, 2> *, MemRef<_Float16, 4> *,
                                MemRef<int64_t, 2> *, MemRef<int64_t, 3> *);

using DecodeKvF16Fn = void (*)(KvForwardResult<_Float16> *,
                               MemRef<_Float16, 1> *, MemRef<float, 1> *,
                               MemRef<int64_t, 2> *, MemRef<int64_t, 3> *,
                               MemRef<_Float16, 4> *, MemRef<_Float16, 4> *,
                               MemRef<_Float16, 4> *);

class PaddleocrTokenizer {
public:
  bool load(const std::string &path) {
    if (path.empty())
      return false;
    std::ifstream ifs(path);
    if (!ifs)
      return false;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    auto parsed = llvm::json::parse(ss.str());
    if (!parsed) {
      llvm::consumeError(parsed.takeError());
      return false;
    }
    const auto *root = parsed->getAsObject();
    if (!root)
      return false;
    if (const auto *model = root->getObject("model")) {
      if (const auto *vocab = model->getObject("vocab")) {
        for (const auto &entry : *vocab) {
          if (auto id = entry.second.getAsInteger())
            idToToken_[*id] = entry.first.str();
        }
      }
    }
    if (const auto *added = root->getArray("added_tokens")) {
      for (const auto &item : *added) {
        if (const auto *obj = item.getAsObject()) {
          auto id = obj->getInteger("id");
          auto content = obj->getString("content");
          if (id && content) {
            idToToken_[*id] = content->str();
            if (obj->getBoolean("special").value_or(false))
              specialIds_.insert(*id);
          }
        }
      }
    }
    return !idToToken_.empty();
  }

  std::string decode(const std::vector<int64_t> &ids,
                     int64_t eosTokenId) const {
    std::string out;
    for (int64_t id : ids) {
      if (id == eosTokenId || specialIds_.count(id))
        continue;
      auto it = idToToken_.find(id);
      if (it == idToToken_.end())
        continue;
      const std::string &tok = it->second;
      if (tok.size() == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' &&
          tok[5] == '>') {
        auto hexVal = [](char c) -> int {
          if (c >= '0' && c <= '9')
            return c - '0';
          if (c >= 'a' && c <= 'f')
            return 10 + (c - 'a');
          if (c >= 'A' && c <= 'F')
            return 10 + (c - 'A');
          return -1;
        };
        int hi = hexVal(tok[3]), lo = hexVal(tok[4]);
        if (hi >= 0 && lo >= 0) {
          out.push_back(static_cast<char>((hi << 4) | lo));
          continue;
        }
      }
      // Replace SentencePiece Metaspace U+2581 (\xE2\x96\x81) with ASCII space.
      for (size_t i = 0; i < tok.size();) {
        if (i + 2 < tok.size() && static_cast<unsigned char>(tok[i]) == 0xE2 &&
            static_cast<unsigned char>(tok[i + 1]) == 0x96 &&
            static_cast<unsigned char>(tok[i + 2]) == 0x81) {
          out.push_back(' ');
          i += 3;
        } else {
          out.push_back(tok[i]);
          ++i;
        }
      }
    }
    return out;
  }

private:
  std::unordered_map<int64_t, std::string> idToToken_;
  std::unordered_set<int64_t> specialIds_;
};

std::string escapeJson(const std::string &s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      if (c < 0x20) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
        out += buf;
      } else {
        out.push_back(static_cast<char>(c));
      }
    }
  }
  return out;
}

void printLog(const std::string &msg, bool suppress) {
  if (!suppress)
    std::cerr << "\033[34;1m[Log] \033[0m" << msg << "\n";
}

size_t parseSizeAttr(const ModelManifest &manifest, const char *key,
                     size_t fallback) {
  auto it = manifest.moduleAttrs.find(key);
  if (it == manifest.moduleAttrs.end() || it->second.empty())
    return fallback;
  return static_cast<size_t>(std::stoull(it->second));
}

std::string findConstantPath(const ModelManifest &manifest,
                             const std::string &name) {
  for (const auto &constant : manifest.constants) {
    if (constant.name == name)
      return constant.path;
  }
  return "";
}

void readExact(const std::filesystem::path &path, void *data, size_t bytes) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file || static_cast<size_t>(file.tellg()) != bytes)
    throw std::runtime_error("PaddleocrRunner: invalid input tensor: " +
                             path.string());
  file.seekg(0);
  file.read(static_cast<char *>(data), bytes);
  if (!file)
    throw std::runtime_error("PaddleocrRunner: short input tensor: " +
                             path.string());
}

/// Simplified deterministic text encoder for the 10 text-token slots.
/// Each UTF-8 byte maps to token id in [1, 199]; remaining slots use the pad
/// id 1 (matching the traced HF reference input). Not a real BPE tokenizer.
void encodeText(const std::string &prompt, size_t textSlots, int64_t *ids) {
  size_t n = std::min(prompt.size(), textSlots);
  for (size_t i = 0; i < textSlots; ++i) {
    if (i < n)
      ids[i] =
          1 + static_cast<int64_t>(static_cast<unsigned char>(prompt[i]) % 199);
    else
      ids[i] = kPadTokenId;
  }
}

struct FixedInputs {
  std::string ids, mask, positions;
};

template <typename Scalar>
void loadImage(const std::string &path, const FixedInputs &fixed,
               size_t maxSeqLen, size_t gridH, size_t gridW, size_t patchSize,
               MemRef<int64_t, 2> &inputIds, MemRef<Scalar, 4> &pixelValues,
               MemRef<int64_t, 2> &attentionMask,
               MemRef<int64_t, 3> &positionIds) {
  namespace fs = std::filesystem;
  const fs::path imagePath(path);
  const bool preprocessed = fs::is_directory(imagePath);
  auto tensorPath = [&](const char *name, const std::string &embedded) {
    return preprocessed ? imagePath / name : fs::path(embedded);
  };
  readExact(tensorPath("input_ids.i64", fixed.ids), inputIds.getData(),
            maxSeqLen * sizeof(int64_t));
  readExact(tensorPath("attention_mask.i64", fixed.mask),
            attentionMask.getData(), maxSeqLen * sizeof(int64_t));
  readExact(tensorPath("position_ids.i64", fixed.positions),
            positionIds.getData(), 3 * maxSeqLen * sizeof(int64_t));
  if (preprocessed) {
    readExact(imagePath / (sizeof(Scalar) == 2 ? "pixel_values.f16"
                                               : "pixel_values.f32"),
              pixelValues.getData(), pixelValues.getSize() * sizeof(Scalar));
  } else {
    if (!gridH || !gridW ||
        gridH * gridW * 3 * patchSize * patchSize != pixelValues.getSize())
      throw std::runtime_error("PaddleocrRunner: inconsistent image grid");
    std::vector<float> pixels;
    paddleocr_image::preprocessImage(imagePath.string(), gridH, gridW,
                                     patchSize, pixels);
    for (size_t i = 0; i < pixels.size(); ++i)
      pixelValues.getData()[i] = static_cast<Scalar>(pixels[i]);
  }
}

template <typename Scalar>
std::vector<float>
executeForward(void *symbol, const std::string &weightsPath,
               const std::string &f32WeightsPath, size_t paramsF32Size,
               const RunConfig &cfg, const FixedInputs &fixed,
               const std::string &prompt, size_t paramsSize, size_t maxSeqLen,
               size_t logitsSeqLen, size_t vocabSize, size_t numImagePatches,
               size_t numImageTokens, size_t patchSize, size_t gridH,
               size_t gridW, double &forwardSeconds, bool suppress) {
  namespace fs = std::filesystem;
  const size_t weightBytes = paramsSize * sizeof(Scalar);
  if (fs::file_size(weightsPath) != weightBytes)
    throw std::runtime_error("PaddleocrRunner: weight file size does not "
                             "match manifest precision");
  printLog("Loading weights", suppress);
  MemRef<Scalar, 1> params({paramsSize});
  readExact(weightsPath, params.getData(), weightBytes);
  printLog("Weights loaded", suppress);

  const size_t textSlots = maxSeqLen - numImageTokens;
  MemRef<int64_t, 2> inputIds({1, maxSeqLen});
  for (size_t i = 0; i < maxSeqLen; ++i)
    inputIds.getData()[i] = i < numImageTokens ? kImageTokenId : kPadTokenId;
  encodeText(prompt, textSlots, inputIds.getData() + numImageTokens);

  MemRef<Scalar, 4> pixelValues({numImagePatches, 3, patchSize, patchSize}, 0);
  MemRef<int64_t, 2> attentionMask({1, maxSeqLen}, 1);
  MemRef<int64_t, 3> positionIds({3, 1, maxSeqLen}, 0);
  if (!cfg.imagePath.empty())
    loadImage(cfg.imagePath, fixed, maxSeqLen, gridH, gridW, patchSize,
              inputIds, pixelValues, attentionMask, positionIds);

  MemRef<Scalar, 3> logits({1, logitsSeqLen, vocabSize},
                           /*needMalloc=*/false, 0);
  printLog("Calling _mlir_ciface_forward", suppress);
  if constexpr (std::is_same_v<Scalar, _Float16>) {
    if (paramsF32Size == 0 || f32WeightsPath.empty())
      throw std::runtime_error(
          "PaddleocrRunner: missing FP32 auxiliary weights");
    MemRef<float, 1> f32Params({paramsF32Size});
    readExact(f32WeightsPath, f32Params.getData(),
              paramsF32Size * sizeof(float));
    auto forward = reinterpret_cast<ForwardF16Fn>(symbol);
    const auto t0 = std::chrono::steady_clock::now();
    forward(&logits, &params, &f32Params, &inputIds, &pixelValues,
            &attentionMask, &positionIds);
    forwardSeconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
  } else {
    auto forward = reinterpret_cast<ForwardFn<Scalar>>(symbol);
    const auto t0 = std::chrono::steady_clock::now();
    forward(&logits, &params, &inputIds, &pixelValues, &attentionMask,
            &positionIds);
    forwardSeconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
  }
  printLog("Forward complete", suppress);

  const Scalar *last = logits.getData() + (logitsSeqLen - 1) * vocabSize;
  std::vector<float> result(vocabSize);
  for (size_t i = 0; i < vocabSize; ++i)
    result[i] = static_cast<float>(last[i]);
  free(logits.release());
  return result;
}

struct KvGenerationOutput {
  std::vector<float> firstLogits;
  std::vector<int64_t> generatedTokens;
  double imageSeconds = 0.0;
  double prefillSeconds = 0.0;
  double decodeSeconds = 0.0;
};

KvGenerationOutput executeKvGenerationF16(
    void *prefillSym, void *decodeSym, const std::string &weightsPath,
    const std::string &f32WeightsPath, size_t paramsF32Size,
    const RunConfig &cfg, const FixedInputs &fixed, size_t paramsSize,
    size_t maxSeqLen, size_t vocabSize, size_t numImagePatches,
    size_t patchSize, size_t gridH, size_t gridW, size_t numLayers,
    size_t numKvHeads, size_t headDim, size_t maxCacheLen, size_t maxNewTokens,
    int64_t eosTokenId, bool suppress) {
  namespace fs = std::filesystem;
  const size_t weightBytes = paramsSize * sizeof(_Float16);
  if (fs::file_size(weightsPath) != weightBytes)
    throw std::runtime_error("PaddleocrRunner: weight file size does not "
                             "match manifest precision");
  if (paramsF32Size == 0 || f32WeightsPath.empty())
    throw std::runtime_error("PaddleocrRunner: missing FP32 auxiliary weights");

  printLog("Loading weights", suppress);
  MemRef<_Float16, 1> params({paramsSize});
  readExact(weightsPath, params.getData(), weightBytes);
  MemRef<float, 1> f32Params({paramsF32Size});
  readExact(f32WeightsPath, f32Params.getData(), paramsF32Size * sizeof(float));
  printLog("Weights loaded", suppress);

  MemRef<int64_t, 2> inputIds({1, maxSeqLen});
  MemRef<_Float16, 4> pixelValues({numImagePatches, 3, patchSize, patchSize},
                                  0);
  MemRef<int64_t, 2> attentionMask({1, maxSeqLen}, 1);
  MemRef<int64_t, 3> positionIds({3, 1, maxSeqLen}, 0);
  const auto start = std::chrono::steady_clock::now();
  loadImage(cfg.imagePath, fixed, maxSeqLen, gridH, gridW, patchSize, inputIds,
            pixelValues, attentionMask, positionIds);
  KvGenerationOutput out;
  out.imageSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  KvForwardResult<_Float16> prefillRes{
      MemRef<_Float16, 3>({1, 1, vocabSize}, /*needMalloc=*/false, 0),
      MemRef<_Float16, 4>({numLayers, numKvHeads, maxSeqLen, headDim},
                          /*needMalloc=*/false, 0),
      MemRef<_Float16, 4>({numLayers, numKvHeads, maxSeqLen, headDim},
                          /*needMalloc=*/false, 0)};

  auto prefillFn = reinterpret_cast<PrefillKvF16Fn>(prefillSym);
  auto decodeFn = reinterpret_cast<DecodeKvF16Fn>(decodeSym);

  printLog("Calling _mlir_ciface_forward (Prefill + KV cache)", suppress);
  const auto t0 = std::chrono::steady_clock::now();
  prefillFn(&prefillRes, &params, &f32Params, &inputIds, &pixelValues,
            &attentionMask, &positionIds);
  out.prefillSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  printLog("Prefill complete", suppress);

  prefillRes.validate(vocabSize, numLayers, numKvHeads, maxSeqLen, headDim);
  out.firstLogits.resize(vocabSize);
  int64_t nextToken = 0;
  float bestLogit = -1e30f;
  const _Float16 *prefillLogitsPtr = &prefillRes.logits[0];
  for (size_t v = 0; v < vocabSize; ++v) {
    float val = static_cast<float>(prefillLogitsPtr[v]);
    out.firstLogits[v] = val;
    if (val > bestLogit) {
      bestLogit = val;
      nextToken = static_cast<int64_t>(v);
    }
  }
  out.generatedTokens.push_back(nextToken);

  const size_t maxPastLen = maxCacheLen - 1;
  MemRef<_Float16, 4> cacheK({numLayers, numKvHeads, maxPastLen, headDim},
                             static_cast<_Float16>(0.0f));
  MemRef<_Float16, 4> cacheV({numLayers, numKvHeads, maxPastLen, headDim},
                             static_cast<_Float16>(0.0f));
  const size_t copySeq = std::min(maxSeqLen, maxPastLen);
  const size_t rowBytes = headDim * sizeof(_Float16);
  for (size_t l = 0; l < numLayers; ++l) {
    for (size_t h = 0; h < numKvHeads; ++h) {
      const size_t srcBase = ((l * numKvHeads + h) * maxSeqLen) * headDim;
      const size_t dstBase = ((l * numKvHeads + h) * maxPastLen) * headDim;
      std::memcpy(cacheK.getData() + dstBase, &prefillRes.k[0] + srcBase,
                  copySeq * rowBytes);
      std::memcpy(cacheV.getData() + dstBase, &prefillRes.v[0] + srcBase,
                  copySeq * rowBytes);
    }
  }
  free(prefillRes.logits.release());
  free(prefillRes.k.release());
  free(prefillRes.v.release());

  MemRef<_Float16, 4> attnMask({1, 1, 1, maxCacheLen},
                               static_cast<_Float16>(-10000.0f));
  for (size_t i = 0; i < copySeq; ++i)
    attnMask.getData()[i] = static_cast<_Float16>(0.0f);
  attnMask.getData()[maxPastLen] = static_cast<_Float16>(0.0f);

  size_t curLen = copySeq;
  int64_t nextPos = positionIds.getData()[maxSeqLen - 1] + 1;
  MemRef<int64_t, 2> decTokenId({1, 1}, 0);
  MemRef<int64_t, 3> decPosIds({3, 1, 1}, 0);

  printLog("Running KV-cache Decode loop", suppress);
  const auto td0 = std::chrono::steady_clock::now();
  while (nextToken != eosTokenId && out.generatedTokens.size() < maxNewTokens &&
         curLen < maxPastLen) {
    decTokenId.getData()[0] = nextToken;
    decPosIds.getData()[0] = nextPos;
    decPosIds.getData()[1] = nextPos;
    decPosIds.getData()[2] = nextPos;

    KvForwardResult<_Float16> decRes{
        MemRef<_Float16, 3>({1, 1, vocabSize}, /*needMalloc=*/false, 0),
        MemRef<_Float16, 4>({numLayers, numKvHeads, 1, headDim},
                            /*needMalloc=*/false, 0),
        MemRef<_Float16, 4>({numLayers, numKvHeads, 1, headDim},
                            /*needMalloc=*/false, 0)};
    decodeFn(&decRes, &params, &f32Params, &decTokenId, &decPosIds, &cacheK,
             &cacheV, &attnMask);
    decRes.validate(vocabSize, numLayers, numKvHeads, 1, headDim);

    for (size_t l = 0; l < numLayers; ++l) {
      for (size_t h = 0; h < numKvHeads; ++h) {
        const size_t srcBase = (l * numKvHeads + h) * headDim;
        const size_t dstBase =
            ((l * numKvHeads + h) * maxPastLen + curLen) * headDim;
        std::memcpy(cacheK.getData() + dstBase, &decRes.k[0] + srcBase,
                    rowBytes);
        std::memcpy(cacheV.getData() + dstBase, &decRes.v[0] + srcBase,
                    rowBytes);
      }
    }
    attnMask.getData()[curLen] = static_cast<_Float16>(0.0f);
    ++curLen;
    ++nextPos;

    const _Float16 *decLogitsPtr = &decRes.logits[0];
    nextToken = 0;
    bestLogit = -1e30f;
    for (size_t v = 0; v < vocabSize; ++v) {
      float val = static_cast<float>(decLogitsPtr[v]);
      if (val > bestLogit) {
        bestLogit = val;
        nextToken = static_cast<int64_t>(v);
      }
    }
    free(decRes.logits.release());
    free(decRes.k.release());
    free(decRes.v.release());
    out.generatedTokens.push_back(nextToken);
  }
  out.decodeSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - td0)
          .count();
  printLog("Decode complete", suppress);
  return out;
}

} // namespace

void PaddleocrRunner::run(const RunConfig &cfg) {
  namespace fs = std::filesystem;
  const bool suppress = cfg.suppressStats;

  std::string soPath;
  std::string weightsPath;
  std::string f32WeightsPath;
  size_t paramsSize = kDefaultParamsSize;
  size_t paramsF32Size = 0;
  size_t maxSeqLen = kDefaultMaxSeqLen;
  size_t logitsSeqLen = maxSeqLen;
  size_t hiddenSize = kDefaultHiddenSize;
  size_t vocabSize = kDefaultVocabSize;
  size_t numImagePatches = kDefaultNumImagePatches;
  size_t numImageTokens = kNumImageTokens;
  size_t patchSize = kDefaultPatchSize;
  size_t gridH = 54, gridW = 72;
  std::string precision = "f32";
  std::string fixedPrompt;
  std::string vocabPath;
  bool kvCache = false;
  FixedInputs fixed;
  size_t maxCacheLen = 0;
  size_t maxNewTokens = 0;
  int64_t eosTokenId = 2;
  size_t numLayers = 0;
  size_t numKvHeads = 0;
  size_t headDim = 0;

  if (!cfg.raxPath.empty()) {
    ModelManifest manifest = ModelManifest::loadFromRax(cfg.raxPath);
    fixed = {findConstantPath(manifest, "fixed_input_ids"),
             findConstantPath(manifest, "fixed_attention_mask"),
             findConstantPath(manifest, "fixed_position_ids")};
    soPath = manifest.soPath;
    vocabPath = manifest.vocabPath;
    weightsPath = findConstantPath(manifest, "params");
    if (weightsPath.empty() && !manifest.weightPaths.empty())
      weightsPath = manifest.weightPaths.front();
    if (weightsPath.empty())
      throw std::runtime_error("PaddleocrRunner: manifest has no weight file");
    paramsSize = parseSizeAttr(manifest, "params_size", paramsSize);
    paramsF32Size = parseSizeAttr(manifest, "params_f32_size", 0);
    f32WeightsPath = findConstantPath(manifest, "params_f32");
    maxSeqLen = parseSizeAttr(manifest, "max_seq_len", maxSeqLen);
    logitsSeqLen = parseSizeAttr(manifest, "logits_seq_len", maxSeqLen);
    hiddenSize = parseSizeAttr(manifest, "hidden_size", hiddenSize);
    vocabSize = parseSizeAttr(manifest, "vocab_size", vocabSize);
    numImagePatches =
        parseSizeAttr(manifest, "num_image_patches", numImagePatches);
    numImageTokens =
        parseSizeAttr(manifest, "num_image_tokens", numImageTokens);
    patchSize = parseSizeAttr(manifest, "patch_size", patchSize);
    gridH = parseSizeAttr(manifest, "image_grid_h", gridH);
    gridW = parseSizeAttr(manifest, "image_grid_w", gridW);
    if (auto it = manifest.moduleAttrs.find("precision");
        it != manifest.moduleAttrs.end())
      precision = it->second;
    if (auto it = manifest.moduleAttrs.find("fixed_prompt");
        it != manifest.moduleAttrs.end())
      fixedPrompt = it->second;
    if (auto it = manifest.moduleAttrs.find("kv_cache");
        it != manifest.moduleAttrs.end() && it->second == "true")
      kvCache = true;
    maxCacheLen = parseSizeAttr(manifest, "max_cache_len", maxCacheLen);
    maxNewTokens = parseSizeAttr(manifest, "max_new_tokens", maxNewTokens);
    eosTokenId = static_cast<int64_t>(parseSizeAttr(
        manifest, "eos_token_id", static_cast<size_t>(eosTokenId)));
    numLayers = parseSizeAttr(manifest, "num_hidden_layers", numLayers);
    numKvHeads = parseSizeAttr(manifest, "num_key_value_heads", numKvHeads);
    headDim = parseSizeAttr(manifest, "head_dim", headDim);
  } else {
    if (cfg.modelSoPath.empty() || cfg.weightsPath.empty())
      throw std::runtime_error(
          "PaddleocrRunner: legacy mode requires --model-so and --weights");
    soPath = cfg.modelSoPath;
    weightsPath = cfg.weightsPath;
  }
  if (cfg.maxNewTokens > 0)
    maxNewTokens =
        std::min(maxNewTokens, static_cast<size_t>(cfg.maxNewTokens));
  if (maxSeqLen <= numImageTokens || logitsSeqLen == 0 || vocabSize < 5)
    throw std::runtime_error("PaddleocrRunner: invalid sequence dimensions");
  PaddleocrTokenizer tokenizer;
  if (kvCache) {
    if (precision != "f16" || logitsSeqLen != 1 || !maxNewTokens ||
        maxCacheLen <= maxSeqLen || !numLayers || !numKvHeads || !headDim ||
        !gridH || !gridW || gridH * gridW != numImagePatches)
      throw std::runtime_error("PaddleocrRunner: invalid KV configuration");
    if (cfg.imagePath.empty() || (!fs::is_regular_file(cfg.imagePath) &&
                                  !fs::is_directory(cfg.imagePath)))
      throw std::runtime_error(
          "PaddleocrRunner: KV inference requires --image");
    if (!tokenizer.load(vocabPath))
      throw std::runtime_error("PaddleocrRunner: invalid tokenizer");
  }

  const std::string prompt =
      !cfg.prompts.empty() ? cfg.prompts.front() : cfg.prompt;
  if (!cfg.imagePath.empty() && !fixedPrompt.empty() && !prompt.empty() &&
      prompt != fixedPrompt)
    throw std::runtime_error("PaddleocrRunner: this package requires prompt " +
                             fixedPrompt);
  const size_t textSlots =
      (maxSeqLen > numImageTokens) ? (maxSeqLen - numImageTokens) : 0;

  printLog("Model .so : " + soPath, suppress);
  printLog("Weights   : " + weightsPath, suppress);
  printLog("Seq len   : " + std::to_string(maxSeqLen) +
               " (image=" + std::to_string(numImageTokens) +
               ", text=" + std::to_string(textSlots) + ")",
           suppress);

  // ── Load the compiled kernel ───────────────────────────────────────────
  printLog("Loading model shared library", suppress);
  void *handle = dlopen(soPath.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle)
    throw std::runtime_error("PaddleocrRunner: dlopen failed: " + soPath +
                             ": " + dlerror());
  auto closeLibrary = [](void *lib) { dlclose(lib); };
  std::unique_ptr<void, decltype(closeLibrary)> library(handle, closeLibrary);
  dlerror();
  void *forward = dlsym(handle, "_mlir_ciface_forward");
  if (const char *err = dlerror()) {
    throw std::runtime_error(
        "PaddleocrRunner: missing _mlir_ciface_forward in " + soPath + ": " +
        std::string(err));
  }

  void *forwardDecode = dlsym(handle, "_mlir_ciface_forward_decode");
  double forwardSeconds = 0.0;
  double imageSeconds = 0.0, postprocessSeconds = 0.0;
  double decodeSeconds = 0.0;
  std::vector<float> lastLogits;
  std::vector<int64_t> generatedTokens;
  std::string decodedText;
  if (kvCache && !forwardDecode)
    throw std::runtime_error(
        "PaddleocrRunner: missing _mlir_ciface_forward_decode");

  if (kvCache) {
    KvGenerationOutput kvOut = executeKvGenerationF16(
        forward, forwardDecode, weightsPath, f32WeightsPath, paramsF32Size, cfg,
        fixed, paramsSize, maxSeqLen, vocabSize, numImagePatches, patchSize,
        gridH, gridW, numLayers, numKvHeads, headDim, maxCacheLen, maxNewTokens,
        eosTokenId, suppress);
    lastLogits = std::move(kvOut.firstLogits);
    generatedTokens = std::move(kvOut.generatedTokens);
    forwardSeconds = kvOut.prefillSeconds;
    decodeSeconds = kvOut.decodeSeconds;
    imageSeconds = kvOut.imageSeconds;
    const auto start = std::chrono::steady_clock::now();
    decodedText = tokenizer.decode(generatedTokens, eosTokenId);
    postprocessSeconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
  } else if (precision == "f16") {
    lastLogits = executeForward<_Float16>(
        forward, weightsPath, f32WeightsPath, paramsF32Size, cfg, fixed, prompt,
        paramsSize, maxSeqLen, logitsSeqLen, vocabSize, numImagePatches,
        numImageTokens, patchSize, gridH, gridW, forwardSeconds, suppress);
  } else if (precision == "f32") {
    lastLogits = executeForward<float>(
        forward, weightsPath, f32WeightsPath, paramsF32Size, cfg, fixed, prompt,
        paramsSize, maxSeqLen, logitsSeqLen, vocabSize, numImagePatches,
        numImageTokens, patchSize, gridH, gridW, forwardSeconds, suppress);
  } else {
    throw std::runtime_error("PaddleocrRunner: unsupported precision " +
                             precision);
  }

  if (const char *dumpPath = std::getenv("BUDDY_PADDLEOCR_LOGITS_DUMP")) {
    std::ofstream dump(dumpPath, std::ios::binary);
    dump.write(reinterpret_cast<const char *>(lastLogits.data()),
               vocabSize * sizeof(float));
    if (!dump)
      throw std::runtime_error("PaddleocrRunner: failed to dump logits");
  }

  double sum = 0.0, sumSq = 0.0;
  float maxV = lastLogits.front();
  for (size_t v = 0; v < vocabSize; ++v) {
    sum += lastLogits[v];
    sumSq += static_cast<double>(lastLogits[v]) * lastLogits[v];
    maxV = std::max(maxV, lastLogits[v]);
  }
  const double mean = sum / static_cast<double>(vocabSize);

  std::vector<std::pair<float, int64_t>> topK;
  topK.reserve(vocabSize);
  for (size_t v = 0; v < vocabSize; ++v)
    topK.emplace_back(lastLogits[v], static_cast<int64_t>(v));
  std::partial_sort(
      topK.begin(), topK.begin() + 5, topK.end(),
      [](const auto &a, const auto &b) { return a.first > b.first; });
  topK.resize(5);

  if (kvCache) {
    const double totalSeconds = forwardSeconds + decodeSeconds;
    const size_t decodeSteps =
        generatedTokens.size() > 1 ? generatedTokens.size() - 1 : 0;
    if (!suppress) {
      std::cerr << "\033[33;1mPaddleOCR-VL OCR Result\033[0m\n";
      std::cerr << "  prefill time : " << forwardSeconds << "s\n";
      std::cerr << "  decode time  : " << decodeSeconds << "s (" << decodeSteps
                << " tokens";
      if (decodeSeconds > 0.0 && decodeSteps > 0)
        std::cerr << ", " << (static_cast<double>(decodeSteps) / decodeSeconds)
                  << " tok/s";
      std::cerr << ")\n";
      std::cerr << "  total time   : " << totalSeconds << "s\n";
      std::cerr << "  text         :\n" << decodedText << "\n";
    }
    std::cout << "{\"text\": \"" << escapeJson(decodedText) << "\",\n";
    std::cout << " \"generated_tokens\": [";
    for (size_t i = 0; i < generatedTokens.size(); ++i) {
      if (i)
        std::cout << ", ";
      std::cout << generatedTokens[i];
    }
    std::cout << "],\n";
    std::cout << " \"image_time_s\": " << imageSeconds << ",\n";
    std::cout << " \"postprocess_time_s\": " << postprocessSeconds << ",\n";
    std::cout << " \"prefill_time_s\": " << forwardSeconds << ",\n";
    std::cout << " \"decode_time_s\": " << decodeSeconds << ",\n";
    std::cout << " \"total_time_s\": " << totalSeconds << ",\n";
    std::cout << " \"logits_shape\": [1, " << logitsSeqLen << ", " << vocabSize
              << "],\n";
    std::cout << " \"top5\": [";
    for (size_t i = 0; i < topK.size(); ++i) {
      if (i)
        std::cout << ", ";
      std::cout << "{\"token\": " << topK[i].second
                << ", \"logit\": " << topK[i].first << "}";
    }
    std::cout << "]}\n";
  } else {
    if (!suppress) {
      std::cerr << "\033[33;1mPaddleOCR-VL Last-Token Logits\033[0m\n";
      std::cerr << "  logits shape : 1 x " << logitsSeqLen << " x " << vocabSize
                << "\n";
      std::cerr << "  time         : " << forwardSeconds << "s\n";
    }
    std::cout << "{\"logits_shape\": [1, " << logitsSeqLen << ", " << vocabSize
              << "],\n";
    std::cout << " \"last_logits_sum\": " << sum << ",\n";
    std::cout << " \"last_logits_mean\": " << mean << ",\n";
    std::cout << " \"last_logits_max\": " << maxV << ",\n";
    std::cout << " \"last_logits_rms\": " << std::sqrt(sumSq / vocabSize)
              << ",\n";
    std::cout << " \"top5\": [";
    for (size_t i = 0; i < topK.size(); ++i) {
      if (i)
        std::cout << ", ";
      std::cout << "{\"token\": " << topK[i].second
                << ", \"logit\": " << topK[i].first << "}";
    }
    std::cout << "]}\n";
  }
}

} // namespace runtime
} // namespace buddy

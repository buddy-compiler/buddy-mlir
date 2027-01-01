//===- PaddleOCRRuntime.cpp - PaddleOCR-VL inference ----------------------===//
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

#include "PaddleOCRRuntime.h"
#include "buddy/runtime/core/ModelManifest.h"

#include "PaddleOCRKvCacheABI.h"
#include "buddy/Core/Container.h"
#include "llvm/Support/JSON.h"

// Multiple model runners may be linked into the same executable.
#define STBIDEF [[maybe_unused]] static
#define STB_IMAGE_IMPLEMENTATION
#include "ImagePreprocess.h"
#undef STBIDEF
#undef STB_IMAGE_IMPLEMENTATION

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

class PaddleOCRTokenizer {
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
    std::string out, bytes;
    // Match ByteFallback: a run cut short by the token limit gets one
    // replacement character per byte if it is not valid UTF-8.
    auto flushBytes = [&]() {
      if (bytes.empty())
        return;
      if (llvm::json::isUTF8(bytes))
        out += bytes;
      else
        for (size_t i = 0; i < bytes.size(); ++i)
          out += "\xEF\xBF\xBD";
      bytes.clear();
    };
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
          bytes.push_back(static_cast<char>((hi << 4) | lo));
          continue;
        }
      }
      flushBytes();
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
    flushBytes();
    return out;
  }

private:
  std::unordered_map<int64_t, std::string> idToToken_;
  std::unordered_set<int64_t> specialIds_;
};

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
    throw std::runtime_error("PaddleOCRRunner: invalid input tensor: " +
                             path.string());
  file.seekg(0);
  file.read(static_cast<char *>(data), bytes);
  if (!file)
    throw std::runtime_error("PaddleOCRRunner: short input tensor: " +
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
  // The graph and decode mask assume the prompt used at import time.
  readExact(fixed.ids, inputIds.getData(), maxSeqLen * sizeof(int64_t));
  readExact(fixed.mask, attentionMask.getData(), maxSeqLen * sizeof(int64_t));
  readExact(fixed.positions, positionIds.getData(),
            3 * maxSeqLen * sizeof(int64_t));
  if (preprocessed) {
    readExact(imagePath / (sizeof(Scalar) == 2 ? "pixel_values.f16"
                                               : "pixel_values.f32"),
              pixelValues.getData(), pixelValues.getSize() * sizeof(Scalar));
  } else {
    if (!gridH || !gridW ||
        gridH * gridW * 3 * patchSize * patchSize != pixelValues.getSize())
      throw std::runtime_error("PaddleOCRRunner: inconsistent image grid");
    std::vector<float> pixels;
    paddleocr_image::preprocessImage(imagePath.string(), gridH, gridW,
                                     patchSize, pixels);
    for (size_t i = 0; i < pixels.size(); ++i)
      pixelValues.getData()[i] = static_cast<Scalar>(pixels[i]);
  }
}

struct Model {
  std::string soPath;
  std::string weightsPath;
  std::string f32WeightsPath;
  size_t paramsSize = kDefaultParamsSize;
  size_t paramsF32Size = 0;
  size_t maxSeqLen = kDefaultMaxSeqLen;
  size_t logitsSeqLen = maxSeqLen;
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

  template <typename Scalar>
  std::vector<float> executeForward(void *symbol, const RunConfig &cfg,
                                    const std::string &prompt,
                                    double &forwardSeconds) const;
  PaddleOCRResult generate(void *prefillSym, void *decodeSym,
                           const RunConfig &cfg,
                           const PaddleOCRTokenizer &tokenizer) const;
  PaddleOCRResult run(const RunConfig &cfg);
};

template <typename Scalar>
std::vector<float> Model::executeForward(void *symbol, const RunConfig &cfg,
                                         const std::string &prompt,
                                         double &forwardSeconds) const {
  const bool suppress = cfg.suppressStats;
  namespace fs = std::filesystem;
  const size_t weightBytes = paramsSize * sizeof(Scalar);
  if (fs::file_size(weightsPath) != weightBytes)
    throw std::runtime_error("PaddleOCRRunner: weight file size does not "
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
  if (!cfg.imagePath.empty()) {
    // Legacy single-forward packages have no embedded prompt.
    FixedInputs inputs = fixed;
    const fs::path dir(cfg.imagePath);
    if (inputs.ids.empty() && inputs.mask.empty() && inputs.positions.empty() &&
        fs::is_directory(dir))
      inputs = {(dir / "input_ids.i64").string(),
                (dir / "attention_mask.i64").string(),
                (dir / "position_ids.i64").string()};
    loadImage(cfg.imagePath, inputs, maxSeqLen, gridH, gridW, patchSize,
              inputIds, pixelValues, attentionMask, positionIds);
  }

  MemRef<Scalar, 3> logits({1, logitsSeqLen, vocabSize},
                           /*needMalloc=*/false, 0);
  printLog("Calling _mlir_ciface_forward", suppress);
  if constexpr (std::is_same_v<Scalar, _Float16>) {
    if (paramsF32Size == 0 || f32WeightsPath.empty())
      throw std::runtime_error(
          "PaddleOCRRunner: missing FP32 auxiliary weights");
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

  paddleocr::requireDense(logits, {1, logitsSeqLen, vocabSize});
  const Scalar *last = &logits[(logitsSeqLen - 1) * vocabSize];
  std::vector<float> result(vocabSize);
  for (size_t i = 0; i < vocabSize; ++i)
    result[i] = static_cast<float>(last[i]);
  free(logits.release());
  return result;
}

PaddleOCRResult Model::generate(void *prefillSym, void *decodeSym,
                                const RunConfig &cfg,
                                const PaddleOCRTokenizer &tokenizer) const {
  const bool suppress = cfg.suppressStats;
  namespace fs = std::filesystem;
  const size_t weightBytes = paramsSize * sizeof(_Float16);
  if (fs::file_size(weightsPath) != weightBytes)
    throw std::runtime_error("PaddleOCRRunner: weight file size does not "
                             "match manifest precision");
  if (paramsF32Size == 0 || f32WeightsPath.empty())
    throw std::runtime_error("PaddleOCRRunner: missing FP32 auxiliary weights");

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
  PaddleOCRResult out;
  out.imageSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  paddleocr::KvForwardResult prefillRes{
      MemRef<_Float16, 3>({1, 1, vocabSize}, /*needMalloc=*/false, 0),
      MemRef<_Float16, 4>({numLayers, numKvHeads, maxSeqLen, headDim},
                          /*needMalloc=*/false, 0),
      MemRef<_Float16, 4>({numLayers, numKvHeads, maxSeqLen, headDim},
                          /*needMalloc=*/false, 0)};

  auto prefillFn = reinterpret_cast<paddleocr::PrefillKvF16Fn>(prefillSym);
  auto decodeFn = reinterpret_cast<paddleocr::DecodeKvF16Fn>(decodeSym);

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

    paddleocr::KvForwardResult decRes{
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
  const auto postStart = std::chrono::steady_clock::now();
  out.reachedEos = out.generatedTokens.back() == eosTokenId;
  out.decodedText = tokenizer.decode(out.generatedTokens, eosTokenId);
  const auto end = std::chrono::steady_clock::now();
  out.postprocessSeconds =
      std::chrono::duration<double>(end - postStart).count();
  out.ocrSeconds = std::chrono::duration<double>(end - start).count();
  printLog("Decode complete", suppress);
  return out;
}

PaddleOCRResult Model::run(const RunConfig &cfg) {
  namespace fs = std::filesystem;
  const bool suppress = cfg.suppressStats;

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
      throw std::runtime_error("PaddleOCRRunner: manifest has no weight file");
    paramsSize = parseSizeAttr(manifest, "params_size", paramsSize);
    paramsF32Size = parseSizeAttr(manifest, "params_f32_size", 0);
    f32WeightsPath = findConstantPath(manifest, "params_f32");
    maxSeqLen = parseSizeAttr(manifest, "max_seq_len", maxSeqLen);
    logitsSeqLen = parseSizeAttr(manifest, "logits_seq_len", maxSeqLen);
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
          "PaddleOCRRunner: legacy mode requires --model-so and --weights");
    soPath = cfg.modelSoPath;
    weightsPath = cfg.weightsPath;
  }
  if (cfg.maxNewTokens > 0)
    maxNewTokens =
        std::min(maxNewTokens, static_cast<size_t>(cfg.maxNewTokens));
  if (maxSeqLen <= numImageTokens || logitsSeqLen == 0 || vocabSize < 5)
    throw std::runtime_error("PaddleOCRRunner: invalid sequence dimensions");
  // A synthetic single-forward package has no embedded prompt tensors.
  // Reject stale manifests before the static kernel reads its inputs.
  if (!kvCache && fixed.ids.empty() &&
      (maxSeqLen != kDefaultMaxSeqLen || numImageTokens != kNumImageTokens ||
       numImagePatches != kDefaultNumImagePatches ||
       patchSize != kDefaultPatchSize || vocabSize != kDefaultVocabSize))
    throw std::runtime_error("PaddleOCRRunner: invalid synthetic input shape");
  PaddleOCRTokenizer tokenizer;
  if (kvCache) {
    if (precision != "f16" || logitsSeqLen != 1 || !maxNewTokens ||
        maxCacheLen <= maxSeqLen || !numLayers || !numKvHeads || !headDim ||
        !gridH || !gridW || gridH * gridW != numImagePatches)
      throw std::runtime_error("PaddleOCRRunner: invalid KV configuration");
    if (cfg.imagePath.empty() || (!fs::is_regular_file(cfg.imagePath) &&
                                  !fs::is_directory(cfg.imagePath)))
      throw std::runtime_error(
          "PaddleOCRRunner: KV inference requires --image");
    if (!tokenizer.load(vocabPath))
      throw std::runtime_error("PaddleOCRRunner: invalid tokenizer");
  }

  const std::string prompt =
      !cfg.prompts.empty() ? cfg.prompts.front() : cfg.prompt;
  if (!cfg.imagePath.empty() && !fixedPrompt.empty() && !prompt.empty() &&
      prompt != fixedPrompt)
    throw std::runtime_error("PaddleOCRRunner: this package requires prompt " +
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
    throw std::runtime_error("PaddleOCRRunner: dlopen failed: " + soPath +
                             ": " + dlerror());
  auto closeLibrary = [](void *lib) { dlclose(lib); };
  std::unique_ptr<void, decltype(closeLibrary)> library(handle, closeLibrary);
  dlerror();
  void *forward = dlsym(handle, "_mlir_ciface_forward");
  if (const char *err = dlerror()) {
    throw std::runtime_error(
        "PaddleOCRRunner: missing _mlir_ciface_forward in " + soPath + ": " +
        std::string(err));
  }

  PaddleOCRResult out;
  if (kvCache) {
    void *forwardDecode = dlsym(handle, "_mlir_ciface_forward_decode");
    if (!forwardDecode)
      throw std::runtime_error(
          "PaddleOCRRunner: missing _mlir_ciface_forward_decode");

    out = generate(forward, forwardDecode, cfg, tokenizer);
  } else if (precision == "f16") {
    out.firstLogits =
        executeForward<_Float16>(forward, cfg, prompt, out.prefillSeconds);
  } else if (precision == "f32") {
    out.firstLogits =
        executeForward<float>(forward, cfg, prompt, out.prefillSeconds);
  } else {
    throw std::runtime_error("PaddleOCRRunner: unsupported precision " +
                             precision);
  }

  out.logitsSeqLen = logitsSeqLen;
  return out;
}
} // namespace

PaddleOCRResult runPaddleOCR(const RunConfig &cfg) { return Model{}.run(cfg); }

} // namespace runtime
} // namespace buddy

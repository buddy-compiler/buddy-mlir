//===- KimiAudioRunner.cpp - Kimi-Audio-7B-Instruct FP16/W8A16 runner -----===//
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

#include "buddy/runtime/models/KimiAudioRunner.h"
#include "KimiAudioTokenizer.h"
#include "buddy/runtime/core/ModelManifest.h"

#include "buddy/Core/Container.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace buddy {
namespace runtime {

namespace {

constexpr size_t kDefaultMaxSeqLen = 64;
constexpr size_t kDefaultMaxCacheLen = 128;
constexpr size_t kDefaultVocabSize = 168448;
constexpr size_t kDefaultNumKvLayers = 34;
constexpr size_t kDefaultNumKvHeads = 4;
constexpr size_t kDefaultHeadDim = 128;
constexpr double kDefaultRopeTheta = 1000000.0;

uint16_t floatToHalf(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
  uint32_t mant = bits & 0x7FFFFFu;

  if (exp == 128) {
    if (mant == 0)
      return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | 0x7E00u);
  }
  if (exp > 15)
    return static_cast<uint16_t>(sign | 0x7BFFu);
  if (exp < -14) {
    if (exp < -24)
      return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    int shift = -14 - exp + 13;
    uint32_t roundBit = 1u << (shift - 1);
    uint32_t rounded = (mant + roundBit) >> shift;
    return static_cast<uint16_t>(sign | rounded);
  }
  uint16_t hExp = static_cast<uint16_t>((exp + 15) << 10);
  uint32_t hMant = mant >> 13;
  uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (hMant & 1u))) {
    hMant += 1;
    if (hMant == 0x400u) {
      hMant = 0;
      hExp = static_cast<uint16_t>(hExp + 0x400u);
    }
  }
  return static_cast<uint16_t>(sign | hExp | hMant);
}

/// Zero-copy read-only mmap wrapper layout-compatible with MLIR 1D MemRef ABI.
template <typename T> struct MmapWeightMemRef1D {
  T *allocated = nullptr;
  T *aligned = nullptr;
  intptr_t offset = 0;
  intptr_t sizes[1] = {0};
  intptr_t strides[1] = {1};
  size_t mappedBytes = 0;
  int fd = -1;

  void mapFile(const std::string &path) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0)
      throw std::runtime_error("KimiAudioRunner: failed to open weights: " +
                               path);
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
      ::close(fd);
      fd = -1;
      throw std::runtime_error("KimiAudioRunner: failed to stat weights: " +
                               path);
    }
    mappedBytes = static_cast<size_t>(st.st_size);
    if (mappedBytes % sizeof(T) != 0) {
      ::close(fd);
      fd = -1;
      throw std::runtime_error("KimiAudioRunner: weights size not aligned");
    }
    void *ptr = ::mmap(nullptr, mappedBytes, PROT_READ, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
      ::close(fd);
      fd = -1;
      throw std::runtime_error("KimiAudioRunner: mmap failed for " + path);
    }
    ::madvise(ptr, mappedBytes, MADV_SEQUENTIAL);
    allocated = reinterpret_cast<T *>(ptr);
    aligned = allocated;
    offset = 0;
    sizes[0] = static_cast<intptr_t>(mappedBytes / sizeof(T));
    strides[0] = 1;
  }

  ~MmapWeightMemRef1D() {
    if (allocated && mappedBytes > 0)
      ::munmap(allocated, mappedBytes);
    if (fd >= 0)
      ::close(fd);
  }
};

struct PrefillResults {
  MemRef<float, 3> textLogits;
  MemRef<float, 3> audioLogits;
  MemRef<uint16_t, 4> prefillK;
  MemRef<uint16_t, 4> prefillV;
};

struct DecodeResults {
  MemRef<float, 3> textLogits;
  MemRef<float, 3> audioLogits;
  MemRef<uint16_t, 4> newK;
  MemRef<uint16_t, 4> newV;
};

// Single-weight ABI (f16)
using PrefillFn1 = void (*)(PrefillResults *, void *, MemRef<int64_t, 2> *,
                            MemRef<uint16_t, 4> *, MemRef<uint16_t, 4> *,
                            MemRef<uint16_t, 4> *);
using DecodeFn1 = void (*)(DecodeResults *, void *, MemRef<int64_t, 2> *,
                           MemRef<uint16_t, 4> *, MemRef<uint16_t, 4> *,
                           MemRef<uint16_t, 4> *, MemRef<uint16_t, 4> *,
                           MemRef<uint16_t, 4> *);

// Dual-weight ABI (w8a16: %arg0=f16, %arg1=i8)
using PrefillFn2 = void (*)(PrefillResults *, void *, void *,
                            MemRef<int64_t, 2> *, MemRef<uint16_t, 4> *,
                            MemRef<uint16_t, 4> *, MemRef<uint16_t, 4> *);
using DecodeFn2 = void (*)(DecodeResults *, void *, void *,
                           MemRef<int64_t, 2> *, MemRef<uint16_t, 4> *,
                           MemRef<uint16_t, 4> *, MemRef<uint16_t, 4> *,
                           MemRef<uint16_t, 4> *, MemRef<uint16_t, 4> *);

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

double parseDoubleAttr(const ModelManifest &manifest, const char *key,
                       double fallback) {
  auto it = manifest.moduleAttrs.find(key);
  if (it == manifest.moduleAttrs.end() || it->second.empty())
    return fallback;
  return std::stod(it->second);
}

bool parseBoolAttr(const ModelManifest &manifest, const char *key,
                   bool fallback) {
  auto it = manifest.moduleAttrs.find(key);
  if (it == manifest.moduleAttrs.end() || it->second.empty())
    return fallback;
  return it->second == "true" || it->second == "ON" || it->second == "1";
}

std::string findConstantPath(const ModelManifest &manifest,
                             const std::string &name) {
  for (const auto &c : manifest.constants) {
    if (c.name == name)
      return c.path;
  }
  return "";
}

void fillRopeCosSin(uint16_t *cosOut, uint16_t *sinOut,
                    const std::vector<int64_t> &positions, size_t headDim,
                    double ropeTheta) {
  const size_t half = headDim / 2;
  std::vector<double> invFreq(half);
  for (size_t i = 0; i < half; ++i) {
    invFreq[i] = 1.0 / std::pow(ropeTheta, (2.0 * static_cast<double>(i)) /
                                               static_cast<double>(headDim));
  }
  for (size_t s = 0; s < positions.size(); ++s) {
    double pos = static_cast<double>(positions[s]);
    uint16_t *cRow = cosOut + s * headDim;
    uint16_t *sRow = sinOut + s * headDim;
    for (size_t i = 0; i < half; ++i) {
      double angle = pos * invFreq[i];
      uint16_t cVal = floatToHalf(static_cast<float>(std::cos(angle)));
      uint16_t sVal = floatToHalf(static_cast<float>(std::sin(angle)));
      cRow[i] = cVal;
      cRow[i + half] = cVal;
      sRow[i] = sVal;
      sRow[i + half] = sVal;
    }
  }
}

int64_t argmaxRow(const float *logits, size_t n) {
  size_t best = 0;
  float bestVal = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < n; ++i) {
    if (logits[i] > bestVal) {
      bestVal = logits[i];
      best = i;
    }
  }
  return static_cast<int64_t>(best);
}

double getPeakRssMiB() {
  struct rusage ru{};
  if (::getrusage(RUSAGE_SELF, &ru) != 0)
    return 0.0;
  return static_cast<double>(ru.ru_maxrss) / 1024.0;
}

} // namespace

void KimiAudioRunner::run(const RunConfig &cfg) {
  const bool suppress = cfg.suppressStats;
  if (cfg.prompt.empty() && cfg.prompts.empty())
    throw std::runtime_error("KimiAudioRunner: pass --prompt or --prompt-file");
  if (cfg.prompts.size() > 1)
    throw std::runtime_error(
        "KimiAudioRunner: only single-prompt inference is implemented");

  std::string soPath;
  std::string weightsPath;
  std::string weightsI8Path;
  std::string vocabPath;
  size_t maxSeqLen = kDefaultMaxSeqLen;
  size_t maxCacheLen = kDefaultMaxCacheLen;
  size_t vocabSize = kDefaultVocabSize;
  size_t numKvLayers = kDefaultNumKvLayers;
  size_t numKvHeads = kDefaultNumKvHeads;
  size_t headDim = kDefaultHeadDim;
  double ropeTheta = kDefaultRopeTheta;
  bool kvCacheEnabled = true;

  if (!cfg.raxPath.empty()) {
    ModelManifest manifest = ModelManifest::loadFromRax(cfg.raxPath);
    soPath = manifest.soPath;
    weightsPath = findConstantPath(manifest, "params");
    weightsI8Path = findConstantPath(manifest, "params_i8");
    if (weightsPath.empty() && !manifest.weightPaths.empty())
      weightsPath = manifest.weightPaths.front();
    if (weightsPath.empty())
      throw std::runtime_error("KimiAudioRunner: manifest has no weight file");
    vocabPath = manifest.vocabPath;
    maxSeqLen = parseSizeAttr(manifest, "max_seq_len", maxSeqLen);
    maxCacheLen = parseSizeAttr(manifest, "max_cache_len", maxCacheLen);
    vocabSize = parseSizeAttr(manifest, "vocab_size", vocabSize);
    numKvLayers = parseSizeAttr(manifest, "num_kv_layers", numKvLayers);
    numKvHeads = parseSizeAttr(manifest, "num_kv_heads", numKvHeads);
    headDim = parseSizeAttr(manifest, "head_dim", headDim);
    ropeTheta = parseDoubleAttr(manifest, "rope_theta", ropeTheta);
    kvCacheEnabled = parseBoolAttr(manifest, "kv_cache", true);
  } else {
    if (cfg.modelSoPath.empty() || cfg.weightsPath.empty() ||
        cfg.vocabPath.empty())
      throw std::runtime_error("KimiAudioRunner: legacy mode requires "
                               "--model-so, --weights, and --vocab");
    soPath = cfg.modelSoPath;
    weightsPath = cfg.weightsPath;
    vocabPath = cfg.vocabPath;
    std::filesystem::path p1 =
        std::filesystem::path(weightsPath).parent_path() / "arg1.data";
    if (std::filesystem::exists(p1))
      weightsI8Path = p1.string();
  }

  const bool hasI8Weights = !weightsI8Path.empty();
  const std::string prompt =
      !cfg.prompts.empty() ? cfg.prompts.front() : cfg.prompt;
  const int maxNewTokens = cfg.maxNewTokens > 0 ? cfg.maxNewTokens : 32;

  printLog("Model .so : " + soPath, suppress);
  printLog("Weights0  : " + weightsPath, suppress);
  if (hasI8Weights)
    printLog("Weights1  : " + weightsI8Path + " (int8)", suppress);
  printLog("Tokenizer : " + vocabPath, suppress);

  const auto tTok0 = std::chrono::high_resolution_clock::now();
  kimi::TiktokenBPE tokenizer;
  tokenizer.load(vocabPath);
  std::vector<int64_t> promptIds = tokenizer.encode(prompt);
  if (promptIds.empty())
    throw std::runtime_error("KimiAudioRunner: prompt encoded to 0 tokens");
  if (promptIds.size() > maxSeqLen)
    promptIds.resize(maxSeqLen);
  const auto tTok1 = std::chrono::high_resolution_clock::now();
  const double tokSec = std::chrono::duration<double>(tTok1 - tTok0).count();

  const auto tMap0 = std::chrono::high_resolution_clock::now();
  MmapWeightMemRef1D<uint16_t> weightsF16;
  weightsF16.mapFile(weightsPath);
  MmapWeightMemRef1D<int8_t> weightsI8;
  if (hasI8Weights)
    weightsI8.mapFile(weightsI8Path);
  const auto tMap1 = std::chrono::high_resolution_clock::now();
  const double mapSec = std::chrono::duration<double>(tMap1 - tMap0).count();

  void *handle = ::dlopen(soPath.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle)
    throw std::runtime_error("KimiAudioRunner: dlopen failed: " + soPath +
                             ": " + ::dlerror());
  ::dlerror();
  void *prefillSym = ::dlsym(handle, "_mlir_ciface_forward");
  if (const char *err = ::dlerror()) {
    ::dlclose(handle);
    throw std::runtime_error("KimiAudioRunner: missing _mlir_ciface_forward: " +
                             std::string(err));
  }
  void *decodeSym = nullptr;
  if (kvCacheEnabled) {
    ::dlerror();
    decodeSym = ::dlsym(handle, "_mlir_ciface_forward_decode");
    if (::dlerror())
      decodeSym = nullptr;
  }

  const size_t promptLen = promptIds.size();
  const size_t padLen = maxSeqLen - promptLen;
  MemRef<int64_t, 2> prefillIds({1, maxSeqLen}, kimi::TiktokenBPE::kPadId);
  std::vector<int64_t> prefillPos(maxSeqLen, 0);
  for (size_t i = 0; i < promptLen; ++i) {
    prefillIds.getData()[padLen + i] = promptIds[i];
    prefillPos[padLen + i] = static_cast<int64_t>(i);
  }

  MemRef<uint16_t, 4> prefillCos({1, 1, maxSeqLen, headDim}, uint16_t{0});
  MemRef<uint16_t, 4> prefillSin({1, 1, maxSeqLen, headDim}, uint16_t{0});
  fillRopeCosSin(prefillCos.getData(), prefillSin.getData(), prefillPos,
                 headDim, ropeTheta);

  const uint16_t zeroF16 = floatToHalf(0.0f);
  const uint16_t negInfF16 = floatToHalf(-10000.0f);
  MemRef<uint16_t, 4> prefillMask({1, 1, maxSeqLen, maxSeqLen}, negInfF16);
  for (size_t i = 0; i < maxSeqLen; ++i) {
    uint16_t *row = prefillMask.getData() + i * maxSeqLen;
    if (i < padLen) {
      row[i] = zeroF16;
    } else {
      for (size_t j = padLen; j <= i; ++j)
        row[j] = zeroF16;
    }
  }

  PrefillResults prefillRes = {
      MemRef<float, 3>({1, 1, vocabSize}, false, 0),
      MemRef<float, 3>({1, 1, vocabSize}, false, 0),
      MemRef<uint16_t, 4>({numKvLayers, numKvHeads, maxSeqLen, headDim}, false,
                          0),
      MemRef<uint16_t, 4>({numKvLayers, numKvHeads, maxSeqLen, headDim}, false,
                          0)};

  const auto tPre0 = std::chrono::high_resolution_clock::now();
  if (hasI8Weights) {
    reinterpret_cast<PrefillFn2>(prefillSym)(
        &prefillRes, &weightsF16, &weightsI8, &prefillIds, &prefillCos,
        &prefillSin, &prefillMask);
  } else {
    reinterpret_cast<PrefillFn1>(prefillSym)(&prefillRes, &weightsF16,
                                             &prefillIds, &prefillCos,
                                             &prefillSin, &prefillMask);
  }
  const auto tPre1 = std::chrono::high_resolution_clock::now();
  const double prefillSec =
      std::chrono::duration<double>(tPre1 - tPre0).count();

  int64_t nextTextToken = argmaxRow(prefillRes.textLogits.getData(), vocabSize);
  int64_t nextAudioToken =
      argmaxRow(prefillRes.audioLogits.getData(), vocabSize);

  std::vector<int64_t> generatedTextIds = {nextTextToken};
  std::vector<int64_t> generatedAudioIds = {nextAudioToken};

  const size_t maxPastLen = maxCacheLen - 1;
  MemRef<uint16_t, 4> cacheK({numKvLayers, numKvHeads, maxPastLen, headDim},
                             uint16_t{0});
  MemRef<uint16_t, 4> cacheV({numKvLayers, numKvHeads, maxPastLen, headDim},
                             uint16_t{0});

  if (decodeSym && maxNewTokens > 1 && promptLen < maxPastLen) {
    for (size_t l = 0; l < numKvLayers; ++l) {
      for (size_t h = 0; h < numKvHeads; ++h) {
        const size_t srcBase =
            ((l * numKvHeads + h) * maxSeqLen + padLen) * headDim;
        const size_t dstBase = (l * numKvHeads + h) * maxPastLen * headDim;
        std::memcpy(cacheK.getData() + dstBase,
                    prefillRes.prefillK.getData() + srcBase,
                    promptLen * headDim * sizeof(uint16_t));
        std::memcpy(cacheV.getData() + dstBase,
                    prefillRes.prefillV.getData() + srcBase,
                    promptLen * headDim * sizeof(uint16_t));
      }
    }
  }

  ::free(prefillRes.textLogits.release());
  ::free(prefillRes.audioLogits.release());
  ::free(prefillRes.prefillK.release());
  ::free(prefillRes.prefillV.release());

  double decodeSec = 0.0;
  size_t decodeSteps = 0;
  size_t curCacheLen = promptLen;

  auto isStopToken = [](int64_t id) {
    return id == kimi::TiktokenBPE::kEosId ||
           id == kimi::TiktokenBPE::kImMsgEndId ||
           id == kimi::TiktokenBPE::kKimiaTextEosId;
  };

  if (decodeSym && maxNewTokens > 1 && !isStopToken(nextTextToken)) {
    MemRef<int64_t, 2> decIds({1, 1}, int64_t{0});
    MemRef<uint16_t, 4> decCos({1, 1, 1, headDim}, uint16_t{0});
    MemRef<uint16_t, 4> decSin({1, 1, 1, headDim}, uint16_t{0});
    MemRef<uint16_t, 4> decMask({1, 1, 1, maxCacheLen}, negInfF16);

    for (int step = 1; step < maxNewTokens; ++step) {
      if (curCacheLen >= maxPastLen)
        break;
      decIds.getData()[0] = nextTextToken;
      std::vector<int64_t> posVec = {static_cast<int64_t>(curCacheLen)};
      fillRopeCosSin(decCos.getData(), decSin.getData(), posVec, headDim,
                     ropeTheta);
      for (size_t j = 0; j < maxCacheLen; ++j)
        decMask.getData()[j] =
            (j < curCacheLen || j == maxPastLen) ? zeroF16 : negInfF16;

      DecodeResults decRes = {
          MemRef<float, 3>({1, 1, vocabSize}, false, 0),
          MemRef<float, 3>({1, 1, vocabSize}, false, 0),
          MemRef<uint16_t, 4>({numKvLayers, numKvHeads, 1, headDim}, false, 0),
          MemRef<uint16_t, 4>({numKvLayers, numKvHeads, 1, headDim}, false, 0)};

      const auto tD0 = std::chrono::high_resolution_clock::now();
      if (hasI8Weights) {
        reinterpret_cast<DecodeFn2>(decodeSym)(&decRes, &weightsF16, &weightsI8,
                                               &decIds, &cacheK, &cacheV,
                                               &decCos, &decSin, &decMask);
      } else {
        reinterpret_cast<DecodeFn1>(decodeSym)(&decRes, &weightsF16, &decIds,
                                               &cacheK, &cacheV, &decCos,
                                               &decSin, &decMask);
      }
      const auto tD1 = std::chrono::high_resolution_clock::now();
      decodeSec += std::chrono::duration<double>(tD1 - tD0).count();
      decodeSteps += 1;

      nextTextToken = argmaxRow(decRes.textLogits.getData(), vocabSize);
      nextAudioToken = argmaxRow(decRes.audioLogits.getData(), vocabSize);
      generatedTextIds.push_back(nextTextToken);
      generatedAudioIds.push_back(nextAudioToken);

      for (size_t l = 0; l < numKvLayers; ++l) {
        for (size_t h = 0; h < numKvHeads; ++h) {
          const size_t srcBase = (l * numKvHeads + h) * headDim;
          const size_t dstBase =
              ((l * numKvHeads + h) * maxPastLen + curCacheLen) * headDim;
          std::memcpy(cacheK.getData() + dstBase,
                      decRes.newK.getData() + srcBase,
                      headDim * sizeof(uint16_t));
          std::memcpy(cacheV.getData() + dstBase,
                      decRes.newV.getData() + srcBase,
                      headDim * sizeof(uint16_t));
        }
      }
      curCacheLen += 1;

      ::free(decRes.textLogits.release());
      ::free(decRes.audioLogits.release());
      ::free(decRes.newK.release());
      ::free(decRes.newV.release());

      if (isStopToken(nextTextToken))
        break;
    }
  }

  std::cout << tokenizer.decode(generatedTextIds) << "\n";

  if (!suppress) {
    const double prefillTps =
        prefillSec > 0.0 ? static_cast<double>(maxSeqLen) / prefillSec : 0.0;
    const double decodeTps =
        decodeSec > 0.0 ? static_cast<double>(decodeSteps) / decodeSec : 0.0;
    std::cerr << std::fixed << std::setprecision(4);
    std::cerr << "\n\033[33;1m[Kimi-Audio Stats]\033[0m\n";
    std::cerr << "  precision       : " << (hasI8Weights ? "w8a16" : "f16")
              << "\n";
    std::cerr << "  prompt_tokens   : " << promptLen << " (static prefill "
              << maxSeqLen << ")\n";
    std::cerr << "  tokenize_time   : " << tokSec << "s\n";
    std::cerr << "  weight_mmap     : " << mapSec << "s\n";
    std::cerr << "  prefill_time    : " << prefillSec << "s (" << prefillTps
              << " tok/s over " << maxSeqLen << " pos)\n";
    std::cerr << "  decode_time     : " << decodeSec << "s (" << decodeTps
              << " tok/s, " << decodeSteps << " steps)\n";
    std::cerr << "  total_infer     : " << (prefillSec + decodeSec) << "s\n";
    std::cerr << "  peak_rss_mib    : " << getPeakRssMiB() << " MiB\n";
    std::cerr << "  text_token_ids  : [";
    for (size_t i = 0; i < generatedTextIds.size(); ++i)
      std::cerr << (i ? ", " : "") << generatedTextIds[i];
    std::cerr << "]\n";
    std::cerr << "  audio_token_ids : [";
    for (size_t i = 0; i < generatedAudioIds.size(); ++i)
      std::cerr << (i ? ", " : "") << generatedAudioIds[i];
    std::cerr << "]\n";
  }

  ::dlclose(handle);
}

} // namespace runtime
} // namespace buddy

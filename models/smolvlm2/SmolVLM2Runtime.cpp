//===- SmolVLM2Runtime.cpp - Image and text generation -------------------===//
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

#include "SmolVLM2Runtime.h"
#include "SmolVLM2KvCache.h"
#include "SmolVLM2Tokenizer.h"
#include "buddy/runtime/core/ModelManifest.h"
#include "buddy/runtime/core/RaxDependenciesHandle.h"
#include "buddy/runtime/llm/Sampler.h"

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "../common/ImagePreprocess.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <dlfcn.h>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace buddy::runtime::smolvlm2 {
namespace {
using Clock = std::chrono::steady_clock;

double ms(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

struct Mapping {
  void *data;
  size_t bytes;
  Mapping(const std::string &path, size_t size) : bytes(size) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat st{};
    if (fd < 0 || fstat(fd, &st) || st.st_size != static_cast<off_t>(size)) {
      if (fd >= 0)
        close(fd);
      throw std::runtime_error("Missing or incompatible SmolVLM2 weight pack");
    }
    data = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (data == MAP_FAILED)
      throw std::runtime_error("Cannot map SmolVLM2 weights");
  }
  Mapping(const Mapping &) = delete;
  Mapping &operator=(const Mapping &) = delete;
  ~Mapping() { munmap(data, bytes); }
};

// A borrowed 1-D ranked memref descriptor for a slice of the mapped pack.
template <typename T> struct Weights {
  T *allocated;
  T *aligned;
  intptr_t offset = 0;
  intptr_t length;
  intptr_t stride = 1;
  Weights(T *base, size_t n) : allocated(base), aligned(base), length(n) {}
};

template <typename T>
MemRef<T, 5> loadPixels(const std::string &path, size_t img) {
  auto imageData = image::loadRGB(path);
  if (!imageData)
    throw std::runtime_error("Cannot decode image: " + path);
  if (imageData->width != static_cast<int>(img) ||
      imageData->height != static_cast<int>(img))
    *imageData = image::resizeBicubicPillow(*imageData, img, img);
  MemRef<T, 5> pixels(std::vector<size_t>{1, 1, 3, img, img});
  auto *dst = pixels.getData();
  for (size_t i = 0; i < img * img; ++i)
    for (size_t c = 0; c < 3; ++c)
      dst[c * img * img + i] =
          static_cast<T>(imageData->data[3 * i + c] / 127.5f - 1.0f);
  return pixels;
}

template <typename T>
void runGeneration(const RunConfig &cfg, const ModelManifest &manifest,
                   void *library, ResultCallback onResult,
                   TokenCallback onToken) {
  using Vision = void (*)(MemRef<T, 2> *, Weights<T> *, MemRef<T, 5> *);
  using Text = void (*)(StepResult<T> *, Weights<T> *, MemRef<int64_t, 2> *,
                        MemRef<T, 2> *, MemRef<int64_t, 1> *);
  using Decode = void (*)(StepResult<T> *, Weights<T> *, MemRef<int64_t, 1> *,
                          MemRef<int64_t, 1> *, MemRef<T, 2> *, MemRef<T, 2> *,
                          MemRef<T, 2> *);
  auto vision = reinterpret_cast<Vision>(dlsym(library, "_mlir_ciface_vision"));
  auto text = reinterpret_cast<Text>(dlsym(library, "_mlir_ciface_text"));
  auto decode = reinterpret_cast<Decode>(dlsym(library, "_mlir_ciface_decode"));
  if (!vision || !text || !decode)
    throw std::runtime_error("Missing SmolVLM2 stage entry point");
  auto attr = [&](const char *key) -> size_t {
    return std::stoull(manifest.moduleAttrs.at(key));
  };
  const size_t nv = attr("vision_elements"), nt = attr("shared_text_elements");
  const size_t layers = attr("kv_layers"), width = attr("kv_width");
  size_t img = attr("image_size"), seq = attr("max_seq_len");
  size_t count = attr("num_image_tokens"), vocab = attr("vocab_size");
  if (seq <= count || !img || !vocab || !nv || !nt || !layers || !width ||
      manifest.weightPaths.empty())
    throw std::runtime_error("Invalid SmolVLM2 manifest");
  size_t shortSeq = 0;
  Text shortText = nullptr;
  Decode shortDecode = nullptr;
  if (manifest.moduleAttrs.count("short_seq_len")) {
    shortSeq = attr("short_seq_len");
    shortText =
        reinterpret_cast<Text>(dlsym(library, "_mlir_ciface_text_short"));
    shortDecode =
        reinterpret_cast<Decode>(dlsym(library, "_mlir_ciface_decode_short"));
    if (shortSeq <= count || shortSeq >= seq || !shortText || !shortDecode)
      throw std::runtime_error("Invalid SmolVLM2 short context stages");
  }
  Mapping map(manifest.weightPaths.front(), (nv + nt) * sizeof(T));
  auto *base = static_cast<T *>(map.data);
  Weights<T> vw(base, nv), tw(base + nv, nt);
  Tokenizer tokenizer(manifest.vocabPath, vocab);
  auto prompts = cfg.prompts;
  if (prompts.empty())
    prompts.push_back(cfg.prompt);
  for (const auto &prompt : prompts) {
    auto start = Clock::now();
    auto tokens = tokenizer.prompt(prompt, seq - count);
    const size_t inputSize = tokens.size() + count;
    const size_t capacity = inputSize <= shortSeq ? shortSeq : seq;
    MemRef<int64_t, 2> ids(std::vector<size_t>{1, capacity - count},
                           int64_t{2});
    std::copy(tokens.begin(), tokens.end(), ids.getData());
    auto pixels = loadPixels<T>(cfg.imagePath, img);
    MemRef<T, 2> features(std::vector<size_t>{count, attr("hidden_size")},
                          false, 0);
    buddy::Sampler sampler(cfg.samplerConfig);
    Result result{};
    result.inputTokens = inputSize;
    auto &generated = result.tokens;
    std::vector<float> scores(vocab);
    std::string pending;
    MemRef<int64_t, 1> position(std::vector<size_t>{1}, int64_t(inputSize - 1));
    MemRef<int64_t, 1> token(std::vector<size_t>{1});
    KvCache<T> cache(vocab, layers, width, inputSize, capacity);
    auto &prefill = cache.prefill;
    auto prefillFn = capacity == seq ? text : shortText;
    auto decodeFn = capacity == seq ? decode : shortDecode;
    auto begin = Clock::now();
    vision(&features, &vw, &pixels);
    auto boundary = Clock::now();
    prefillFn(&prefill, &tw, &ids, &features, &position);
    auto firstEnd = Clock::now();
    auto firstToken = firstEnd;
    std::copy_n(prefill.logits.getData(), vocab, scores.begin());
    for (;;) {
      const size_t valid = cache.position();
      if (!std::all_of(scores.begin(), scores.end(),
                       [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("Non-finite SmolVLM2 logits");
      if (generated.empty()) {
        auto best = std::max_element(scores.begin(), scores.end());
        result.top1 = best - scores.begin();
        result.logit = *best;
      }
      const int next = sampler.sample(scores.data(), vocab, generated);
      const bool eos = next == tokenizer.eos();
      generated.push_back(next);
      const bool limit =
          cfg.maxNewTokens > 0 &&
          generated.size() >= static_cast<size_t>(cfg.maxNewTokens);
      const bool done = eos || limit || valid == seq;
      auto delta = tokenizer.decode(next, pending, done);
      result.text += delta;
      if (onToken)
        onToken(generated.size() - 1, next, delta, eos);
      if (generated.size() == 1)
        firstToken = Clock::now();
      if (done) {
        result.finishReason = eos ? "eos" : limit ? "length" : "context_length";
        break;
      }
      // Delay promotion until the next decode is guaranteed to run.
      if (cache.full()) {
        cache.grow(seq);
        decodeFn = decode;
      }
      token.getData()[0] = next;
      position.getData()[0] = valid;
      StepResult<T> step(vocab, layers, width, 1);
      decodeFn(&step, &tw, &token, &position, &prefill.keys, &prefill.values,
               &cache.mask);
      cache.append(step);
      std::copy_n(step.logits.getData(), vocab, scores.begin());
    }
    auto finish = Clock::now();
    result.preprocessMs = ms(start, begin);
    result.visionMs = ms(begin, boundary);
    result.textMs = ms(boundary, firstEnd);
    result.forwardMs = ms(begin, firstEnd);
    result.ttftMs = ms(start, firstToken);
    result.decodeMs = ms(firstToken, finish);
    result.generationMs = ms(begin, finish);
    onResult(std::move(result));
  }
}
} // namespace

void run(const RunConfig &cfg, ResultCallback finish, TokenCallback token) {
  if (cfg.raxPath.empty() || cfg.imagePath.empty())
    throw std::runtime_error(
        "SmolVLM2 requires --model, --image and --prompt or --prompt-file");
  auto manifest = ModelManifest::loadFromRax(cfg.raxPath);
  RaxDependenciesHandle deps(manifest.dependentSoPaths, "SmolVLM2");
  std::unique_ptr<void, int (*)(void *)> library(
      dlopen(manifest.soPath.c_str(), RTLD_NOW | RTLD_LOCAL), dlclose);
  if (!library)
    throw std::runtime_error(dlerror());
  auto precision = manifest.moduleAttrs.at("precision");
  if (precision == "f32")
    runGeneration<float>(cfg, manifest, library.get(), finish, token);
  else if (precision == "f16")
    runGeneration<_Float16>(cfg, manifest, library.get(), finish, token);
  else
    throw std::runtime_error("Unsupported SmolVLM2 precision");
}
} // namespace buddy::runtime::smolvlm2

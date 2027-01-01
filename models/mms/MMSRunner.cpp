//===- MMSRunner.cpp - MMS (VITS) text-to-speech runner
//--------------------------===//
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
#include "buddy/runtime/models/MMSRunner.h"
#include "MMSConfig.h"
#include "buddy/runtime/core/ModelManifest.h"

#include "buddy/Core/Container.h"

#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace buddy {
namespace runtime {

namespace {

constexpr size_t kDefaultFlowSize = 192;
constexpr size_t kDefaultAudioRate = 256; // prod(upsample_rates) = 8*8*2*2
constexpr size_t kDefaultParamsSize = 14327424;

using ForwardFn = void (*)(MemRef<float, 2> *, MemRef<float, 1> *,
                           MemRef<float, 3> *);

void printLog(const std::string &msg, bool suppress) {
  if (!suppress)
    std::cerr << "\033[34;1m[Log] \033[0m" << msg << "\n";
}

size_t parseSizeAttr(const ModelManifest &manifest, const char *key) {
  auto it = manifest.moduleAttrs.find(key);
  if (it == manifest.moduleAttrs.end() || it->second.empty())
    throw std::runtime_error(
        std::string("MMSRunner: missing manifest attribute: ") + key);
  size_t value = 0;
  const auto &text = it->second;
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (result.ec != std::errc() || result.ptr != text.data() + text.size() ||
      value == 0 ||
      value > static_cast<size_t>(std::numeric_limits<intptr_t>::max()))
    throw std::runtime_error(
        std::string("MMSRunner: invalid manifest attribute: ") + key);
  return value;
}

size_t checkedProduct(size_t lhs, size_t rhs) {
  const auto maxElements =
      static_cast<size_t>(std::numeric_limits<intptr_t>::max()) / sizeof(float);
  if (lhs > maxElements / rhs)
    throw std::runtime_error(
        "MMSRunner: tensor size exceeds addressable memory");
  return lhs * rhs;
}

std::string findConstantPath(const ModelManifest &manifest,
                             const std::string &name) {
  for (const auto &constant : manifest.constants)
    if (constant.name == name)
      return constant.path;
  return "";
}

// Only the mapping owns the pages. MemRef views passed to compiled stages
// borrow the aligned pointer and leave the allocation pointer null.
struct WeightView : MemRef<float, 1> {
  WeightView(float *base, size_t count) : MemRef<float, 1>({count}, false, 0) {
    aligned = base;
  }
};

class MappedWeights {
public:
  MappedWeights(const std::string &path, size_t count)
      : bytes(checkedProduct(count, 1) * sizeof(float)) {
    if (path.empty())
      throw std::runtime_error("MMSRunner: missing weight file in manifest");
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0)
      throw std::runtime_error("MMSRunner: cannot open weights: " + path);
    struct stat info;
    if (fstat(fd, &info) || !S_ISREG(info.st_mode) ||
        info.st_size != static_cast<off_t>(bytes)) {
      close(fd);
      throw std::runtime_error(
          "MMSRunner: weight file size does not match params_size");
    }
    base = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED)
      throw std::runtime_error("MMSRunner: cannot map weights: " + path);
  }

  MappedWeights(const MappedWeights &) = delete;
  MappedWeights &operator=(const MappedWeights &) = delete;
  ~MappedWeights() { munmap(base, bytes); }

  float *data() const { return static_cast<float *>(base); }
  size_t size() const { return bytes / sizeof(float); }

private:
  void *base;
  size_t bytes;
};

template <typename Fn> Fn kernel(void *handle, const char *name) {
  dlerror();
  auto fn = reinterpret_cast<Fn>(dlsym(handle, name));
  if (const char *err = dlerror())
    throw std::runtime_error("MMSRunner: " + std::string(err));
  return fn;
}

// The English checkpoint uses ten rational quadratic bins on [-5, 5].
// Outside that interval the learned transform is the identity.
float inverseSpline(float y, const float *params, size_t stride) {
  constexpr int bins = 10;
  constexpr float bound = 5.f, minimum = 1e-3f;
  if (!std::isfinite(y))
    throw std::runtime_error("MMSRunner: non-finite duration input");
  if (y <= -bound || y >= bound)
    return y;
  auto boundaries = [&](int start) {
    std::array<float, bins + 1> edges;
    float logits[bins];
    for (int i = 0; i < bins; ++i)
      logits[i] =
          params[(start + i) * stride] / std::sqrt(float(kDefaultFlowSize));
    const float maximum = *std::max_element(logits, logits + bins);
    float sum = 0;
    for (float &logit : logits) {
      logit = std::exp(logit - maximum);
      sum += logit;
    }
    edges[0] = -bound;
    double cumulative = 0;
    for (int i = 0; i < bins - 1; ++i) {
      cumulative += minimum + (1.f - bins * minimum) * (logits[i] / sum);
      edges[i + 1] = 2 * bound * static_cast<float>(cumulative) - bound;
    }
    edges[bins] = bound;
    return edges;
  };
  auto derivative = [&](int i) {
    if (i == 0 || i == bins)
      return 1.f;
    const float value = params[(2 * bins + i - 1) * stride];
    return minimum + (value > 20.f ? value : std::log1p(std::exp(value)));
  };

  const auto xEdges = boundaries(0), yEdges = boundaries(bins);
  const int i =
      std::upper_bound(yEdges.begin(), yEdges.end(), y) - yEdges.begin() - 1;
  if (i < 0 || i >= bins)
    throw std::runtime_error("MMSRunner: invalid duration bin");
  const float width = xEdges[i + 1] - xEdges[i];
  const float height = yEdges[i + 1] - yEdges[i];
  const float slope = height / width, left = derivative(i),
              offset = y - yEdges[i];
  const float term = offset * (left + derivative(i + 1) - 2 * slope);
  const float a = height * (slope - left) + term;
  const float b = height * left - term;
  const float c = -slope * offset;
  const float discriminant = b * b - 4 * a * c;
  if (!(discriminant >= 0))
    throw std::runtime_error("MMSRunner: invalid duration spline");
  return xEdges[i] + width * ((2 * c) / (-b - std::sqrt(discriminant)));
}

// The finite receptive field lets adjacent blocks share context without
// blending or dropping samples. The last channel masks every padded frame.
template <size_t Rank>
std::vector<float> windowed(
    const std::vector<float> &input, size_t frames, size_t window,
    size_t context, size_t rate, const MappedWeights &weights, size_t offset,
    void (*fn)(MemRef<float, Rank> *, MemRef<float, 1> *, MemRef<float, 3> *)) {
  constexpr size_t channels = kDefaultFlowSize;
  constexpr size_t outChannels = Rank == 2 ? 1 : channels;
  WeightView params(weights.data() + offset, weights.size() - offset);
  std::vector<float> output(outChannels * frames * rate);
  MemRef<float, 3> block({1, channels + 1, window});
  size_t written = 0;
  while (written < frames) {
    const size_t start = written ? written - context : 0;
    const size_t length = std::min(window, frames - start);
    const size_t end =
        start + length == frames ? frames : start + length - context;
    float *data = block.getData();
    std::fill_n(data, block.getSize(), 0.f);
    for (size_t c = 0; c < channels; ++c)
      std::copy_n(input.data() + c * frames + start, length, data + c * window);
    std::fill_n(data + channels * window, length, 1.f);
    std::vector<size_t> shape = {1, window * rate};
    if constexpr (Rank == 3)
      shape = {1, channels, window};
    MemRef<float, Rank> result(shape, false, 0);
    fn(&result, &params, &block);
    if (!result.getData() || result.getSize() != outChannels * window * rate ||
        result.getStrides()[Rank - 1] != 1)
      throw std::runtime_error("MMSRunner: invalid decoded window");
    for (size_t c = 0; c < outChannels; ++c)
      std::copy_n(&result[(c * window + written - start) * rate],
                  (end - written) * rate,
                  output.data() + (c * frames + written) * rate);
    written = end;
  }
  return output;
}

// Inference-only VITS stages for facebook/mms-tts-eng. The training-only
// posterior encoder and duration posterior are not part of synthesis.
class Speech {
  using EncoderFn = void (*)(MemRef<float, 3> *, MemRef<float, 1> *,
                             MemRef<int64_t, 3> *);
  using StageFn = void (*)(MemRef<float, 3> *, MemRef<float, 1> *,
                           MemRef<float, 3> *);
  static constexpr size_t channels = kDefaultFlowSize, tokens = mms::max_tokens;
  static constexpr size_t maxFrames = 4096;
  static constexpr size_t couplings = 3;
  // Four WaveNet couplings with four radius-2 layers each. The HiFi-GAN
  // receptive field spans 13 frames on either side of a decoded frame.
  static constexpr size_t flowContext = 32, speechContext = 13;
  MappedWeights weights;
  EncoderFn encoder;
  StageFn duration, flow;
  ForwardFn decoder;
  std::array<int, 128> vocab;
  int dash = -1;

  std::vector<int64_t> tokenize(const std::string &text) const {
    if (text.find('\0') != std::string::npos || text.size() > 16384)
      throw std::invalid_argument("MMSRunner: invalid or oversized input");
    std::vector<int64_t> ids{0};
    for (size_t i = 0; i < text.size(); ++i) {
      unsigned char c = text[i];
      if (c >= 'A' && c <= 'Z')
        c += 'a' - 'A';
      int id = c < vocab.size() ? vocab[c] : -1;
      if (text.compare(i, 3, "\xe2\x80\x93") == 0) {
        id = dash;
        i += 2;
      }
      if (id == -1 || (ids.size() == 1 && id == vocab[' ']))
        continue;
      ids.push_back(id);
      ids.push_back(0);
    }
    while (ids.size() > 1 && ids[ids.size() - 2] == vocab[' '])
      ids.resize(ids.size() - 2);
    if (ids.size() == 1 || ids.size() > tokens)
      throw std::invalid_argument(
          "MMSRunner: empty or overlong normalized English text");
    return ids;
  }

public:
  Speech(const ModelManifest &manifest, void *handle)
      : weights(findConstantPath(manifest, "text_params"),
                mms::encoder_params + couplings * mms::duration_params + 4 +
                    mms::flow_params),
        encoder(kernel<EncoderFn>(handle, "_mlir_ciface_mms_encoder")),
        duration(kernel<StageFn>(handle, "_mlir_ciface_mms_duration")),
        flow(kernel<StageFn>(handle, "_mlir_ciface_mms_flow")),
        decoder(kernel<ForwardFn>(handle, "_mlir_ciface_mms_speech")) {
    static_assert(mms::flow_window > 2 * flowContext &&
                  mms::speech_window > 2 * speechContext);
    if (parseSizeAttr(manifest, "max_tokens") != mms::max_tokens ||
        parseSizeAttr(manifest, "flow_window") != mms::flow_window ||
        parseSizeAttr(manifest, "speech_window") != mms::speech_window ||
        parseSizeAttr(manifest, "encoder_params") != mms::encoder_params ||
        parseSizeAttr(manifest, "duration_params") != mms::duration_params ||
        parseSizeAttr(manifest, "flow_params") != mms::flow_params)
      throw std::runtime_error("MMSRunner: incompatible speech dimensions");
    auto buffer = llvm::MemoryBuffer::getFile(manifest.vocabPath);
    if (!buffer)
      throw std::runtime_error("MMSRunner: failed to read vocabulary");
    auto parsed = llvm::json::parse((*buffer)->getBuffer());
    if (!parsed)
      throw std::runtime_error("MMSRunner: " +
                               llvm::toString(parsed.takeError()));
    const auto *object = parsed->getAsObject();
    if (!object || object->size() != 38)
      throw std::runtime_error("MMSRunner: invalid English vocabulary");
    vocab.fill(-1);
    std::array<bool, 38> seen{};
    for (const auto &entry : *object) {
      auto id = entry.second.getAsInteger();
      const llvm::StringRef key = entry.first;
      if (!id || *id < 0 || *id >= 38 || seen[*id])
        throw std::runtime_error("MMSRunner: invalid token id");
      seen[*id] = true;
      if (key == "\xe2\x80\x93")
        dash = *id;
      else if (key.size() == 1 && static_cast<unsigned char>(key[0]) < 128)
        vocab[static_cast<unsigned char>(key[0])] = *id;
      else
        throw std::runtime_error("MMSRunner: invalid token");
    }
    if (dash < 0 || vocab[' '] < 0 || vocab['k'] != 0)
      throw std::runtime_error("MMSRunner: incompatible English vocabulary");
  }

  std::vector<float> run(const std::string &text, uint64_t seed,
                         const MappedWeights &vocoder,
                         const MMSRunner::Observer &observe) const {
    const auto ids = tokenize(text);
    const size_t n = ids.size();
    MemRef<int64_t, 3> input({1, 2, tokens}, int64_t(0));
    std::copy(ids.begin(), ids.end(), input.getData());
    std::fill_n(input.getData() + tokens, n, 1);
    WeightView params(weights.data(), mms::encoder_params);
    MemRef<float, 3> stats({1, 3 * channels, tokens}, false, 0);
    encoder(&stats, &params, &input);
    if (!stats.getData() || stats.getSize() != 3 * channels * tokens)
      throw std::runtime_error("MMSRunner: invalid encoder output");
    if (observe) {
      observe("ids", ids.data(), n * sizeof(int64_t));
      observe("encoder", &stats[0], stats.getSize() * sizeof(float));
    }

    std::mt19937_64 rng(seed ? seed : std::random_device{}());
    // Round to f32 after the normal transform to reduce target-dependent
    // differences in seeded draws.
    std::normal_distribution<double> normal;
    auto noise = [&](const char *name, size_t count) {
      std::vector<float> values(count);
      for (auto &v : values)
        v = static_cast<float>(normal(rng));
      if (observe)
        observe(name, values.data(), values.size() * sizeof(float));
      return values;
    };
    auto z = noise("duration_noise", 2 * n);
    for (float &v : z)
      v *= 0.8f;
    float *first = z.data(), *second = first + n;
    MemRef<float, 3> features({1, channels + 2, tokens}, 0.f);
    std::fill_n(features.getData() + tokens, n, 1.f);
    std::copy_n(&stats[2 * channels * tokens], channels * tokens,
                features.getData() + 2 * tokens);

    float *cursor = weights.data() + mms::encoder_params;
    for (size_t layer = 0; layer < couplings; ++layer) {
      std::swap(first, second);
      std::copy_n(first, n, features.getData());
      WeightView w(cursor, mms::duration_params);
      cursor += mms::duration_params;
      MemRef<float, 3> splines({1, 29, tokens}, false, 0);
      duration(&splines, &w, &features);
      if (!splines.getData() || splines.getSize() != 29 * tokens)
        throw std::runtime_error("MMSRunner: invalid duration output");
      for (size_t i = 0; i < n; ++i)
        second[i] = inverseSpline(second[i], &splines[i], tokens);
    }

    // The last reverse step flips the channels, then inverts the affine
    // transform. Repeat the corresponding Gaussian prior for each frame.
    std::vector<size_t> alignment;
    for (size_t i = 0; i < n; ++i) {
      second[i] = (second[i] - cursor[0]) * std::exp(-cursor[2]);
      const float length = std::ceil(std::exp(second[i]));
      if (!(length >= 1 && length <= maxFrames - alignment.size()))
        throw std::runtime_error(
            "MMSRunner: invalid or excessive synthesis length");
      alignment.insert(alignment.end(), static_cast<size_t>(length), i);
    }
    if (observe) {
      observe("log_duration", second, n * sizeof(float));
      observe("alignment", alignment.data(), alignment.size() * sizeof(size_t));
    }
    const size_t frames = alignment.size();
    auto prior = noise("prior_noise", channels * frames);
    for (size_t c = 0; c < channels; ++c) {
      for (size_t t = 0; t < frames; ++t) {
        const size_t index = c * tokens + alignment[t];
        float &v = prior[c * frames + t];
        v = stats[index] +
            v * std::exp(stats[channels * tokens + index]) * 0.667f;
      }
    }
    if (observe)
      observe("prior", prior.data(), prior.size() * sizeof(float));
    auto latents = windowed(prior, frames, mms::flow_window, flowContext, 1,
                            weights, weights.size() - mms::flow_params, flow);
    if (observe)
      observe("spectrogram", latents.data(), latents.size() * sizeof(float));
    auto audio = windowed(latents, frames, mms::speech_window, speechContext,
                          kDefaultAudioRate, vocoder, 0, decoder);
    for (float sample : audio)
      if (!std::isfinite(sample))
        throw std::runtime_error("MMSRunner: non-finite audio");
    return audio;
  }
};

/// Load a raw f32 latent spectrogram blob (1 x flow_size x max_seq_len).
void loadLatents(const std::string &path, MemRef<float, 3> &latents) {
  const size_t expected = sizeof(float) * latents.getSize();
  if (std::filesystem::file_size(path) != expected)
    throw std::runtime_error(
        "MMSRunner: latent file size does not match 1 x flow_size x "
        "max_seq_len: " +
        path);
  std::ifstream in(path, std::ios::in | std::ios::binary);
  if (!in)
    throw std::runtime_error("MMSRunner: failed to open latent file: " + path);
  in.read(reinterpret_cast<char *>(latents.getData()), expected);
  if (!in)
    throw std::runtime_error("MMSRunner: error reading latent file: " + path);
  for (size_t i = 0; i < latents.getSize(); ++i)
    if (!std::isfinite(latents.getData()[i]))
      throw std::runtime_error(
          "MMSRunner: latent input contains non-finite values");
}

} // namespace

struct MMSRunner::State {
  std::unique_ptr<void, decltype(&dlclose)> library{nullptr, &dlclose};
  ForwardFn forward = nullptr;
  std::unique_ptr<MappedWeights> params;
  std::unique_ptr<Speech> speech;
  size_t maxSeqLen = 0;
  size_t flowSize = 0;
  size_t audioBufferSize = 0;
  unsigned sampleRate = 16000;
};

MMSRunner::MMSRunner() = default;
MMSRunner::~MMSRunner() = default;

void MMSRunner::load(const RunConfig &cfg, bool requireSpeech) {
  ModelManifest manifest;
  const bool suppress = cfg.suppressStats;

  std::string soPath;
  std::string weightsPath;
  size_t maxSeqLen = mms::max_seq_len;
  size_t flowSize = kDefaultFlowSize;
  size_t audioRate = kDefaultAudioRate;
  size_t paramsSize = kDefaultParamsSize;
  unsigned sampleRate = 16000;

  if (!cfg.raxPath.empty()) {
    manifest = ModelManifest::loadFromRax(cfg.raxPath);
    soPath = manifest.soPath;
    weightsPath = findConstantPath(manifest, "params");
    if (weightsPath.empty() && !manifest.weightPaths.empty())
      weightsPath = manifest.weightPaths.front();
    if (weightsPath.empty())
      throw std::runtime_error("MMSRunner: manifest has no weight file");
    maxSeqLen = parseSizeAttr(manifest, "max_seq_len");
    flowSize = parseSizeAttr(manifest, "flow_size");
    audioRate = parseSizeAttr(manifest, "audio_rate");
    paramsSize = parseSizeAttr(manifest, "params_size");
    // Existing CLI-only packages predate this attribute and use the MMS rate.
    if (manifest.moduleAttrs.count("sample_rate")) {
      const size_t rate = parseSizeAttr(manifest, "sample_rate");
      if (rate != 16000)
        throw std::runtime_error("MMSRunner: expected a 16000 Hz MMS package");
      sampleRate = static_cast<unsigned>(rate);
    }
    if (parseSizeAttr(manifest, "audio_buffer_size") !=
        checkedProduct(maxSeqLen, audioRate))
      throw std::runtime_error(
          "MMSRunner: inconsistent waveform shape in manifest");
  } else {
    if (cfg.modelSoPath.empty() || cfg.weightsPath.empty())
      throw std::runtime_error(
          "MMSRunner: legacy mode requires --model-so and --weights");
    soPath = cfg.modelSoPath;
    weightsPath = cfg.weightsPath;
  }

  const size_t audioBufferSize = checkedProduct(maxSeqLen, audioRate);
  checkedProduct(flowSize, maxSeqLen);
  if (maxSeqLen != mms::max_seq_len || flowSize != kDefaultFlowSize ||
      paramsSize != kDefaultParamsSize || audioRate != kDefaultAudioRate)
    throw std::runtime_error("MMSRunner: incompatible checkpoint dimensions");

  printLog("Model .so : " + soPath, suppress);
  printLog("Weights   : " + weightsPath, suppress);

  auto loaded = std::make_unique<State>();
  loaded->params = std::make_unique<MappedWeights>(weightsPath, paramsSize);
  printLog("Loading model shared library", suppress);
  std::unique_ptr<void, decltype(&dlclose)> handle(
      dlopen(soPath.c_str(), RTLD_NOW | RTLD_LOCAL), &dlclose);
  if (!handle)
    throw std::runtime_error("MMSRunner: dlopen failed: " + soPath + ": " +
                             dlerror());
  loaded->library = std::move(handle);
  loaded->forward =
      kernel<ForwardFn>(loaded->library.get(), "_mlir_ciface_forward");
  if (requireSpeech || !findConstantPath(manifest, "text_params").empty() ||
      manifest.moduleAttrs.count("max_tokens"))
    loaded->speech = std::make_unique<Speech>(manifest, loaded->library.get());
  loaded->maxSeqLen = maxSeqLen;
  loaded->flowSize = flowSize;
  loaded->audioBufferSize = audioBufferSize;
  loaded->sampleRate = sampleRate;
  state = std::move(loaded);
}

size_t MMSRunner::latentCount() const {
  if (!state)
    throw std::logic_error("MMSRunner: model is not loaded");
  return state->flowSize * state->maxSeqLen;
}

unsigned MMSRunner::sampleRate() const {
  if (!state)
    throw std::logic_error("MMSRunner: model is not loaded");
  return state->sampleRate;
}

std::vector<float> MMSRunner::synthesize(const float *input, size_t count) {
  if (!input || count != latentCount())
    throw std::invalid_argument(
        "MMSRunner: latents must match 1 x flow_size x max_seq_len");
  for (size_t i = 0; i < count; ++i)
    if (!std::isfinite(input[i]))
      throw std::invalid_argument("MMSRunner: latents must be finite float32");
  MemRef<float, 3> latents(input, {1, state->flowSize, state->maxSeqLen});
  MemRef<float, 2> waveform({1, state->audioBufferSize}, false, 0);
  WeightView params(state->params->data(), state->params->size());
  state->forward(&waveform, &params, &latents);
  if (waveform.getSizes()[0] != 1 ||
      waveform.getSizes()[1] != static_cast<intptr_t>(state->audioBufferSize) ||
      waveform.getStrides()[1] != 1 || !waveform.getData())
    throw std::runtime_error(
        "MMSRunner: compiled waveform has an unexpected shape or layout");
  std::vector<float> result(state->audioBufferSize);
  for (size_t i = 0; i < result.size(); ++i) {
    result[i] = waveform[i];
    if (!std::isfinite(result[i]))
      throw std::runtime_error(
          "MMSRunner: compiled waveform contains non-finite values");
  }
  return result;
}

std::vector<float> MMSRunner::synthesize(const std::string &text, uint64_t seed,
                                         const Observer &observe) {
  if (!state || !state->speech)
    throw std::logic_error(
        "MMSRunner: text synthesis requires an MMS-TTS package");
  return state->speech->run(text, seed, *state->params, observe);
}

void MMSRunner::run(const RunConfig &cfg) {
  load(cfg);
  const bool suppress = cfg.suppressStats;
  const size_t maxSeqLen = state->maxSeqLen;
  const size_t flowSize = state->flowSize;
  const size_t audioBufferSize = state->audioBufferSize;
  if (!cfg.audioPath.empty() && !cfg.prompt.empty())
    throw std::invalid_argument("MMSRunner: pass either --audio or --prompt");
  if (state->speech && !cfg.prompt.empty() &&
      std::filesystem::path(cfg.prompt).extension() != ".f32") {
    const auto audio = synthesize(cfg.prompt, cfg.samplerConfig.seed);
    std::cout << "{\"sample_rate\":" << sampleRate()
              << ",\"n_samples\":" << audio.size() << ",\"audio\":["
              << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (size_t i = 0; i < audio.size(); ++i)
      std::cout << (i ? "," : "") << audio[i];
    std::cout << "]}\n";
    return;
  }
  // Latent spectrogram input (1 x flow_size x max_seq_len).
  MemRef<float, 3> latents({1, flowSize, maxSeqLen});
  const auto &path = cfg.audioPath.empty() ? cfg.prompt : cfg.audioPath;
  if (!path.empty()) {
    printLog("Loading latent spectrogram", suppress);
    loadLatents(path, latents);
  } else {
    printLog("No latent provided; using all-zero latent", suppress);
    std::fill(latents.getData(), latents.getData() + latents.getSize(), 0.0f);
  }

  const auto t0 = std::chrono::high_resolution_clock::now();
  printLog("Calling _mlir_ciface_forward", suppress);
  const auto waveform = synthesize(latents.getData(), latents.getSize());
  const auto t1 = std::chrono::high_resolution_clock::now();
  printLog("Forward complete", suppress);

  const double seconds = std::chrono::duration<double>(t1 - t0).count();
  const float *data = waveform.data();

  if (!suppress) {
    std::cerr << "\033[33;1mMMS Vocoder Output\033[0m\n";
    std::cerr << "  seq_len        : " << maxSeqLen << "\n";
    std::cerr << "  flow_size      : " << flowSize << "\n";
    std::cerr << "  audio_buffer   : " << audioBufferSize << " samples\n";
    std::cerr << "  time           : " << seconds << "s\n";
  }

  // Emit a compact JSON summary of the generated waveform.
  double min = 0.0, max = 0.0, sum = 0.0, sumSq = 0.0;
  size_t n = waveform.size();
  if (n > 0) {
    min = max = data[0];
    for (size_t i = 0; i < n; ++i) {
      const float v = data[i];
      if (!std::isfinite(v))
        throw std::runtime_error(
            "MMSRunner: compiled waveform contains non-finite values");
      min = std::min(min, static_cast<double>(v));
      max = std::max(max, static_cast<double>(v));
      sum += v;
      sumSq += static_cast<double>(v) * v;
    }
  }
  const double mean = n ? sum / n : 0.0;
  const double rms = n ? std::sqrt(sumSq / n) : 0.0;

  std::cout << "{ \"n_samples\": " << n << ", \"min\": " << min
            << ", \"max\": " << max << ", \"mean\": " << mean
            << ", \"rms\": " << rms << ", \"first\": [";
  const size_t kShow = std::min<size_t>(8, n);
  for (size_t i = 0; i < kShow; ++i) {
    if (i)
      std::cout << ", ";
    std::cout << data[i];
  }
  std::cout << "] }\n";
}

} // namespace runtime
} // namespace buddy

//===- mtp_check.cpp - Qwen4 draft session checks -------------------------===//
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

#include "Qwen4MoeRunner.cpp"
#include "buddy/runtime/models/ModelSession.h"

#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

namespace {
using namespace buddy::runtime;
constexpr int context = BUDDY_QWEN4_MOE_MAX_TOKEN_LEN;
constexpr int vocab = BUDDY_QWEN4_MOE_VOCAB_SIZE;
constexpr int heads = 2, dim = 128, width = 256, streams = 1024;
constexpr int stateElements = heads * context * dim;
std::vector<std::vector<float>> *promptHidden = nullptr;

template <typename T, size_t N> struct Desc {
  T *allocated;
  T *aligned;
  intptr_t offset;
  intptr_t sizes[N];
  intptr_t strides[N];
};

template <typename T, size_t N>
Desc<T, N> desc(T *data, const intptr_t (&shape)[N]) {
  Desc<T, N> result{data, data, 0, {}, {}};
  intptr_t stride = 1;
  for (size_t i = N; i-- > 0;) {
    result.sizes[i] = shape[i];
    result.strides[i] = stride;
    stride *= shape[i];
  }
  return result;
}

template <typename T> std::vector<T> read(const std::filesystem::path &path) {
  auto bytes = std::filesystem::file_size(path);
  if (bytes % sizeof(T))
    throw std::runtime_error("invalid weight size");
  std::vector<T> data(bytes / sizeof(T));
  std::ifstream file(path, std::ios::binary);
  if (!file.read(reinterpret_cast<char *>(data.data()), bytes))
    throw std::runtime_error("cannot read " + path.string());
  return data;
}

template <typename T> T symbol(void *library, const char *name) {
  auto *p = dlsym(library, name);
  if (!p)
    throw std::runtime_error(std::string("missing symbol ") + name);
  return reinterpret_cast<T>(p);
}

struct Reference {
  // The toy import test verifies this order against qwen4_abi.json.
  struct Result {
    Desc<float, 4> k, v;
    Desc<float, 2> streams, mixed;
  };
  using Fn = void (*)(Result *, Desc<float, 1> *, Desc<int8_t, 1> *,
                      Desc<float, 2> *, Desc<float, 2> *, Desc<long long, 1> *,
                      Desc<float, 4> *, Desc<float, 4> *);
  void (*resetArena)();
  Fn step;
  std::vector<float> f32, embed, k, v;
  std::vector<int8_t> q4;

  Reference(const std::filesystem::path &directory, size_t embeddingOffset,
            void *library)
      : resetArena(symbol<void (*)()>(library, "buddy_arena_reset")),
        step(symbol<Fn>(library, "_mlir_ciface_forward_mtp_draft")),
        f32(read<float>(directory / "mtp-w4g32-f32.data")),
        embed(read<float>(directory / "arg0-w4g32-f32.data")), k(stateElements),
        v(stateElements), q4(read<int8_t>(directory / "mtp-w4g32-q4.data")) {
    if (embeddingOffset + vocab * width > embed.size())
      throw std::runtime_error("invalid embedding offset");
    embed.erase(embed.begin(), embed.begin() + embeddingOffset);
    embed.resize(vocab * width);
  }

  void update(long long position, int next, std::vector<float> &hidden) {
    Result result;
    auto a = desc(f32.data(), {static_cast<intptr_t>(f32.size())});
    auto b = desc(q4.data(), {static_cast<intptr_t>(q4.size())});
    auto emb = desc(embed.data() + next * width, {1, width});
    auto stream = desc(hidden.data(), {1, streams});
    auto pos = desc(&position, {1});
    auto key = desc(k.data(), {1, heads, context, dim});
    auto value = desc(v.data(), {1, heads, context, dim});
    resetArena();
    step(&result, &a, &b, &emb, &stream, &pos, &key, &value);
  }
};

buddy::Text<size_t, 2> prompt(int size) {
  buddy::Text<size_t, 2> text;
  for (int i = 0; i < size; ++i)
    text.appendTokenIdx((41 + 61 * i) % vocab);
  return text;
}

int greedy(LLMSession &session) {
  auto *logits = session.logitsData();
  return std::max_element(logits, logits + vocab) - logits;
}

std::vector<int> generate(LLMSession &session, int size, int count) {
  auto text = prompt(size);
  session.prefill(text);
  std::vector<int> ids;
  for (int i = 0; i < count; ++i) {
    ids.push_back(greedy(session));
    session.decode(ids.back());
  }
  return ids;
}

std::vector<float> hidden(const float *value) {
  return {value, value + streams};
}

float diff(const float *lhs, const float *rhs, size_t count) {
  float maximum = 0;
  for (size_t i = 0; i < count; ++i) {
    float delta = std::abs(lhs[i] - rhs[i]);
    if (!std::isfinite(delta))
      throw std::runtime_error("nonfinite K/V difference");
    maximum = std::max(maximum, delta);
  }
  return maximum;
}

float kvDiff(const float *lhs, const float *rhs, int lo, int hi) {
  float maximum = 0;
  for (int head = 0; head < heads; ++head) {
    size_t offset = (head * context + lo) * dim;
    maximum =
        std::max(maximum, diff(lhs + offset, rhs + offset, (hi - lo) * dim));
  }
  return maximum;
}

void prefillCheck(ModelSession &session, Reference &ref, int length) {
  auto text = prompt(length);
  std::vector<std::vector<float>> captured(length);
  promptHidden = &captured;
  session.prefill(text);
  promptHidden = nullptr;
  std::vector<float> prefix[2], main[2];
  for (int i = 0; i < 2; ++i) {
    // The only full-attention layer in this fixture ends its state list.
    const float *kv = session.stateData(BUDDY_QWEN4_MOE_NUM_STATES - 2 + i);
    const float *draft = session.draftCacheData(i != 0);
    prefix[i].assign(draft, draft + stateElements);
    main[i].assign(kv, kv + stateElements);
  }
  std::fill(ref.k.begin(), ref.k.end(), 0.0f);
  std::fill(ref.v.begin(), ref.v.end(), 0.0f);
  for (int i = 1; i < length; ++i) {
    if (captured[i - 1].size() != streams)
      throw std::runtime_error("missing target prompt hidden state");
    ref.update(i - 1, text.getData()[i], captured[i - 1]);
  }
  // Compute the target model's own prefill error using ordinary decode.
  auto first = prompt(1);
  session.prefill(first);
  for (int i = 1; i < length; ++i)
    session.decode(text.getData()[i]);
  float targetError[2], draftError[2];
  for (int i = 0; i < 2; ++i) {
    const float *kv = session.stateData(BUDDY_QWEN4_MOE_NUM_STATES - 2 + i);
    targetError[i] = kvDiff(main[i].data(), kv, 0, length);
    draftError[i] = kvDiff(prefix[i].data(), i ? ref.v.data() : ref.k.data(), 0,
                           length - 1);
    const int tail =
        context / BUDDY_QWEN4_MOE_PREFILL_CHUNK * BUDDY_QWEN4_MOE_PREFILL_CHUNK;
    if (length > tail + 1 &&
        kvDiff(prefix[i].data(), i ? ref.v.data() : ref.k.data(), tail,
               length - 1) != 0)
      throw std::runtime_error("MTP decode-tail cache differs bitwise");
  }
  std::cout << "prefill " << length << " target K/V max " << targetError[0]
            << ' ' << targetError[1] << "; MTP K/V max " << draftError[0] << ' '
            << draftError[1] << std::endl;
  if (draftError[0] > targetError[0] || draftError[1] > targetError[1])
    throw std::runtime_error("MTP prefill exceeded the target prefill bound");
}

void repairCheck(ModelSession &session, Reference &ref) {
  constexpr int length = 19;
  const auto ids = generate(session, length, 19);
  MtpDrafter mtp(session);
  auto text = prompt(length);
  session.prefill(text);
  mtp.prefill(text);
  for (int offset = 0, rounds = 0; offset + 3 <= int(ids.size()); ++rounds) {
    const int rows = rounds % 3 + 1;
    const int position = session.position();
    const int confirmed = ids[offset];
    auto prior = hidden(session.draftTargetHidden());
    (void)mtp.draft(confirmed, 2);
    std::vector<int> candidates(ids.begin() + offset, ids.begin() + offset + 3);
    if (rows < 3)
      candidates[rows] = (candidates[rows] + 1) % vocab;
    session.verify(candidates);
    std::vector<std::vector<float>> verified;
    for (int i = 0; i + 1 < rows; ++i)
      verified.push_back(hidden(session.verifyHidden(i)));
    const float *output = session.verifyLogits(rows - 1);
    const std::vector<float> logits(output, output + vocab);
    session.commit(rows);
    mtp.accept(rows);
    if (std::memcmp(session.logitsData(), logits.data(), vocab * sizeof(float)))
      throw std::runtime_error(
          "MTP repair changed the committed target logits");
    ref.update(position - 1, confirmed, prior);
    for (int i = 0; i + 1 < rows; ++i)
      ref.update(position + i, candidates[i + 1], verified[i]);
    const auto end = session.position() - 1;
    for (bool values : {false, true})
      if (kvDiff(session.draftCacheData(values),
                 values ? ref.v.data() : ref.k.data(), length - 1, end) != 0)
        throw std::runtime_error(
            "MTP repair differs from one-row draft KV: rows=" +
            std::to_string(rows) + " position=" + std::to_string(position));
    offset += rows;
  }
  std::cout << "commits of 1, 2 and 3 rows preserved every repaired K/V bit\n";
}

template <typename Stream> struct Capture {
  Stream &stream;
  std::streambuf *old;
  Capture(Stream &stream, std::streambuf *buffer)
      : stream(stream), old(stream.rdbuf(buffer)) {}
  ~Capture() { stream.rdbuf(old); }
};

class CaptureStderr {
public:
  explicit CaptureStderr(const std::filesystem::path &path)
      : file_(std::fopen(path.c_str(), "w"), std::fclose) {
    if (!file_)
      throw std::runtime_error("cannot open the REPL statistics file");
    saved_ = dup(STDERR_FILENO);
    if (saved_ < 0)
      throw std::runtime_error("cannot save stderr");
    if (dup2(fileno(file_.get()), STDERR_FILENO) < 0) {
      close(saved_);
      throw std::runtime_error("cannot capture stderr");
    }
  }
  ~CaptureStderr() {
    std::fflush(stderr);
    dup2(saved_, STDERR_FILENO);
    close(saved_);
  }

private:
  std::unique_ptr<std::FILE, decltype(&std::fclose)> file_;
  int saved_;
};

void checkInteractive(ModelSession &target,
                      const std::filesystem::path &directory) {
  const int lengths[] = {19, 29, 20};
  size_t turn = 0;
  TextCodec codec;
  codec.maxTokenLen = context;
  codec.tokenize = [&](buddy::Text<size_t, 2> &text, const std::string &) {
    if (turn == std::size(lengths))
      throw std::runtime_error("unexpected extra REPL request");
    auto ids = prompt(lengths[turn++]);
    static_cast<MemRef<size_t, 2> &>(text) =
        MemRef<size_t, 2>(std::vector<size_t>{1, context}, size_t{0});
    std::copy_n(ids.getData(), ids.getTokenCnt(), text.getData());
    text.setTokenCnt(ids.getTokenCnt());
  };
  codec.detokenize = [](buddy::Text<size_t, 2> &text) {
    std::string result;
    for (size_t i = 0; i < text.getTokenCnt(); ++i)
      result += text.getStr(text.getData()[i]);
    return result;
  };
  const auto vocabPath = (directory / "vocab.txt").string();
  RunConfig cfg;
  cfg.maxNewTokens = 30;
  cfg.streamJsonl = true;
  cfg.samplerConfig.temperature = 0;
  const std::vector<long long> stop;
  buddy::Sampler sampler(cfg.samplerConfig);
  std::ostringstream plain, drafted;
  {
    Capture<std::ostream> output(std::cout, plain.rdbuf());
    for (size_t i = 0; i < std::size(lengths); ++i)
      runGeneration("prompt", target, vocabPath, cfg.maxNewTokens, stop,
                    sampler, codec, true, true);
  }
  turn = 0;
  MtpDrafter drafter(target);
  SpeculativeSession speculative(target, drafter);
  std::string systemPrompt;
  std::istringstream input("first\nsecond\nthird\n:exit\n");
  const auto statsFile = directory / "repl-stats.txt";
  setenv("BUDDY_QWEN4_TIMING", "1", 1);
  {
    Capture<std::istream> commands(std::cin, input.rdbuf());
    Capture<std::ostream> output(std::cout, drafted.rdbuf());
    CaptureStderr errors(statsFile);
    runInteractive(speculative, vocabPath, cfg, stop, sampler, codec,
                   systemPrompt, &speculative);
  }
  // The second request has room for one ordinary step, so verification
  // opens a batch without consuming any guesses before the next request.
  const std::string marker = "[Qwen4] speculation rounds=";
  std::ifstream stats(statsFile);
  const std::string counts{std::istreambuf_iterator<char>(stats), {}};
  const auto first = counts.find(marker);
  const auto second = counts.find(marker, first + marker.size());
  const auto third = counts.find(marker, second + marker.size());
  if (turn != std::size(lengths) || plain.str() != drafted.str() ||
      first == std::string::npos || second == std::string::npos ||
      third == std::string::npos ||
      counts.compare(second + marker.size(), 22, "1 drafts=2 accepted=0 ") !=
          0 ||
      counts.find(marker, third + marker.size()) != std::string::npos ||
      speculative.stats().rounds == 0)
    throw std::runtime_error("REPL outputs or per-request statistics differ");
  std::cout << "Three REPL outputs and per-request MTP statistics agree\n";
}
} // namespace

// Called by the test copy of ModelSession before its prefill arena is reset.
void captureMtpPromptHidden(int start, int count, const float *data,
                            intptr_t stride) {
  if (promptHidden == nullptr)
    return;
  for (int i = 0; i < count; ++i)
    (*promptHidden)[start + i] = hidden(data + i * stride);
}

int main(int argc, char **argv) {
  if (argc < 3 || argc > 4)
    return 2;
  try {
    const std::filesystem::path directory = argv[1];
    const auto file = [&](const char *name) {
      return (directory / name).string();
    };
    const auto library = file("model.so");
    auto target = ModelSession::create({library, {}});
    target->loadWeights({file("arg0-w4g32-f32.data"),
                         file("arg0-w4g32-q4.data"), file("ngram-q8.data")});
    auto *raw = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!raw)
      throw std::runtime_error(dlerror());
    auto closeLibrary = [](void *library) { dlclose(library); };
    std::unique_ptr<void, decltype(closeLibrary)> handle(raw, closeLibrary);
    Reference ref(directory, std::stoull(argv[2]), raw);
    const int lengths[] = {1, 2, 19, 63, 64, 65, 70, 149, 151};
    std::vector<std::vector<int>> baseline;
    if (argc == 3)
      for (int length : lengths)
        baseline.push_back(
            generate(*target, length, std::min(35, context - length)));
    target->loadDraftWeights(
        {file("mtp-w4g32-f32.data"), file("mtp-w4g32-q4.data")});
    repairCheck(*target, ref);
    if (argc == 4)
      throw std::runtime_error("perturbed repair escaped the cache check");
    for (int size : {70, 149, 151})
      prefillCheck(*target, ref, size);
    MtpDrafter drafter(*target);
    SpeculativeSession session(*target, drafter, 1.8);
    size_t index = 0;
    for (int length : lengths) {
      if (generate(session, length, std::min(35, context - length)) !=
          baseline[index++])
        throw std::runtime_error("speculative output differs for length " +
                                 std::to_string(length));
      std::cout << "prompt " << length << " generation identical\n";
    }
    checkInteractive(*target, directory);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

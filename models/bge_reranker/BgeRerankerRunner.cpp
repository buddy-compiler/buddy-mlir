//===- BgeRerankerRunner.cpp - BGE-Reranker-v2-M3 cross-encoder runner ---===//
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
#include "buddy/runtime/models/BgeRerankerRunner.h"
#include "buddy/Core/Container.h"
#include "buddy/runtime/core/ModelManifest.h"
#include "buddy/runtime/models/BgeM3Tokenizer.h"
#include "llvm/Support/JSON.h"

#include <chrono>
#include <cmath>
#include <dlfcn.h>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace buddy::runtime {
namespace {
using Clock = std::chrono::steady_clock;
using Input = MemRef<int64_t, 2>;
using Output = MemRef<float, 2>;
template <typename Weight>
using Forward = void (*)(Output *, MemRef<Weight, 1> *, Input *, Input *);

template <typename Weight> class Weights : public MemRef<Weight, 1> {
public:
  Weights(const std::string &path, size_t count)
      : MemRef<Weight, 1>(std::vector<size_t>{count}, false, 0) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0)
      throw std::runtime_error("Cannot open weights: " + path);
    struct stat info{};
    bytes = count * sizeof(Weight);
    if (fstat(fd, &info) || info.st_size != static_cast<off_t>(bytes)) {
      close(fd);
      throw std::runtime_error("Weight size does not match the manifest");
    }
    void *mapping = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (mapping == MAP_FAILED)
      throw std::runtime_error("Cannot map weights: " + path);
    this->aligned = static_cast<Weight *>(mapping);
  }
  ~Weights() { munmap(this->aligned, bytes); }
  Weights(const Weights &) = delete;
  Weights &operator=(const Weights &) = delete;

private:
  size_t bytes;
};

struct CloseLibrary {
  void operator()(void *handle) const { dlclose(handle); }
};
using Library = std::unique_ptr<void, CloseLibrary>;
Library loadLibrary(const std::string &path, int flags) {
  Library lib(dlopen(path.c_str(), flags));
  if (!lib)
    throw std::runtime_error(dlerror());
  return lib;
}
template <typename Weight>
void runPairs(const RunConfig &cfg, const ModelManifest &manifest) {
  const size_t length = std::stoul(manifest.moduleAttrs.at("max_seq_len"));
  const size_t batch = std::stoul(manifest.moduleAttrs.at("batch_size"));
  const size_t count = std::stoul(manifest.moduleAttrs.at("params_size"));
  if (batch == 0 || length < 4 || manifest.weightPaths.empty())
    throw std::runtime_error("Invalid BGE reranker manifest");
  auto tokenizer = BgeM3Tokenizer::loadFromFile(manifest.vocabPath);
  Weights<Weight> weights(manifest.weightPaths.front(), count);
  std::vector<Library> deps;
  for (const auto &path : manifest.dependentSoPaths)
    deps.emplace_back(loadLibrary(path, RTLD_NOW | RTLD_GLOBAL));
  auto lib = loadLibrary(manifest.soPath, RTLD_NOW | RTLD_LOCAL);
  auto forward = reinterpret_cast<Forward<Weight>>(
      dlsym(lib.get(), "_mlir_ciface_forward"));
  if (!forward)
    throw std::runtime_error(dlerror());

  auto prompts = cfg.prompts;
  if (prompts.empty())
    prompts.push_back(cfg.prompt);
  Input ids({batch, length}), mask({batch, length});
  for (size_t start = 0; start < prompts.size(); start += batch) {
    const auto begin = Clock::now();
    auto rows = std::min(batch, prompts.size() - start);
    size_t tokens = 0;
    for (size_t i = 0; i < batch; ++i) {
      // Repeat the last real pair for unused rows in a partial batch.
      auto pair = llvm::json::parse(prompts[start + std::min(i, rows - 1)]);
      if (!pair)
        throw std::runtime_error(llvm::toString(pair.takeError()));
      auto *fields = pair->getAsArray();
      if (!fields || fields->size() != 2 || !(*fields)[0].getAsString() ||
          !(*fields)[1].getAsString())
        throw std::runtime_error("Expected a JSON array [query, document]");
      std::vector<int64_t> inputIds, attention;
      tokenizer.encodePair((*fields)[0].getAsString()->str(),
                           (*fields)[1].getAsString()->str(), length, inputIds,
                           attention);
      std::copy(inputIds.begin(), inputIds.end(), ids.getData() + i * length);
      std::copy(attention.begin(), attention.end(),
                mask.getData() + i * length);
      if (i < rows)
        tokens += std::count(attention.begin(), attention.end(), 1);
    }
    Output logits({batch, 1}, false, 0);
    const auto ready = Clock::now();
    forward(&logits, &weights, &mask, &ids);
    const auto end = Clock::now();
    for (size_t i = 0; i < rows; ++i) {
      float score = logits.getData()[i];
      if (!std::isfinite(score))
        throw std::runtime_error("Non-finite BGE relevance score");
      std::cout << std::setprecision(9) << score << '\n';
    }
    if (!cfg.suppressStats)
      std::cerr
          << "pairs=" << rows << " tokens=" << tokens << " forward_ms="
          << std::chrono::duration<double, std::milli>(end - ready).count()
          << " pair_scoring_ms="
          << std::chrono::duration<double, std::milli>(end - begin).count()
          << '\n';
  }
}
} // namespace

void BgeRerankerRunner::run(const RunConfig &cfg) {
  auto manifest = ModelManifest::loadFromRax(cfg.raxPath);
  auto type = manifest.moduleAttrs.find("weight_type");
  if (type == manifest.moduleAttrs.end() || type->second == "f32")
    return runPairs<float>(cfg, manifest);
  if (type->second == "f16")
    return runPairs<uint16_t>(cfg, manifest);
  throw std::runtime_error("Unsupported reranker weight type");
}
} // namespace buddy::runtime

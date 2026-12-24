//===- ColBERTv2Runner.cpp - ColBERTv2 retrieval runner ---===//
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

#include "buddy/runtime/models/ColBERTv2Runner.h"
#include "ColBERTv2Tokenizer.h"
#include "buddy/Core/Container.h"
#include "buddy/runtime/core/ModelManifest.h"
#include "llvm/Support/JSON.h"
#include <algorithm>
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
#include <vector>

namespace buddy::runtime {
namespace {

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

using Ids = MemRef<int64_t, 2>;
using Bias = MemRef<float, 4>;
using Tensor = MemRef<float, 3>;
using Score = MemRef<float, 1>;

template <class T> T symbol(void *lib, const char *name) {
  auto ptr = dlsym(lib, name);
  if (!ptr)
    throw std::runtime_error(dlerror());
  return reinterpret_cast<T>(ptr);
}

template <class F> void printArray(size_t n, F get) {
  std::cout << '[';
  for (size_t i = 0; i < n; ++i) {
    if (i)
      std::cout << ',';
    std::cout << get(i);
  }
  std::cout << ']';
}

struct Encoding {
  Ids ids;
  Bias bias;
  Tensor valid, embedding;
  explicit Encoding(size_t n, size_t dim)
      : ids({1, n}), bias({1, 1, 1, n}), valid({1, n, 1}),
        embedding({1, n, dim}, false, 0) {}
  void print() {
    const size_t n = ids.getSize();
    const size_t dim = embedding.getSizes()[2];
    std::cout << "{\"ids\":";
    printArray(n, [&](size_t i) { return ids.getData()[i]; });
    std::cout << ",\"attention\":";
    printArray(n, [&](size_t i) { return int(bias.getData()[i] == 0); });
    std::cout << ",\"valid\":";
    printArray(n, [&](size_t i) { return int(valid.getData()[i]); });
    std::cout << ",\"embeddings\":[";
    for (size_t i = 0; i < n; ++i) {
      if (i)
        std::cout << ',';
      printArray(dim,
                 [&](size_t j) { return embedding.getData()[i * dim + j]; });
    }
    std::cout << "]}\n";
  }
};

template <typename Weight>
void runRetrieval(const RunConfig &cfg, const ModelManifest &manifest) {
  using Encode =
      void (*)(Tensor *, MemRef<Weight, 1> *, Ids *, Bias *, Tensor *);
  using MaxSim = void (*)(Score *, Tensor *, Tensor *, Tensor *);
  const size_t q = std::stoul(manifest.moduleAttrs.at("query_maxlen"));
  const size_t d = std::stoul(manifest.moduleAttrs.at("doc_maxlen"));
  const size_t dim = std::stoul(manifest.moduleAttrs.at("dim"));
  const size_t count = std::stoul(manifest.moduleAttrs.at("params_size"));
  if (q < 3 || d < 3 || dim == 0 || manifest.weightPaths.size() != 1)
    throw std::runtime_error("Invalid ColBERTv2 manifest");
  colbertv2::Tokenizer tokenizer(manifest.vocabPath);
  Weights<Weight> weights(manifest.weightPaths.front(), count);
  std::vector<Library> deps;
  for (const auto &path : manifest.dependentSoPaths)
    deps.emplace_back(loadLibrary(path, RTLD_NOW | RTLD_GLOBAL));
  auto lib = loadLibrary(manifest.soPath, RTLD_NOW | RTLD_LOCAL);
  auto query = symbol<Encode>(lib.get(), "_mlir_ciface_query");
  auto document = symbol<Encode>(lib.get(), "_mlir_ciface_document");
  auto maxsim = symbol<MaxSim>(lib.get(), "_mlir_ciface_maxsim");
  using Clock = std::chrono::steady_clock;
  auto report = [&](const char *stage, Clock::time_point start) {
    if (!cfg.suppressStats) {
      const auto elapsed =
          std::chrono::duration<double, std::milli>(Clock::now() - start);
      std::cerr << stage << "_ms=" << elapsed.count() << '\n';
    }
  };
  auto encode = [&](llvm::StringRef text, bool isQuery) {
    const size_t n = isQuery ? q : d;
    Encoding out(n, dim);
    const size_t used =
        tokenizer.encode(text.str(), isQuery, {out.ids.getData(), n},
                         {out.bias.getData(), n}, {out.valid.getData(), n});
    const auto begin = Clock::now();
    if (!isQuery && q < d && used <= q) {
      // Both graphs export the same encoder. Keep the document marker and
      // masks, dropping only trailing padding beyond the shorter graph.
      Ids ids(out.ids.getData(), {1, q});
      Bias bias(out.bias.getData(), {1, 1, 1, q});
      Tensor valid(out.valid.getData(), {1, q, 1});
      Tensor prefix({1, q, dim}, false, 0);
      query(&prefix, &weights, &ids, &bias, &valid);
      // MaxSim and the document API still consume the full document shape.
      out.embedding = Tensor({1, d, dim}, 0.0f);
      std::copy_n(prefix.getData(), q * dim, out.embedding.getData());
    } else {
      (isQuery ? query : document)(&out.embedding, &weights, &out.ids,
                                   &out.bias, &out.valid);
    }
    report(isQuery ? "query" : "document", begin);
    auto *data = out.embedding.getData();
    if (!std::all_of(data, data + n * dim,
                     [](float x) { return std::isfinite(x); }))
      throw std::runtime_error("Non-finite ColBERTv2 embedding");
    return out;
  };
  llvm::ArrayRef<std::string> prompts = cfg.prompts;
  if (prompts.empty())
    prompts = llvm::ArrayRef<std::string>(cfg.prompt);
  std::cout << std::setprecision(9);
  for (const auto &prompt : prompts) {
    auto request = llvm::json::parse(prompt);
    if (!request)
      throw std::runtime_error(llvm::toString(request.takeError()));
    auto *obj = request->getAsObject();
    if (!obj)
      throw std::runtime_error("Expected a JSON object");
    auto queryText = obj->getString("query");
    auto docText = obj->getString("document");
    auto *documents = obj->getArray("documents");
    if (obj->size() == 1 && (queryText || docText)) {
      encode(queryText ? *queryText : *docText, queryText.has_value()).print();
      continue;
    }
    if (obj->size() != 2 || !queryText || !documents)
      throw std::runtime_error(
          "Expected query, document, or query and documents");
    auto queryOut = encode(*queryText, true);
    std::vector<float> scores;
    scores.reserve(documents->size());
    for (const auto &item : *documents) {
      auto text = item.getAsString();
      if (!text)
        throw std::runtime_error("Expected a document string");
      auto docOut = encode(*text, false);
      Tensor penalty({1, 1, d});
      for (size_t i = 0; i < d; ++i)
        penalty.getData()[i] = docOut.valid.getData()[i] ? 0.0f : -9999.0f;
      Score score({1}, false, 0);
      // GraphDriver orders the transposed document operand before the query.
      const auto begin = Clock::now();
      maxsim(&score, &docOut.embedding, &queryOut.embedding, &penalty);
      report("maxsim", begin);
      if (!std::isfinite(score.getData()[0]))
        throw std::runtime_error("Non-finite MaxSim score");
      scores.push_back(score.getData()[0]);
    }
    printArray(scores.size(), [&](size_t i) { return scores[i]; });
    std::cout << '\n';
  }
}
} // namespace
void ColBERTv2Runner::run(const RunConfig &cfg) {
  auto manifest = ModelManifest::loadFromRax(cfg.raxPath);
  auto dtype = manifest.moduleAttrs.at("weight_type");
  if (dtype == "f32")
    return runRetrieval<float>(cfg, manifest);
  if (dtype == "f16")
    return runRetrieval<uint16_t>(cfg, manifest);
  throw std::runtime_error("Unsupported ColBERTv2 weight type");
}
} // namespace buddy::runtime

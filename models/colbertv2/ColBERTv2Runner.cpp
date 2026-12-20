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
//
#include "buddy/runtime/models/ColBERTv2Runner.h"
#include "buddy/Core/Container.h"
#include "buddy/runtime/core/ModelManifest.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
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
#include <unordered_map>
#include <unordered_set>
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

llvm::json::Value parse(llvm::StringRef text) {
  auto value = llvm::json::parse(text);
  if (!value)
    throw std::runtime_error(llvm::toString(value.takeError()));
  return std::move(*value);
}

// Normalization and punctuation boundaries come from the snapshot's
// BertNormalizer and WordPiece vocabulary, packaged by the importer.
class Tokenizer {
  std::unordered_map<std::string, int64_t> vocab;
  std::unordered_map<std::string, std::string> normal;
  std::vector<std::string> specials;
  std::unordered_set<int64_t> skip;
  size_t limit;
  static size_t next(const std::string &s, size_t i) {
    do {
      ++i;
    } while (i < s.size() && (s[i] & 0xc0) == 0x80);
    return i;
  }
  void wordPiece(const std::string &word, std::vector<int64_t> &ids) const {
    if (word.empty())
      return;
    std::vector<size_t> offsets{0};
    for (size_t i = 0; i < word.size() && offsets.size() <= limit;) {
      i = next(word, i);
      offsets.push_back(i);
    }
    size_t saved = ids.size();
    if (offsets.size() <= limit + 1 && offsets.back() == word.size()) {
      size_t start = 0;
      while (start + 1 < offsets.size()) {
        size_t end = offsets.size() - 1;
        for (; end > start; --end) {
          auto token =
              (start ? "##" : "") +
              word.substr(offsets[start], offsets[end] - offsets[start]);
          auto it = vocab.find(token);
          if (it != vocab.end()) {
            ids.push_back(it->second);
            break;
          }
        }
        if (end == start)
          break;
        start = end;
      }
      if (start + 1 == offsets.size())
        return;
    }
    ids.resize(saved);
    ids.push_back(vocab.at("[UNK]"));
  }

public:
  explicit Tokenizer(const std::string &path) {
    auto buf = llvm::MemoryBuffer::getFile(path);
    if (!buf)
      throw std::runtime_error("Cannot read ColBERTv2 tokenizer");
    auto value = parse((*buf)->getBuffer());
    auto *obj = value.getAsObject();
    if (!obj || !obj->getObject("vocab") || !obj->getObject("normalization") ||
        !obj->getArray("special") || !obj->getInteger("limit"))
      throw std::runtime_error("Invalid ColBERTv2 tokenizer");
    limit = *obj->getInteger("limit");
    for (auto &kv : *obj->getObject("vocab"))
      vocab.emplace(kv.first.str(), kv.second.getAsInteger().value());
    for (auto &kv : *obj->getObject("normalization"))
      normal.emplace(kv.first.str(), kv.second.getAsString().value().str());
    for (auto &v : *obj->getArray("special"))
      specials.push_back(v.getAsString().value().str());
    skip.insert(vocab.at("[PAD]"));
    for (char c : std::string("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"))
      skip.insert(vocab.at(std::string(1, c)));
  }
  size_t encode(const std::string &s, bool query, size_t n, Ids &ids,
                Bias &bias, Tensor &valid) const {
    std::vector<int64_t> tokens{vocab.at("[CLS]"),
                                vocab.at(query ? "[unused0]" : "[unused1]")};
    std::string word;
    auto flush = [&] {
      wordPiece(word, tokens);
      word.clear();
    };
    for (size_t i = 0; i < s.size() && tokens.size() < n - 1;) {
      if (s[i] == '[') {
        auto match = std::find_if(
            specials.begin(), specials.end(), [&](const auto &special) {
              return s.compare(i, special.size(), special) == 0;
            });
        if (match != specials.end()) {
          flush();
          tokens.push_back(vocab.at(*match));
          i += match->size();
          continue;
        }
      }
      size_t end = next(s, i);
      auto c = s.substr(i, end - i);
      auto it = normal.find(c);
      for (char byte : it == normal.end() ? c : it->second) {
        if (byte == ' ')
          flush();
        else
          word += byte;
      }
      i = end;
    }
    flush();
    if (tokens.size() > n - 1)
      tokens.resize(n - 1);
    tokens.push_back(vocab.at("[SEP]"));
    for (size_t i = 0; i < n; ++i) {
      auto id = i < tokens.size() ? tokens[i] : vocab.at("[PAD]");
      // Augmented query positions participate in MaxSim, not attention keys.
      if (query && id == vocab.at("[PAD]"))
        id = vocab.at("[MASK]");
      ids.getData()[i] = id;
      bias.getData()[i] = i < tokens.size() ? 0.0f : -10000.0f;
      valid.getData()[i] = query || !skip.count(id);
    }
    return tokens.size();
  }
};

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
  void print(size_t n, size_t dim) {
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
  Tokenizer tokenizer(manifest.vocabPath);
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
  auto encode = [&](Encoding &out, llvm::StringRef text, bool isQuery) {
    size_t n = isQuery ? q : d;
    const size_t used =
        tokenizer.encode(text.str(), isQuery, n, out.ids, out.bias, out.valid);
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
  };
  auto prompts = cfg.prompts;
  if (prompts.empty())
    prompts.push_back(cfg.prompt);
  std::cout << std::setprecision(9);
  for (const auto &prompt : prompts) {
    auto request = parse(prompt);
    auto *obj = request.getAsObject();
    if (!obj)
      throw std::runtime_error("Expected a JSON object");
    auto queryText = obj->getString("query");
    auto docText = obj->getString("document");
    auto *documents = obj->getArray("documents");
    if (obj->size() == 1 && (queryText || docText)) {
      size_t n = queryText ? q : d;
      Encoding out(n, dim);
      encode(out, queryText ? *queryText : *docText, queryText.has_value());
      out.print(n, dim);
      continue;
    }
    if (obj->size() != 2 || !queryText || !documents)
      throw std::runtime_error(
          "Expected query, document, or query and documents");
    Encoding queryOut(q, dim);
    encode(queryOut, *queryText, true);
    std::vector<float> scores;
    for (const auto &item : *documents) {
      auto text = item.getAsString();
      if (!text)
        throw std::runtime_error("Expected a document string");
      Encoding docOut(d, dim);
      encode(docOut, *text, false);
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

//===- ModelSession.h - Test session for DeepSeek serving ----------------===//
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

#ifndef BUDDY_TEST_DEEPSEEK_MODELSESSION_H
#define BUDDY_TEST_DEEPSEEK_MODELSESSION_H

#include "buddy/runtime/core/ModelManifest.h"
#include "buddy/runtime/llm/LLMSession.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

#include <chrono>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <thread>

#define BUDDY_DSR1_MAX_TOKEN_LEN 64

namespace buddy::runtime {

// Only generated model execution is replaced. The adapter, raw codec, host
// sampler, controller, shared ABI adapter and plugin factory are production
// sources. File-backed scripts allow the same seam to run behind dlopen/HTTP.
class ModelSession final : public LLMSession {
public:
  struct Config {
    std::string modelSoPath;
  };
  struct Plan {
    std::vector<std::vector<std::pair<int, float>>> steps{{{151643, 10.0f}}};
    std::string failure;
    int delayMs = 0;
  };
  static std::unique_ptr<ModelSession> create(const Config &config) {
    auto session = std::make_unique<ModelSession>();
    if (config.modelSoPath != "unused-model.so")
      session->scriptPath = config.modelSoPath;
    return session;
  }
  static std::unique_ptr<ModelSession> createFromRax(const std::string &path,
                                                     ModelManifest &manifest) {
    manifest = ModelManifest::loadFromRax(path);
    return create({manifest.soPath});
  }
  ModelSession() : logits(151936, -1000.0f) {}
  ~ModelSession() override { trace("destroy"); }
  void loadWeights(const std::vector<std::string> &paths) override {
    if (paths.empty() || paths.front() == "fail")
      throw std::runtime_error("scripted load failure");
  }
  void resetPosition() override {
    ++resets;
    trace("reset");
    pos = 0;
    step = 0;
    if (!scriptPath.empty()) {
      auto buffer = llvm::MemoryBuffer::getFile(scriptPath);
      if (!buffer)
        throw std::runtime_error("missing execution script");
      auto value = llvm::json::parse((*buffer)->getBuffer());
      if (!value)
        throw std::runtime_error(llvm::toString(value.takeError()));
      const auto *object = value->getAsObject();
      if (!object)
        throw std::runtime_error("invalid execution script");
      plan = Plan{};
      if (auto failure = object->getString("failure"))
        plan.failure = failure->str();
      plan.delayMs = object->getInteger("delay_ms").value_or(0);
      if (const auto *steps = object->getArray("steps")) {
        plan.steps.clear();
        for (const auto &entry : *steps) {
          std::vector<std::pair<int, float>> values;
          for (const auto &pair : *entry.getAsArray()) {
            const auto &items = *pair.getAsArray();
            values.emplace_back(*items[0].getAsInteger(),
                                *items[1].getAsNumber());
          }
          plan.steps.push_back(std::move(values));
        }
      }
    }
    if (plan.failure == "reset")
      throw std::runtime_error("scripted reset failure");
  }
  void prefill(Text<size_t, 2> &tokens) override {
    ++prefills;
    promptTokens.assign(tokens.getData(),
                        tokens.getData() + tokens.getTokenCnt());
    std::string event = "prefill";
    for (size_t token : promptTokens)
      event += " " + std::to_string(token);
    trace(event);
    if (plan.failure == "prefill")
      throw std::runtime_error("scripted prefill failure");
    pos = static_cast<int>(promptTokens.size());
    setLogits();
  }
  void decode(int token) override {
    ++decodes;
    decodeInputs.push_back(token);
    trace("decode " + std::to_string(token));
    if (plan.delayMs > 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(plan.delayMs));
    if (plan.failure == "decode")
      throw std::runtime_error("scripted decode failure");
    ++pos;
    ++step;
    setLogits();
  }
  int position() const override {
    return pos + (plan.failure == "position" ? 1 : 0);
  }
  int vocabSize() const override {
    return plan.failure == "vocabulary" && pos > 0 ? 1 : logits.size();
  }
  const float *logitsData(int offset = 0) const override {
    ++selections;
    offsets.push_back(offset);
    trace("select " + std::to_string(offset));
    if (plan.failure == "logits")
      return nullptr;
    return logits.data();
  }
  bool handleKVCacheOverflow(int, float) override {
    throw std::runtime_error("serving must never shift context");
  }
  static void clearExecution() {
    prefills = decodes = selections = resets = 0;
    promptTokens.clear();
    decodeInputs.clear();
    offsets.clear();
  }
  static Plan plan;
  inline static int prefills = 0, decodes = 0, selections = 0, resets = 0;
  inline static std::vector<size_t> promptTokens;
  inline static std::vector<int> decodeInputs, offsets;

private:
  void trace(const std::string &event) const {
    if (!scriptPath.empty())
      std::ofstream(scriptPath + ".trace", std::ios::app) << event << '\n';
  }
  void setLogits() {
    std::fill(logits.begin(), logits.end(), -1000.0f);
    if (plan.steps.empty())
      throw std::runtime_error("empty execution plan");
    for (auto [token, value] :
         plan.steps[std::min(step, plan.steps.size() - 1)])
      logits.at(token) = value;
  }
  std::string scriptPath;
  std::vector<float> logits;
  size_t step = 0;
  int pos = 0;
};
inline ModelSession::Plan ModelSession::plan;
} // namespace buddy::runtime
#endif

//===- GenerationPlugin.cpp - Script execution under runServingGeneration ===//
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

#include "buddy/runtime/llm/ServingGeneration.h"
#include "buddy/runtime/server/Generation.h"
#include "buddy/runtime/server/PluginAdapter.h"
#include <future>
#include <memory>

using namespace buddy::runtime;
using namespace buddy::runtime::v2;

namespace {
struct Stats {
  int executions = 0;
  int lastResets = 0;
  int lastSummaries = 0;
};

struct Counts {
  int prefills = 0, selects = 0, decodes = 0, done = 0, resets = 0;
  json::Array ids;
};

// One read of the constant logits per real selection by the controller.
struct Session final : LLMSession {
  Counts &counts;
  int pos = 0;
  explicit Session(Counts &counts) : counts(counts) {}
  void loadWeights(const std::vector<std::string> &) override {
    throw std::logic_error("unexpected weight load");
  }
  void resetPosition() override {
    ++counts.resets;
    pos = 0;
  }
  void prefill(buddy::Text<size_t, 2> &tokens) override {
    pos = tokens.getTokenCnt();
    ++counts.prefills;
  }
  void decode(int) override {
    ++counts.decodes;
    ++pos;
  }
  int position() const override { return pos; }
  int vocabSize() const override { return 4; }
  bool handleKVCacheOverflow(int, float) override {
    throw std::logic_error("unexpected shift");
  }
  const float *logitsData(int) const override {
    static constexpr float logits[] = {0.1f, 0.2f, 0.3f, 0.4f};
    ++counts.selects;
    return logits;
  }
};

CompletionResult scripted(const std::string &prompt,
                          const SamplingParams &params,
                          const ServingTextCodec &codec,
                          const CompletionStreamCallback &callback,
                          Counts &counts) {
  std::vector<int> script{0, 1, 2};
  if (prompt == "eos" || prompt == "[user]eos")
    script = {0, 5};
  if (prompt == "bytes" || prompt == "[user]bytes")
    script = {0, 6, 7};
  ServingTokenSource source;
  source.reset = [&] { ++counts.resets; };
  source.prefill = [&](const std::vector<int> &) {
    ++counts.prefills;
    if (prompt == "throw")
      throw std::runtime_error("prefill failed");
  };
  source.decode = [&](int) { ++counts.decodes; };
  source.validToken = [](int id) { return id >= 0 && id < 8; };
  source.selectToken = [&](const std::vector<int> &) {
    auto token = script.at(counts.selects++);
    counts.ids.push_back(token);
    return token;
  };
  return runServingGeneration(prompt, source, params, codec, callback);
}

std::string render(Call &call, bool imageFirst) {
  std::string prompt;
  for (const auto &item : *call.body.getArray("messages")) {
    const auto &message = *item.getAsObject();
    prompt += "[" + message.getString("role")->str() + "]";
    auto &blocks = *message.getArray("content");
    for (const auto &value : blocks) {
      auto &block = *value.getAsObject();
      if (auto text = block.getString("text"))
        prompt += text->str();
      else {
        support(!imageFirst || &value == &blocks.front(),
                "artifact requires leading image");
        auto bytes =
            checkedBuffer(call.payload, *block.get("buffer")->getAsUINT64());
        prompt += "<" + std::to_string(bytes.data[0]) + ">";
      }
    }
  }
  return prompt;
}

json::Object generate(Call &call, bool device, Stats &stats,
                      bool imageFirst = false) {
  auto prompt = call.body.get("messages")
                    ? render(call, imageFirst)
                    : call.body.getString("prompt")->str();
  SamplingParams defaults;
  defaults.seedPolicy = SamplingSeedPolicy::Fixed;
  defaults.fixedSeed = 37;
  defaults.maxNewTokens = -1;
  if (device)
    defaults.stopTokenIds = {4, 5};
  auto params = samplingParams(call.body, defaults);
  Counts counts;
  ServingTextCodec codec;
  codec.contextLength = 5;
  codec.encode = [](const std::string &) { return std::vector<int>{0, 1}; };
  codec.tokenBytes = [&](int id) -> std::string {
    if (!device)
      counts.ids.push_back(id);
    if (id == 6)
      return "\xe4\xb8";
    if (id == 7)
      return "\xad!";
    return std::string(1, 'A' + id);
  };
  auto callback = [&](const CompletionChunk &chunk) {
    if (chunk.done)
      ++counts.done;
    // Deliver a synchronous CHUNK from a plugin worker for the reentry test.
    if (prompt == "worker" && !chunk.done)
      return std::async(std::launch::async,
                        [&] { return forwardChunk(call, chunk); })
          .get();
    return forwardChunk(call, chunk);
  };
  Session session(counts);
  struct Record {
    Counts &counts;
    Stats &stats;
    ~Record() {
      stats.executions += counts.prefills;
      stats.lastResets = counts.resets;
      stats.lastSummaries = counts.done;
    }
  } record{counts, stats};
  auto result =
      device ? scripted(prompt, params, codec, callback, counts)
             : runServingGeneration(prompt, session, params, codec, callback);
  auto output = finalResult(result);
  output["rendered"] = prompt;
  output["prefills"] = counts.prefills;
  output["selects"] = counts.selects;
  output["decodes"] = counts.decodes;
  output["done"] = counts.done;
  output["ids"] = std::move(counts.ids);
  output["random"] = params.seedPolicy == SamplingSeedPolicy::Random;
  output["seed"] = params.fixedSeed;
  const auto &sampler = params.samplerConfig;
  output["sampling"] = json::Array{sampler.temperature,   sampler.topK,
                                   sampler.topP,          sampler.minP,
                                   sampler.repeatPenalty, sampler.repeatLastN};
  return output;
}

void configure(Registry &registry, const json::Object &config,
               const BuddyPayloadV2 &) {
  bool device = flag(config, "device");
  auto declaration = parseObject(
      R"({"streaming":true,"input":["text"],"parameters":{"max_new_tokens":{},"stop":{},"stop_token_ids":{}}})");
  if (!device)
    for (auto key : {"temperature", "top_k", "top_p", "min_p", "repeat_penalty",
                     "repeat_last_n", "seed"})
      (*declaration.getObject("parameters"))[key] = json::Object{};
  auto stats = std::make_shared<Stats>();
  registry.add(status, {}, [stats](Call &) {
    return json::Object{{"executions", stats->executions},
                        {"resets", stats->lastResets},
                        {"summaries", stats->lastSummaries}};
  });
  registry.add(completion, declaration, [device, stats](Call &call) {
    return generate(call, device, *stats);
  });
  if (!flag(config, "text_only"))
    declaration.getArray("input")->push_back("image");
  registry.add(
      chat, std::move(declaration),
      [device, stats, imageFirst = flag(config, "image_first")](Call &call) {
        return generate(call, device, *stats, imageFirst);
      });
}
} // namespace

extern "C" const BuddyServerModelDescriptorV2 *
buddy_server_model_descriptor_v2() {
  return descriptor<configure>();
}

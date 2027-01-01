//===- Generation.cpp - Preserve serving budget, stop and seed semantics -===//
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

#include "buddy/runtime/server/Generation.h"
#include "buddy/runtime/server/PluginAdapter.h"

namespace buddy::runtime::v2 {
namespace {
void setFloat(const json::Object &options, StringRef key, float &target) {
  if (auto number = options.getNumber(key))
    target = checkedFloat(*number, key);
}
} // namespace

SamplingParams samplingParams(const json::Object &body, SamplingParams result) {
  const auto &gen = options(body, "generation");
  auto &config = result.samplerConfig;
  if (auto budget = gen.getInteger("max_new_tokens"))
    result.maxNewTokens = *budget;
  if (auto seed = gen.getInteger("seed")) {
    result.seedPolicy = SamplingSeedPolicy::Fixed;
    result.fixedSeed = *seed;
  } else if (gen.getString("seed") == "random") {
    result.seedPolicy = SamplingSeedPolicy::Random;
  }
  setFloat(gen, "temperature", config.temperature);
  setFloat(gen, "top_p", config.topP);
  setFloat(gen, "min_p", config.minP);
  setFloat(gen, "repeat_penalty", config.repeatPenalty);
  if (auto k = gen.getInteger("top_k"))
    config.topK = *k;
  if (auto n = gen.getInteger("repeat_last_n"))
    config.repeatLastN = *n;
  if (auto *stops = gen.getArray("stop")) {
    result.stop.clear();
    for (const auto &item : *stops)
      result.stop.push_back(item.getAsString()->str());
  }
  if (auto *ids = gen.getArray("stop_token_ids"))
    for (const auto &id : *ids)
      result.stopTokenIds.push_back(*id.getAsInteger());
  return result;
}

bool forwardChunk(Call &call, const CompletionChunk &chunk) {
  // done summarizes the controller result. Only dispatch emits FINAL.
  if (!chunk.done)
    call.delta(chunk.delta, chunk.tokenId);
  else
    call.check();
  return true;
}

json::Object finalResult(const CompletionResult &result) {
  if (result.finishReason == FinishReason::Cancelled)
    throw Error(BUDDY_STATUS_CANCELLED_V2, "generation cancelled");
  if (result.finishReason != FinishReason::Stop &&
      result.finishReason != FinishReason::Length)
    throw Error(BUDDY_STATUS_MODEL_ERROR_V2, "generation did not finish");
  const auto &usage = result.usage;
  return json::Object{
      {"content", result.content},
      {"finish_reason",
       result.finishReason == FinishReason::Stop ? "stop" : "length"},
      {"usage", json::Object{{"prompt_tokens", usage.promptTokens},
                             {"completion_tokens", usage.completionTokens},
                             {"total_tokens", usage.totalTokens}}}};
}
} // namespace buddy::runtime::v2

//===- GenerationJsonCodec.cpp - Shared serving request parsing ---===//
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

#include "GenerationJsonCodec.h"
#include "JsonCodec.h"
#include "buddy/runtime/llm/ServingGeneration.h"

#include <cmath>
#include <limits>
#include <set>

namespace buddy::server {
namespace {
using namespace buddy::runtime;
namespace json = llvm::json;

int64_t integer(const json::Object &object, llvm::StringRef key,
                int64_t minimum, int64_t maximum) {
  const auto value = object.getInteger(key);
  if (!value || *value < minimum || *value > maximum)
    throw JsonCodecError(key.str() + ": integer outside supported range");
  return *value;
}

void scalar(const json::Object &object, const char *key, float &target,
            SamplingParams &sampling, uint64_t option) {
  if (!object.get(key))
    return;
  const auto value = object.getNumber(key);
  if (!value || !std::isfinite(*value) ||
      std::abs(*value) > std::numeric_limits<float>::max())
    throw JsonCodecError(std::string(key) + ": expected a finite number");
  target = static_cast<float>(*value);
  sampling.requestedOptions |= option;
}

void integral(const json::Object &object, const char *key, int &target,
              SamplingParams &sampling, uint64_t option, int minimum) {
  if (!object.get(key))
    return;
  target = integer(object, key, minimum, std::numeric_limits<int>::max());
  sampling.requestedOptions |= option;
}
} // namespace

void parseServingSampling(const llvm::json::Object &object,
                          buddy::runtime::SamplingParams &sampling,
                          const buddy::runtime::GenerationCapabilities &caps) {
  // Explicitly reject unimplemented options, even if they equal a default.
  // This allowlist also prevents silently accepting a client contract switch.
  static const std::set<std::string> supported = {
      "prompt",         "input",       "messages",
      "model",          "image_path",  "stream",
      "stream_options", "n_predict",   "max_completion_tokens",
      "max_tokens",     "temperature", "top_k",
      "top_p",          "min_p",       "repeat_penalty",
      "repeat_last_n",  "seed",        "stop",
      "stop_token_ids"};
  for (const auto &field : object)
    if (!supported.count(field.first.str()))
      throw JsonCodecError("unsupported request field: " + field.first.str());
  sampling.contract = GenerationContract::Serving;
  // Highest-priority alias wins, but validate every explicitly supplied alias.
  for (const char *key : {"max_tokens", "max_completion_tokens", "n_predict"})
    integral(object, key, sampling.maxNewTokens, sampling, GenerationBudget,
             -1);
  auto &config = sampling.samplerConfig;
  scalar(object, "temperature", config.temperature, sampling,
         GenerationTemperature);
  integral(object, "top_k", config.topK, sampling, GenerationTopK,
           std::numeric_limits<int>::min());
  scalar(object, "top_p", config.topP, sampling, GenerationTopP);
  scalar(object, "min_p", config.minP, sampling, GenerationMinP);
  scalar(object, "repeat_penalty", config.repeatPenalty, sampling,
         GenerationRepeatPenalty);
  integral(object, "repeat_last_n", config.repeatLastN, sampling,
           GenerationRepeatLastN, 0);
  if (object.get("seed")) {
    const int64_t seed = integer(object, "seed", -1, UINT32_MAX);
    sampling.requestedOptions |= GenerationSeed;
    if (seed != -1 && seed != UINT32_MAX) {
      sampling.seedPolicy = SamplingSeedPolicy::Fixed;
      sampling.fixedSeed = static_cast<uint32_t>(seed);
    }
  }
  if (const auto *value = object.get("stop")) {
    sampling.requestedOptions |= GenerationStop;
    if (auto text = value->getAsString()) {
      sampling.stop.push_back(text->str());
    } else if (const auto *array = value->getAsArray()) {
      for (const auto &entry : *array) {
        auto text = entry.getAsString();
        if (!text)
          throw JsonCodecError("stop: expected strings");
        sampling.stop.push_back(text->str());
      }
    } else {
      throw JsonCodecError("stop: expected string or array of strings");
    }
  }
  if (const auto *value = object.get("stop_token_ids")) {
    sampling.requestedOptions |= GenerationStopTokenIds;
    const auto *array = value->getAsArray();
    if (!array)
      throw JsonCodecError("stop_token_ids: expected array");
    for (const auto &entry : *array) {
      auto id = entry.getAsInteger();
      if (!id || *id < 0 || *id > std::numeric_limits<int>::max())
        throw JsonCodecError("stop_token_ids: expected nonnegative token IDs");
      sampling.stopTokenIds.push_back(*id);
    }
  }
  if (sampling.requestedOptions & ~caps.options)
    throw JsonCodecError("requested generation option is not supported");
  validateServingSampling(sampling);
}

bool parseServingStreamOptions(const llvm::json::Object &object, bool chat) {
  if (object.get("stream") && !object.getBoolean("stream"))
    throw JsonCodecError("stream: expected boolean");
  const auto *value = object.get("stream_options");
  if (!value)
    return false;
  const auto *options = value->getAsObject();
  if (!chat || !object.getBoolean("stream").value_or(false) || !options)
    throw JsonCodecError("stream_options requires streaming chat");
  for (const auto &field : *options)
    if (field.first != "include_usage")
      throw JsonCodecError("unsupported stream_options field");
  if (options->get("include_usage") && !options->getBoolean("include_usage"))
    throw JsonCodecError("include_usage: expected boolean");
  return options->getBoolean("include_usage").value_or(false);
}
} // namespace buddy::server

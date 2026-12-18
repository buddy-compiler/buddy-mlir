//===- DeepSeekR1ResidentModelTest.cpp ------------------------------------===//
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

// RUN: buddy-deepseek-resident-model-test \
// RUN:   %S/../../../examples/BuddyDeepSeekR1/vocab.txt \
// RUN:   %S/../../../examples/BuddyDeepSeekR1/deepseek-r1.json

#include "buddy/runtime/models/DeepSeekR1ResidentModel.h"
#include "buddy/runtime/models/DeepSeekR1RawCodec.h"
#include "buddy/runtime/models/ModelSession.h"

#include <iostream>
#include <stdexcept>

using namespace buddy::runtime;
namespace {
void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}
template <typename F> void rejects(F function) {
  bool rejected = false;
  try {
    function();
  } catch (const std::exception &) {
    rejected = true;
  }
  require(rejected, "expected rejection");
}
void script(std::initializer_list<int> tokens) {
  ModelSession::plan = {};
  ModelSession::plan.steps.clear();
  for (int token : tokens)
    ModelSession::plan.steps.push_back({{token, 10}});
  ModelSession::clearExecution();
}
} // namespace
int main(int argc, char **argv) {
  try {
    require(argc == 3, "expected vocabulary and chat template");
    DeepSeekR1RawCodec codec(argv[1]);
    // Full raw bytes, spaces, newline, special pieces, partial UTF-8 and NUL.
    for (const std::string &text :
         {std::string("  A  B\n"), std::string("\xe2\x82\xac"),
          std::string("\0\xff", 2), std::string("<|end▁of▁sentence|>after")}) {
      std::string roundtrip;
      for (int token : codec.encode(text))
        roundtrip += codec.tokenBytes(token);
      require(roundtrip == text, "raw codec changed bytes");
    }
    rejects([&] { codec.tokenBytes(-1); });
    rejects([&] { codec.tokenBytes(codec.vocabSize()); });
    ResidentModelConfig config;
    config.modelSoPath = "unused-model.so";
    config.weightPaths = {"unused-weights.data"};
    config.vocabPath = argv[1];
    DeepSeekR1ResidentModel model;
    model.load(config);
    require(model.generationCapabilities().contract ==
                GenerationContract::Serving,
            "serving capability missing");
    require(!model.generationCapabilities().chat, "chat without template");
    CompletionRequest request;
    request.prompt = "A";
    const auto expectedPrompt = codec.encode("A", true);
    for (bool countOnly : {false, true}) {
      auto result = model.tokenize({"A", true, countOnly});
      require(result.count == expectedPrompt.size(), "raw tokenize count");
      require(result.tokens ==
                  (countOnly ? std::vector<int>{} : expectedPrompt),
              "raw tokenize IDs");
    }
    // Padding has the highest logit but must never enter host sampling.
    for (int budget : {0, 1, -1}) {
      script({32});
      ModelSession::plan.steps[0].push_back({151900, 100});
      request.sampling.maxNewTokens = budget;
      int summaries = 0;
      const auto result =
          model.completeStream(request, [&](const CompletionChunk &c) {
            require(!c.id.empty() && c.model == "deepseek_r1",
                    "chunk identity");
            if (c.done)
              ++summaries;
            else
              require(c.tokenId == 32, "sampled padded vocabulary");
            return true;
          });
      const int expected = budget < 0 ? 64 - expectedPrompt.size() : budget;
      require(result.usage.promptTokens == int(expectedPrompt.size()),
              "prompt usage");
      require(result.content == std::string(expected, 'A'), "budget content");
      require(result.usage.completionTokens == expected, "generated budget");
      require(result.usage.totalTokens == int(expectedPrompt.size()) + expected,
              "total usage");
      require(summaries == 1 && result.finishReason == FinishReason::Length,
              "one normal controller summary");
      require(ModelSession::prefills == 1 &&
                  ModelSession::selections == expected &&
                  ModelSession::decodes == std::max(0, expected - 1),
              "execution counts");
      if (budget <= 1 && budget >= 0)
        require(result.timings.tokensPerSecond == 0,
                "single prediction throughput");
      if (expected > 0)
        require(ModelSession::offsets.front() == int(expectedPrompt.size()) - 1,
                "prefill logits offset");
    }
    request.sampling.maxNewTokens = 8;
    script({151643});
    auto result = model.complete(request);
    require(result.content.empty() && result.usage.completionTokens == 1 &&
                result.finishReason == FinishReason::Stop &&
                ModelSession::decodes == 0,
            "first EOS usage");
    script({32, 33, 34});
    request.sampling.stop = {"AB"};
    result = model.complete(request);
    require(result.content.empty() && result.usage.completionTokens == 2 &&
                ModelSession::decodes == 1,
            "cross-token stop");
    request.sampling.stop.clear();
    request.sampling.stopTokenIds = {33};
    script({32, 33});
    result = model.complete(request);
    require(result.content == "A" && result.usage.completionTokens == 2,
            "requested stop ID usage");
    request.sampling.stopTokenIds = {-1};
    ModelSession::clearExecution();
    rejects([&] { model.complete(request); });
    require(ModelSession::prefills == 0, "invalid ID executed model");
    request.sampling.stopTokenIds = {codec.vocabSize()};
    rejects([&] { model.complete(request); });
    request.sampling.stopTokenIds.clear();
    // Partial UTF-8 is repaired only by the controller, after raw stop
    // matching.
    const int euroFirst = codec.encode(std::string("\xe2", 1)).at(0);
    const int euroSecond = codec.encode(std::string("\x82", 1)).at(0);
    const int euroThird = codec.encode(std::string("\xac", 1)).at(0);
    script({euroFirst, euroSecond, euroThird, 151643});
    result = model.complete(request);
    require(result.content == "€" && result.usage.completionTokens == 4,
            "UTF-8 join");
    script({euroFirst, 151643});
    require(model.complete(request).content == "\xef\xbf\xbd", "UTF-8 repair");
    script({euroFirst, euroSecond, euroThird});
    request.sampling.stop = {std::string("\x82", 1)};
    require(model.complete(request).content == "\xef\xbf\xbd",
            "stop before UTF-8");
    request.sampling.stop.clear();
    // Context bounds are checked on the entire encoded prompt, without
    // truncation.
    request.prompt.clear();
    for (int i = 0; i < 63; ++i)
      request.prompt += "<|EOT|>";
    script({32});
    result = model.complete(request);
    require(result.usage.promptTokens == 64 &&
                result.usage.completionTokens == 0 &&
                ModelSession::prefills == 1 && ModelSession::selections == 0,
            "full context prefill-only");
    request.prompt += "<|EOT|>";
    ModelSession::clearExecution();
    rejects([&] { model.complete(request); });
    require(ModelSession::prefills == 0, "oversize prompt executed");
    request.prompt = "A";
    script({32, 33});
    int callbacks = 0;
    result = model.completeStream(request, [&](const CompletionChunk &) {
      ++callbacks;
      return false;
    });
    require(result.finishReason == FinishReason::Cancelled && callbacks == 1 &&
                ModelSession::decodes == 0 && ModelSession::resets == 2,
            "cancellation callback/reset contract");
    script({32});
    request.sampling.maxNewTokens = 1;
    result = model.completeStream(
        request, [&](const CompletionChunk &c) { return !c.done; });
    require(result.finishReason == FinishReason::Length &&
                ModelSession::resets == 2,
            "summary cancellation preserves finalized result");
    rejects([&] {
      model.completeStream(request, [](const CompletionChunk &) -> bool {
        throw std::runtime_error("callback failed");
      });
    });
    for (const char *failure :
         {"reset", "prefill", "decode", "logits", "position", "vocabulary"}) {
      script({32, 33});
      request.sampling.maxNewTokens = 3;
      ModelSession::plan.failure = failure;
      rejects([&] { model.complete(request); });
      require(ModelSession::resets == 2, "exception cleanup reset");
      script({151643});
      require(model.complete(request).finishReason == FinishReason::Stop,
              "session not reusable after exception");
    }
    // Fixed zero and nonzero seeds, with actual repeated token sequences.
    for (uint32_t seed : {0u, 19u}) {
      request.sampling.maxNewTokens = 12;
      request.sampling.samplerConfig.temperature = 1;
      request.sampling.seedPolicy = SamplingSeedPolicy::Fixed;
      request.sampling.fixedSeed = seed;
      script({32});
      ModelSession::plan.steps[0] = {{32, 1}, {33, 1}};
      const auto first = model.complete(request);
      require(first.content == model.complete(request).content,
              "seed determinism");
      require(first.content.size() == 12, "sampled sequence length");
    }
    request.sampling = {};
    config.chatTemplatePath = argv[2];
    script({151643});
    model.load(config);
    require(model.generationCapabilities().chat, "loaded template capability");
    ChatCompletionRequest chat;
    chat.messages.push_back({"user", "A"});
    const auto rendered = model.renderChat(chat);
    const auto chatTokens = codec.encode(rendered);
    result = model.chat(chat);
    require(ModelSession::promptTokens ==
                std::vector<size_t>(chatTokens.begin(), chatTokens.end()),
            "chat template was applied twice");
    require(result.usage.promptTokens == int(chatTokens.size()),
            "chat prompt usage");
    request.prompt = rendered;
    require(model.complete(request).usage.promptTokens ==
                result.usage.promptTokens,
            "completion added duplicate BOS");
    config.weightPaths = {"fail"};
    rejects([&] { model.load(config); });
    require(model.status().state == ModelLoadState::Error &&
                model.generationCapabilities().options == 0 &&
                !model.generationCapabilities().chat,
            "stale capabilities after failed reload");
    rejects([&] { model.complete(request); });
    config.weightPaths = {"unused"};
    model.load(config);
    require(model.chat(chat).finishReason == FinishReason::Stop,
            "reload recovery");
    std::cout << "DeepSeek production resident generation tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

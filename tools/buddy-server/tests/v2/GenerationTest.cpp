//===- GenerationTest.cpp - Measure real controller calls and sampled IDs ===//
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

#include "TestSupport.h"
#include "buddy/runtime/llm/Sampler.h"
#include <cfenv>

using namespace buddy::runtime::v2;
using buddy::server::ServerModelV2;

static json::Array reference(uint32_t seed) {
  buddy::SamplerConfig config;
  config.temperature = 1;
  buddy::Sampler sampler(config, seed);
  const float logits[] = {0.1f, 0.2f, 0.3f, 0.4f};
  json::Array ids;
  for (int i = 0; i < 3; ++i)
    ids.push_back(sampler.sample(logits, 4, {}));
  return ids;
}

static void exercise(const char *path, bool asChat) {
  ServerModelV2 host(path, payload());
  ServerModelV2 device(path, payload(R"({"device":true})"));
  auto run = [&](ServerModelV2 &model, std::string options,
                 std::string prompt = "test",
                 uint32_t expected = BUDDY_STATUS_OK_V2) {
    auto input =
        asChat
            ? R"({"messages":[{"role":"user","content":[{"type":"text","text":")" +
                  prompt + R"("}]}],)"
            : R"({"prompt":")" + prompt + R"(",)";
    input += R"("generation":{)" + options + "}}";
    auto result = model.invoke(request(
        payload(input), asChat ? "buddy.chat@1" : "buddy.completion@1"));
    CHECK_V2(result.status == expected);
    return expected == BUDDY_STATUS_OK_V2 ? parseObject(result.metadata)
                                          : json::Object{};
  };
  auto executions = [](ServerModelV2 &model) {
    return *parseObject(
                model.invoke(request(payload(), "buddy.status@1")).metadata)
                .getInteger("executions");
  };
  for (auto option :
       {R"("temperature":0)", R"("top_p":1)", R"("seed":0)", R"("top_k":0)"})
    run(device, option, "test", BUDDY_STATUS_NOT_SUPPORTED_V2);
  for (auto bad : {R"("seed":4294967295)", R"("seed":-1)", R"("seed":true)",
                   R"("top_p":0)", R"("min_p":1.1)", R"("repeat_penalty":0)",
                   R"("temperature":1e40)", R"("repeat_last_n":-1)",
                   R"("top_k":2147483648)", R"("max_new_tokens":1.5)",
                   R"("top_p":1e-60)", R"("stop_token_ids":[4])"})
    run(host, bad, "test", BUDDY_STATUS_INVALID_ARGUMENT_V2);
  // Keep these literals raw. A JSON serializer would normalize the input.
  for (auto literal : {"+1", "01", "-01", "1.", ".1", "1.e0", "1e+", "1e-999",
                       "1.0000000000000001", "-0.99999999999999999", "0.1"})
    run(host, std::string(R"("max_new_tokens":)") + literal, "test",
        BUDDY_STATUS_INVALID_ARGUMENT_V2);
  for (auto bad : {R"("top_k":1e-999)", R"("seed":1.0000000000000001)"})
    run(host, bad, "test", BUDDY_STATUS_INVALID_ARGUMENT_V2);
  CHECK_V2(!executions(device) && !executions(host));
  for (auto option : {R"("max_new_tokens":1.0)", R"("max_new_tokens":10e-1)",
                      R"("max_new_tokens":1E+0,"temperature":0.8)"})
    CHECK_V2(
        run(host, option, R"(\"+1\" \\ 01 1. 1e-999)").getInteger("selects") ==
        1);
  for (auto *model : {&device, &host}) {
    for (int budget : {0, 1, -1}) {
      int count = budget < 0 ? 3 : budget;
      auto result =
          run(*model, R"("max_new_tokens":)" + std::to_string(budget));
      CHECK_V2(result.getInteger("prefills") == 1 &&
               result.getInteger("selects") == count);
      CHECK_V2(result.getInteger("decodes") == std::max(count - 1, 0) &&
               result.getInteger("done") == 1);
      const auto &usage = options(result, "usage");
      CHECK_V2(usage.getInteger("prompt_tokens") == 2 &&
               usage.getInteger("completion_tokens") == count);
      CHECK_V2(usage.getInteger("total_tokens") == 2 + count &&
               result.getString("finish_reason") == "length");
    }
  }
  // A real field can round to an integer. Use the raw token and check the
  // value that actually reached the sampler, including a large exponent.
  for (auto [literal, expected] :
       {std::pair{"1.0000000000000001", 1.0f},
        {"0.99999999999999999", 1.0f},
        {"3.141592653589793e18", 3.141592653589793e18f},
        {"0.8", 0.8f},
        {"1e20", 1e20f}}) {
    auto result = run(host, std::string(R"("temperature":)") + literal);
    auto *sampling = result.getArray("sampling");
    CHECK_V2(sampling && !sampling->empty() &&
             sampling->front().getAsNumber() == static_cast<double>(expected));
    CHECK_V2(result.getInteger("prefills") == 1);
  }
  run(host,
      R"("temperature":1.0000000000000001,"max_new_tokens":1.0000000000000001)",
      "test", BUDDY_STATUS_INVALID_ARGUMENT_V2);
  run(host, R"("temperature":1.0000000000000001,"top_k":-1.0000000000000001)",
      "test", BUDDY_STATUS_INVALID_ARGUMENT_V2);
  run(host, R"("temperature":1e-999)", "test",
      BUDDY_STATUS_INVALID_ARGUMENT_V2);

  // The caller controls the floating point environment. A budget must have
  // the same integer semantics in every rounding mode.
  const int saved = std::fegetround();
  CHECK_V2(saved != -1);
  for (int mode : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
    CHECK_V2(std::fesetround(mode) == 0);
    auto before = executions(host);
    for (auto bad : {"0.9999999999999999", "1.0000000000000002", "3e-324",
                     "1.0000000000000001", "-0.99999999999999999"}) {
      run(host, std::string(R"("max_new_tokens":)") + bad, "test",
          BUDDY_STATUS_INVALID_ARGUMENT_V2);
      CHECK_V2(std::fegetround() == mode);
    }
    CHECK_V2(executions(host) == before);
    for (std::string budget : {"0", "1", "-1", "1.0", "1e0"}) {
      auto result = run(host, R"("max_new_tokens":)" + budget);
      CHECK_V2(std::fegetround() == mode && result.getInteger("prefills") == 1);
      CHECK_V2(result.getInteger("selects") == (budget == "0"    ? 0
                                                : budget == "-1" ? 3
                                                                 : 1));
    }
  }
  CHECK_V2(std::fesetround(saved) == 0);

  for (uint32_t seed : {0u, 42u, 4294967294u}) {
    auto expected = reference(seed);
    for (int repeat = 0; repeat < 2; ++repeat) {
      auto result =
          run(host, R"("temperature":1,"seed":)" + std::to_string(seed));
      CHECK_V2(result.getBoolean("random") == false &&
               result.getInteger("seed") == seed);
      CHECK_V2(*result.getArray("ids") == expected);
    }
  }
  auto tuned = run(
      host,
      R"("temperature":0,"top_k":2,"top_p":0.5,"min_p":0.25,"repeat_penalty":1.5,"repeat_last_n":0)");
  CHECK_V2(
      (*tuned.getArray("sampling") == json::Array{0, 2, 0.5, 0.25, 1.5, 0}));
  CHECK_V2(run(host, "").getInteger("seed") == 37);
  CHECK_V2(run(host, R"("seed":"random")").getBoolean("random") == true);
  for (auto prompt : {"test", "eos", "bytes"}) {
    auto result =
        run(device,
            std::string(prompt) == "bytes" ? R"("stop":["中"])"
                                           : R"("stop_token_ids":[1])",
            prompt);
    CHECK_V2(result.getString("content") == "A" &&
             result.getString("finish_reason") == "stop");
    CHECK_V2(options(result, "usage").getInteger("completion_tokens") ==
             (std::string(prompt) == "bytes" ? 3 : 2));
  }
}
int main(int argc, char **argv) {
  CHECK_V2(argc == 2);
  exercise(argv[1], false);
  exercise(argv[1], true);
}

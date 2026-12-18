//===- DeepSeekServingPluginTest.cpp - Production plugin checks ---===//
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

#include "JsonCodec.h"
#include "ServerModelPluginHandle.h"
#include "ServerModelRequest.h"
#include "buddy/runtime/core/ServerModelABIConversion.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <random>
#include <thread>

using namespace buddy::runtime;
using namespace buddy::server;
namespace {
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
std::string read(const std::string &path) {
  std::ifstream input(path);
  return {std::istreambuf_iterator<char>(input), {}};
}
struct Capture {
  int summaries = 0, finals = 0, deltas = 0;
  int cancelAt = 0;
  bool throwOnDelta = false;
  CompletionResult result;
  std::string deltasText;
  std::vector<int> tokens;
  uint32_t operation = BUDDY_SERVER_OPERATION_COMPLETION;
  std::function<void()> onDelta;
};
BuddyServerEmitResultV1 capture(void *data, const BuddyServerEventV1 *event) {
  auto &out = *static_cast<Capture *>(data);
  require(event->operation == out.operation, "ABI event operation");
  if (event->kind == BUDDY_SERVER_EVENT_FINAL) {
    ++out.finals;
    out.result.content = server_abi::copy(event->completion.content);
    out.result.finishReason =
        static_cast<FinishReason>(event->completion.finishReason);
    auto u = event->completion.usage;
    out.result.usage = {u.promptTokens, u.completionTokens, u.totalTokens};
  } else {
    require(event->kind == BUDDY_SERVER_EVENT_CHUNK, "unexpected ABI event");
    if (event->completionChunk.done) {
      ++out.summaries;
      require(out.finals == 0, "summary must precede FINAL");
    } else {
      ++out.deltas;
      out.tokens.push_back(event->completionChunk.tokenId);
      out.deltasText += server_abi::copy(event->completionChunk.delta);
      if (out.onDelta)
        out.onDelta();
      if (out.throwOnDelta)
        throw std::runtime_error("emit failed");
    }
  }
  return out.cancelAt && out.deltas + out.summaries + out.finals == out.cancelAt
             ? BUDDY_SERVER_EMIT_CANCEL
             : BUDDY_SERVER_EMIT_CONTINUE;
}
template <typename F> void fails(F fn, BuddyServerStatusCodeV1 expected) {
  bool rejected = false;
  try {
    fn();
  } catch (const ServerModelError &ex) {
    rejected = true;
    require(ex.status() == expected, ex.what());
  }
  require(rejected, "expected plugin error");
}
struct Fixture {
  std::string script, vocab, tmpl, name = "deepseek_r1", weight = "unused";
  BuddyServerStringViewV1 weightView;
  BuddyServerLoadArgsV1 args{};
  Fixture(const std::string &directory, const char *vocabPath,
          const char *templatePath)
      : script(directory + "/execution.json"), vocab(vocabPath),
        tmpl(templatePath) {
    std::filesystem::create_directories(directory);
    weightView = server_abi::view(weight);
    args.structSize = sizeof(args);
    args.modelName = server_abi::view(name);
    args.modelSoPath = server_abi::view(script);
    args.weightPaths = &weightView;
    args.weightPathCount = 1;
    args.vocabPath = server_abi::view(vocab);
    args.chatTemplatePath = server_abi::view(tmpl);
    plan();
  }
  void plan(const std::string &json =
                R"({"steps":[[[32,10]],[[33,10]],[[151643,10]]]})") {
    std::ofstream(script) << json;
    std::ofstream(script + ".trace", std::ios::trunc);
  }
  Capture invoke(ServerModelPluginHandle &plugin, const std::string &json,
                 Capture out = {}, bool chat = false) {
    auto caps = plugin.generationCapabilities();
    ServerModelRequest wire;
    CompletionRequest completion;
    ChatCompletionRequest chatRequest;
    if (chat) {
      auto decoded = parseChatCompletionRequest(json, caps);
      chatRequest = std::move(decoded.request);
      wire.setChat(chatRequest, decoded.stream);
      out.operation = BUDDY_SERVER_OPERATION_CHAT;
    } else {
      auto decoded = parseCompletionRequest(json, caps);
      completion = std::move(decoded.request);
      wire.setCompletion(completion, decoded.stream);
    }
    BuddyServerCallV1 call{};
    call.structSize = sizeof(call);
    call.request = &wire.request();
    plugin.invoke(call, capture, &out);
    return out;
  }
};
} // namespace
int main(int argc, char **argv) {
  try {
    require(argc == 5,
            "expected plugin, vocabulary, template, scratch directory");
    Fixture f(argv[4], argv[2], argv[3]);
    ServerModelPluginHandle plugin(argv[1]);
    plugin.create("deepseek_r1");
    require(plugin.generationCapabilities().options == 0,
            "unloaded capability");
    plugin.load(f.args);
    const auto caps = plugin.generationCapabilities();
    require(caps.contract == GenerationContract::Serving && caps.chat &&
                caps.options == HostGenerationOptions,
            "loaded capabilities");
    for (bool chat : {false, true}) {
      for (bool stream : {false, true}) {
        const auto out = f.invoke(
            plugin,
            std::string(chat ? R"({"input":"A",)" : R"({"prompt":"A",)") +
                R"("n_predict":2,"stream":)" + (stream ? "true}" : "false}"),
            {}, chat);
        require(out.result.content == "AB" &&
                    out.result.usage.completionTokens == 2,
                "ABI generated budget");
        require(out.finals == 1 && out.summaries == int(stream) &&
                    out.deltas == (stream ? 2 : 0),
                "summary versus ABI FINAL");
      }
    }
    // Independent standard-library sampling oracle (unequal probabilities avoid
    // unstable ties). Effective token IDs prove zero survived both conversions.
    for (uint32_t seed : {0u, 19u}) {
      f.plan(R"({"steps":[[[32,1.5],[33,1.0]]]})");
      std::mt19937 rng(seed);
      const float first = 1.0f / (1.0f + std::exp(-0.5f));
      std::discrete_distribution<int> distribution(
          {double(first), double(1.0f - first)});
      std::string expected;
      for (int i = 0; i < 12; ++i)
        expected += distribution(rng) == 0 ? 'A' : 'B';
      for (bool chat : {false, true}) {
        for (int repeat = 0; repeat < 2; ++repeat) {
          auto out = f.invoke(
              plugin,
              std::string(chat ? R"({"input":"A",)" : R"({"prompt":"A",)") +
                  R"("n_predict":12,"temperature":1,"stream":true,"seed":)" +
                  std::to_string(seed) + "}",
              {}, chat);
          require(out.result.content == expected && out.deltasText == expected,
                  "fixed-seed effective token sequence");
          require(out.tokens.size() == expected.size(), "token sequence size");
          for (size_t i = 0; i < expected.size(); ++i)
            require(out.tokens[i] == expected[i] - 'A' + 32,
                    "sampled token ID");
        }
      }
    }

    // Default/random policy is separate; do not assert random outputs differ.
    for (const std::string seed :
         {"", ",\"seed\":-1", ",\"seed\":4294967295"}) {
      auto out =
          f.invoke(plugin, R"({"prompt":"A","n_predict":3,"temperature":1)" +
                               seed + "}");
      require(out.result.content.size() == 3, "random policy length");
    }
    f.plan();
    CompletionRequest request;
    request.prompt = "A";
    request.sampling.contract = GenerationContract::Serving;
    request.sampling.maxNewTokens = 3;
    ServerModelRequest wire;
    wire.setCompletion(request, true);
    BuddyServerCallV1 call{};
    call.structSize = sizeof(call);
    call.request = &wire.request();
    for (int cancelAt : {1, 3}) { // delta and normal controller summary
      Capture out;
      out.cancelAt = cancelAt;
      fails([&] { plugin.invoke(call, capture, &out); },
            BUDDY_SERVER_STATUS_CANCELLED);
      require(out.finals == 0 && out.deltas + out.summaries == cancelAt,
              "callbacks after cancellation");
      require(read(f.script + ".trace").find("reset") != std::string::npos,
              "cancellation reset");
      require(
          f.invoke(plugin, R"({"prompt":"A","n_predict":1})").result.content ==
              "A",
          "reuse after cancellation");
    }
    Capture throwing;
    throwing.throwOnDelta = true;
    fails([&] { plugin.invoke(call, capture, &throwing); },
          BUDDY_SERVER_STATUS_MODEL_ERROR);
    require(throwing.finals == 0, "FINAL after exception");
    for (const char *failure : {"prefill", "decode", "logits"}) {
      f.plan(std::string(R"({"steps":[[[32,10]]],"failure":")") + failure +
             "\"}");
      Capture out;
      fails([&] { plugin.invoke(call, capture, &out); },
            BUDDY_SERVER_STATUS_MODEL_ERROR);
      require(out.finals == 0 && out.summaries == 0,
              "exception finalized normally");
      f.plan();
      require(
          f.invoke(plugin, R"({"prompt":"A","n_predict":1})").result.content ==
              "A",
          "reuse after model exception");
    }
    // Explicit options unsupported by the loaded contract cannot execute.
    request.sampling.requestedOptions = 1ull << 60;
    wire.setCompletion(request, false);
    f.plan();
    Capture invalid;
    fails([&] { plugin.invoke(call, capture, &invalid); },
          BUDDY_SERVER_STATUS_NOT_SUPPORTED);
    require(read(f.script + ".trace").empty(), "unsupported option executed");
    request.sampling.requestedOptions = 0;
    wire.setCompletion(request, true);
    auto legacyRequest = wire.request();
    legacyRequest.structSize = BUDDY_SERVER_REQUEST_V1_BASE_SIZE;
    call.request = &legacyRequest;
    fails([&] { plugin.invoke(call, capture, &invalid); },
          BUDDY_SERVER_STATUS_NOT_SUPPORTED);
    require(read(f.script + ".trace").empty(), "old host request executed");
    call.request = &wire.request();
    call.isCancelled = [](void *) -> uint32_t { return 1; };
    fails([&] { plugin.invoke(call, capture, &invalid); },
          BUDDY_SERVER_STATUS_CANCELLED);
    require(read(f.script + ".trace").empty(), "pre-cancelled call executed");
    call.isCancelled = nullptr;
    auto badLoad = f.args;
    const std::string missing = f.script + ".missing-vocab";
    badLoad.vocabPath = server_abi::view(missing);
    fails([&] { plugin.load(badLoad); }, BUDDY_SERVER_STATUS_MODEL_ERROR);
    require(plugin.status().state == BUDDY_SERVER_MODEL_ERROR &&
                plugin.generationCapabilities().options == 0 &&
                !plugin.generationCapabilities().chat,
            "stale capabilities after load failure");
    plugin.load(f.args);
    require(
        f.invoke(plugin, R"({"prompt":"A","n_predict":1})").result.content ==
            "A",
        "failed load recovery");
    // Actual production plugin: invocation holds the library/object alive, and
    // load/capability queries serialize with generation, even in emit
    // callbacks.
    auto owned = std::make_unique<ServerModelPluginHandle>(argv[1]);
    owned->create("deepseek_r1");
    owned->load(f.args);
    auto *active = owned.get();
    std::promise<void> entered, release;
    auto gate = release.get_future().share();
    Capture blocking;
    blocking.onDelta = [&] {
      entered.set_value();
      gate.wait();
    };
    request.sampling.maxNewTokens = 1;
    wire.setCompletion(request, true);
    auto invoke = std::async(std::launch::async,
                             [&] { active->invoke(call, capture, &blocking); });
    entered.get_future().wait();
    auto query = std::async(std::launch::async,
                            [&] { return active->generationCapabilities(); });
    auto load = std::async(std::launch::async, [&] { active->load(f.args); });
    require(query.wait_for(std::chrono::milliseconds(40)) ==
                    std::future_status::timeout &&
                load.wait_for(std::chrono::milliseconds(40)) ==
                    std::future_status::timeout,
            "query/load overlapped generation");
    release.set_value();
    invoke.get();
    query.get();
    load.get();
    std::promise<void> enteredClose, releaseClose;
    auto gateClose = releaseClose.get_future().share();
    Capture closing;
    closing.onDelta = [&] {
      enteredClose.set_value();
      gateClose.wait();
    };
    invoke = std::async(std::launch::async,
                        [&] { active->invoke(call, capture, &closing); });
    enteredClose.get_future().wait();
    auto destroy = std::async(std::launch::async, [&] { owned.reset(); });
    require(destroy.wait_for(std::chrono::milliseconds(40)) ==
                std::future_status::timeout,
            "plugin destroyed during invocation");
    releaseClose.set_value();
    invoke.get();
    destroy.get();
    require(closing.finals == 1,
            "active call did not finalize before destruction");
    std::cout << "DeepSeek production plugin tests passed\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}

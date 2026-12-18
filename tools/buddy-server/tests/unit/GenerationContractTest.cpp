//===- GenerationContractTest.cpp - Shared generation ABI compatibility ---===//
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
#include <iostream>

using namespace buddy::server;
using namespace buddy::runtime;
namespace {
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
BuddyServerEmitResultV1 capture(void *data, const BuddyServerEventV1 *event) {
  require(event->kind == BUDDY_SERVER_EVENT_FINAL, "expected old V1 FINAL");
  *static_cast<std::string *>(data) =
      server_abi::copy(event->completion.content);
  return BUDDY_SERVER_EMIT_CONTINUE;
}
} // namespace
int main(int argc, char **argv) {
  try {
    require(argc == 2, "expected frozen V1 plugin");
    ServerModelPluginHandle old(argv[1]);
    old.create("old_v1");
    BuddyServerLoadArgsV1 args{};
    args.structSize = sizeof(args);
    old.load(args);
    auto caps = old.generationCapabilities();
    require(caps.contract == GenerationContract::Legacy,
            "old V1 selected serving rules");
    auto decoded = parseCompletionRequest(
        R"({"prompt":"A","max_tokens":7,"seed":0})", caps);
    ServerModelRequest wire;
    wire.setCompletion(decoded.request, false);
    BuddyServerCallV1 call{};
    call.structSize = sizeof(call);
    call.request = &wire.request();
    std::string result;
    old.invoke(call, capture, &result);
    require(result == "7:0", "old V1 completion layout changed");
    auto chat = parseChatCompletionRequest(
        R"({"input":"A","max_tokens":9,"seed":123})", caps);
    wire.setChat(chat.request, false);
    old.invoke(call, capture, &result);
    require(result == "9:123", "old V1 chat layout changed");
    caps = {GenerationContract::Serving, GenerationBudget, false};
    // Explicit presence must be tested even for a default or empty value.
    for (const char *field : {R"("temperature":0)", R"("top_k":0)",
                              R"("seed":0)", R"("stop":[])"}) {
      bool rejected = false;
      try {
        parseCompletionRequest(std::string(R"({"prompt":"A",)") + field + "}",
                               caps);
      } catch (const JsonCodecError &) {
        rejected = true;
      }
      require(rejected, "explicit unsupported default option was ignored");
    }
    caps.options = HostGenerationOptions;
    decoded = parseCompletionRequest(
        R"({"prompt":"A","n_predict":0,"temperature":0,"top_k":0,"top_p":1,"min_p":0,"repeat_penalty":1,"repeat_last_n":64,"seed":0,"stop":[],"stop_token_ids":[]})",
        caps);
    wire.setCompletion(decoded.request, false);
    auto roundtrip = server_abi::completion(wire.request().completion);
    server_abi::generation(wire.request(), roundtrip.sampling);
    require(roundtrip.sampling.requestedOptions == HostGenerationOptions,
            "explicit option presence lost in ABI conversion");
    require(roundtrip.sampling.seedPolicy == SamplingSeedPolicy::Fixed &&
                roundtrip.sampling.fixedSeed == 0 &&
                roundtrip.sampling.maxNewTokens == 0,
            "zero budget/seed lost in ABI conversion");
    for (const char *seed : {"", ",\"seed\":-1", ",\"seed\":4294967295"}) {
      decoded = parseCompletionRequest(
          std::string(R"({"prompt":"A")") + seed + "}", caps);
      wire.setCompletion(decoded.request, false);
      server_abi::generation(wire.request(), roundtrip.sampling);
      require(roundtrip.sampling.seedPolicy == SamplingSeedPolicy::Random,
              "random seed policy lost in ABI conversion");
    }
    std::cout
        << "Generation contract and frozen V1 compatibility tests passed\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}

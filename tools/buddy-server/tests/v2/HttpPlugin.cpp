//===- HttpPlugin.cpp - Controlled V2 HTTP fixture ------------------------===//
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

#include "buddy/runtime/server/Protocol.h"
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>

struct BuddyModelV2 {};

namespace {
using namespace buddy::runtime::v2;
using namespace std::chrono_literals;

std::string path(const char *name) {
  return std::string(std::getenv("BUDDY_HTTP_TEST_DIR")) + "/" + name;
}

void trace(const char *name, StringRef line = "true") {
  std::ofstream(path(name), std::ios::app) << line.str() << '\n';
}

bool signalled(const char *name) { return std::ifstream(path(name)).good(); }

bool waitFor(const char *name, const BuddyRequestV2 *request = nullptr) {
  auto end = std::chrono::steady_clock::now() + 12s;
  while (!signalled(name)) {
    if (request && interruption(*request)) {
      trace("cancelled");
      return false;
    }
    if (std::chrono::steady_clock::now() >= end)
      return false;
    std::this_thread::sleep_for(5ms);
  }
  return true;
}

uint32_t openModel(const BuddyPayloadV2 *config, BuddyModelV2 **out,
                   BuddyErrorV2 *) noexcept {
  *out = nullptr;
  try {
    trace("open", {config->metadata.data, config->metadata.size});
    if (signalled("gate") && !waitFor("load"))
      return BUDDY_STATUS_MODEL_ERROR_V2;
    *out = new BuddyModelV2;
    return BUDDY_STATUS_OK_V2;
  } catch (...) {
    return BUDDY_STATUS_INTERNAL_ERROR_V2;
  }
}

uint32_t invoke(BuddyModelV2 *, const BuddyRequestV2 *request,
                BuddyEmitFnV2 emit, void *data, BuddyErrorV2 *error) noexcept {
  try {
    auto send = [&](uint32_t kind, StringRef text) {
      BuddyPayloadV2 payload{
          sizeof(payload), {text.data(), text.size()}, nullptr, 0};
      BuddyEventV2 event{sizeof(event), kind, request->requestId, &payload};
      auto response = emit(data, &event);
      if (response == BUDDY_EMIT_CANCEL_V2 && interruption(*request))
        trace("emit-cancelled");
      return response == BUDDY_EMIT_CONTINUE_V2;
    };
    auto operationName = operation(request);
    if (operationName == describe) {
      trace("describe");
      std::ifstream file(path("description"));
      std::string description;
      std::getline(file, description);
      return send(BUDDY_EVENT_FINAL_V2, description)
                 ? BUDDY_STATUS_OK_V2
                 : BUDDY_STATUS_INTERNAL_ERROR_V2;
    }

    auto body = metadata(request->payload);
    trace("calls",
          serialize(json::Object{{"operation", operationName},
                                 {"payload", json::Object(body)},
                                 {"deadline", request->deadlineUnixNs},
                                 {"probe", request->isCancelled != nullptr}}));
    auto mode = body.getString("prompt").value_or("");
    if (auto *messages = body.getArray("messages");
        messages && !messages->empty()) {
      auto *blocks = messages->back().getAsObject()->getArray("content");
      if (!blocks->empty())
        mode = *blocks->front().getAsObject()->getString("text");
    }
    if (mode.consume_front("status-")) {
      StringRef detail = R"({"secret":"private diagnostic"})";
      if (error->capacity >= detail.size()) {
        std::memcpy(error->data, detail.data(), detail.size());
        error->size = detail.size();
      }
      uint32_t status;
      if (!mode.getAsInteger(10, status))
        return status;
    }
    if (mode == "missing")
      return BUDDY_STATUS_OK_V2;
    if (mode == "hold") {
      trace("holding");
      if (!waitFor("release", request))
        return BUDDY_STATUS_CANCELLED_V2;
    }
    if (flag(body, "stream") && mode != "only-final" && mode != "empty" &&
        mode != "late" && mode != "duplicate") {
      if (mode == "gated") {
        trace("entered");
        if (!waitFor("first", request))
          return BUDDY_STATUS_CANCELLED_V2;
      }
      if (mode == "huge") {
        std::string chunk =
            R"({"delta":")" + std::string(16 * 1024 * 1024, 'x') + R"("})";
        trace("sending");
        if (!send(BUDDY_EVENT_CHUNK_V2, chunk))
          return BUDDY_STATUS_CANCELLED_V2;
      } else if (mode == "blank") {
        if (!send(BUDDY_EVENT_CHUNK_V2, R"({"delta":"","token_id":0})"))
          return BUDDY_STATUS_CANCELLED_V2;
      } else {
        if (!send(BUDDY_EVENT_CHUNK_V2, R"({"delta":"你","token_id":42})"))
          return BUDDY_STATUS_CANCELLED_V2;
        if (mode == "partial")
          return BUDDY_STATUS_MODEL_ERROR_V2;
        if (mode == "gated") {
          trace("between");
          if (!waitFor("second", request))
            return BUDDY_STATUS_CANCELLED_V2;
        }
        if (!send(BUDDY_EVENT_CHUNK_V2, R"({"delta":"好"})"))
          return BUDDY_STATUS_CANCELLED_V2;
      }
    }
    auto final =
        serialize(json::Object{{"content", mode == "empty" ? "" : "你好"},
                               {"finish_reason", "stop"},
                               {"usage", json::Object{{"prompt_tokens", 3},
                                                      {"completion_tokens", 2},
                                                      {"total_tokens", 5}}}});
    if (!send(BUDDY_EVENT_FINAL_V2, final))
      return BUDDY_STATUS_CANCELLED_V2;
    if (mode == "duplicate")
      send(BUDDY_EVENT_FINAL_V2, final);
    if (mode == "late")
      return BUDDY_STATUS_MODEL_ERROR_V2;
    return BUDDY_STATUS_OK_V2;
  } catch (...) {
    return BUDDY_STATUS_INTERNAL_ERROR_V2;
  }
}

void closeModel(BuddyModelV2 *model) {
  delete model;
  trace("closed");
}
} // namespace

extern "C" const BuddyServerModelDescriptorV2 *
buddy_server_model_descriptor_v2() {
  static const BuddyServerModelDescriptorV2 descriptor{
      sizeof(descriptor), BUDDY_SERVER_MODEL_ABI_VERSION_V2, openModel, invoke,
      closeModel};
  return &descriptor;
}

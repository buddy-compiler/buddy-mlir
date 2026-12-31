//===- EventsTest.cpp - Verify both sides of synchronous event delivery --===//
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
#include "buddy/runtime/server/PluginAdapter.h"
#include <cstdlib>
#include <dlfcn.h>

using namespace buddy::runtime::v2;
using buddy::server::ServerModelV2;

static void faulty(const char *path) {
  ServerModelV2 model(path, payload());
  auto body = payload(R"({"prompt":"x"})");
  for (auto fault : {"wrong-id", "short-event", "short-payload",
                     "missing-final", "duplicate", "after-final", "bad-json",
                     "bad-usage", "chunk", "late-error"}) {
    setenv("BUDDY_TEST_FAULT", fault, 1);
    int calls = 0;
    auto result = model.invoke(request(body), [&](const BuddyEventV2 &) {
      ++calls;
      return BUDDY_EMIT_CONTINUE_V2;
    });
    bool late = std::string(fault) == "late-error";
    CHECK_V2(result.status == (late ? BUDDY_STATUS_MODEL_ERROR_V2
                                    : BUDDY_STATUS_INTERNAL_ERROR_V2));
    CHECK_V2(result.metadata.empty() && calls <= 1);
    if (late)
      CHECK_V2(calls == 1);
  }
  setenv("BUDDY_TEST_FAULT", "binary", 1);
  auto result = model.invoke(request(body));
  CHECK_V2(result.status == BUDDY_STATUS_OK_V2);
  CHECK_V2((result.buffers == std::vector<std::vector<uint8_t>>{{1, 2, 3}}));
  unsetenv("BUDDY_TEST_FAULT");
}

static void streaming(const char *path) {
  ServerModelV2 model(path, payload(R"({"device":true})"));
  auto body = payload(
      R"({"prompt":"bytes","stream":true,"generation":{"stop":["中"]}})");
  auto input = request(body);
  auto last = [&] {
    return parseObject(
        model.invoke(request(payload(), "buddy.status@1")).metadata);
  };
  std::string events, content;
  auto collect = [&](const BuddyEventV2 &event) {
    CHECK_V2(event.requestId == 42);
    auto object = metadata(event.payload);
    if (event.kind == BUDDY_EVENT_CHUNK_V2) {
      auto delta = object.getString("delta");
      CHECK_V2(delta && object.getInteger("token_id"));
      content += delta->str();
      events += delta->empty() ? 'E' : 'C';
    } else {
      CHECK_V2(object.getInteger("done") == 1);
      events += 'F';
    }
    return BUDDY_EMIT_CONTINUE_V2;
  };
  auto result = model.invoke(input, collect);
  CHECK_V2(result.status == BUDDY_STATUS_OK_V2 && content == "A" &&
           events == "CEEF");
  CHECK_V2(parseObject(result.metadata).getString("content") == content);
  for (auto response : {BUDDY_EMIT_CANCEL_V2, BUDDY_EMIT_ERROR_V2}) {
    for (auto kind : {BUDDY_EVENT_CHUNK_V2, BUDDY_EVENT_FINAL_V2}) {
      events.clear();
      auto rejected = model.invoke(input, [&](const BuddyEventV2 &event) {
        collect(event);
        return event.kind == kind ? response : BUDDY_EMIT_CONTINUE_V2;
      });
      CHECK_V2(rejected.status == (response == BUDDY_EMIT_CANCEL_V2
                                       ? BUDDY_STATUS_CANCELLED_V2
                                       : BUDDY_STATUS_INTERNAL_ERROR_V2));
      auto after = last();
      CHECK_V2(after.getInteger("resets") ==
               (kind == BUDDY_EVENT_CHUNK_V2 ? 2 : 1));
      CHECK_V2(after.getInteger("summaries") ==
               (kind == BUDDY_EVENT_CHUNK_V2 ? 0 : 1));
      CHECK_V2(rejected.metadata.empty() &&
               events == (kind == BUDDY_EVENT_CHUNK_V2 ? "C" : "CEEF"));
    }
  }
  events.clear();
  CHECK_V2(
      model.invoke(request(payload(R"({"prompt":"x"})")), collect).status ==
          BUDDY_STATUS_OK_V2 &&
      events == "F");
  events.clear();
  CHECK_V2(
      model.invoke(
               request(payload(
                   R"({"prompt":"x","stream":true,"generation":{"max_new_tokens":0}})")),
               collect)
              .status == BUDDY_STATUS_OK_V2 &&
      events == "F");
  events.clear();
  input.deadlineUnixNs = 1;
  CHECK_V2(model.invoke(input, collect).status ==
               BUDDY_STATUS_DEADLINE_EXCEEDED_V2 &&
           events.empty());
  input.deadlineUnixNs = 0;
  bool stop = false;
  input.isCancelled = [](void *p) -> uint32_t {
    return *static_cast<bool *>(p);
  };
  input.cancellationUserData = &stop;
  auto interrupted = model.invoke(input, [&](const BuddyEventV2 &event) {
    stop = true;
    return collect(event);
  });
  CHECK_V2(interrupted.status == BUDDY_STATUS_CANCELLED_V2 && events == "C");
  CHECK_V2(model.invoke(input, collect).status == BUDDY_STATUS_CANCELLED_V2 &&
           events == "C");
  stop = false;
  auto throwing = [](const BuddyEventV2 &) -> uint32_t { throw 1; };
  CHECK_V2(model.invoke(input, throwing).status ==
           BUDDY_STATUS_INTERNAL_ERROR_V2);
  auto failure = model.invoke(request(payload(R"({"prompt":"throw"})")));
  CHECK_V2(failure.status == BUDDY_STATUS_MODEL_ERROR_V2 &&
           failure.detail.find("prefill failed") != std::string::npos);
  CHECK_V2(last().getInteger("resets") == 2 &&
           last().getInteger("summaries") == 0);
  CHECK_V2(model.invoke(input).status == BUDDY_STATUS_OK_V2);
}

static void registerInterrupted(Registry &registry, const json::Object &,
                                const BuddyPayloadV2 &) {
  auto declaration = parseObject(R"({"input":["text"],"streaming":true})");
  registry.add(completion, std::move(declaration), [](Call &call) {
    try {
      call.delta("first");
    } catch (const Error &e) {
      auto mode = call.body.getString("prompt");
      if (mode == "propagate")
        throw;
      if (mode == "wrap")
        throw std::runtime_error(e.what());
    }
    return json::Object{};
  });
}

static void directCancellation() {
  auto *api = descriptor<registerInterrupted>();
  BuddyModelV2 *model = nullptr;
  auto config = payload();
  CHECK_V2(api->open(&config, &model, nullptr) == BUDDY_STATUS_OK_V2);
  auto describeRequest = request(config, "buddy.describe@1");
  auto accept = [](void *, const BuddyEventV2 *) {
    return BUDDY_EMIT_CONTINUE_V2;
  };
  CHECK_V2(api->invoke(model, &describeRequest, accept, nullptr, nullptr) ==
           BUDDY_STATUS_OK_V2);

  for (auto mode : {"propagate", "return", "wrap"}) {
    auto raw = std::string(R"({"stream":true,"prompt":")") + mode + R"("})";
    auto body = payload(raw);
    auto input = request(body);
    std::string events;
    auto cancel = [](void *data, const BuddyEventV2 *event) {
      *static_cast<std::string *>(data) +=
          event->kind == BUDDY_EVENT_CHUNK_V2 ? 'C' : 'F';
      return BUDDY_EMIT_CANCEL_V2;
    };
    CHECK_V2(api->invoke(model, &input, cancel, &events, nullptr) ==
             BUDDY_STATUS_CANCELLED_V2);
    CHECK_V2(events == "C");
  }
  api->close(model);
}

// Bypass the host checks to verify the plugin independently.
static void direct(const char *path, bool device) {
  void *library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  CHECK_V2(library);
  auto entry = reinterpret_cast<BuddyServerModelDescriptorFnV2>(
      dlsym(library, BUDDY_SERVER_MODEL_DESCRIPTOR_SYMBOL_V2));
  CHECK_V2(entry);
  auto *api = entry();
  BuddyModelV2 *model = nullptr;
  auto config = device ? payload(R"({"device":true})") : payload();
  CHECK_V2(api->open(&config, &model, nullptr) == BUDDY_STATUS_OK_V2);
  auto body = payload();
  auto input = request(body, "buddy.describe@1");
  input.requestId = 0;
  int calls = 0;
  auto emit = [](void *p, const BuddyEventV2 *event) {
    ++*static_cast<int *>(p);
    return event->requestId == 1 ? BUDDY_EMIT_CANCEL_V2
                                 : BUDDY_EMIT_CONTINUE_V2;
  };
  CHECK_V2(api->invoke(model, &input, emit, &calls, nullptr) ==
               BUDDY_STATUS_OK_V2 &&
           calls == 1);
  body = payload(R"({"prompt":"x"})");
  input = request(body);
  input.requestId = 1;
  CHECK_V2(api->invoke(model, &input, emit, &calls, nullptr) ==
               BUDDY_STATUS_CANCELLED_V2 &&
           calls == 2);
  input.isCancelled = [](void *) -> uint32_t { return 1; };
  CHECK_V2(api->invoke(model, &input, emit, &calls, nullptr) ==
               BUDDY_STATUS_CANCELLED_V2 &&
           calls == 2);
  input.isCancelled = nullptr;
  input.deadlineUnixNs = 1;
  CHECK_V2(api->invoke(model, &input, emit, &calls, nullptr) ==
               BUDDY_STATUS_DEADLINE_EXCEEDED_V2 &&
           calls == 2);
  input.deadlineUnixNs = 0;
  if (!device) {
    api->close(model);
    dlclose(library);
    return;
  }
  char byte = '!';
  BuddyErrorV2 error{sizeof(error), &byte, 1, 123};
  body = payload(R"({"prompt":"x","generation":{"seed":0}})");
  CHECK_V2(api->invoke(model, &input, emit, &calls, &error) ==
           BUDDY_STATUS_NOT_SUPPORTED_V2);
  CHECK_V2(byte == '!' && error.size == 0 && calls == 2);
  error.structSize = BUDDY_V2_FIELD_END(BuddyErrorV2, size) - 1;
  CHECK_V2(api->invoke(model, &input, emit, &calls, &error) ==
           BUDDY_STATUS_INVALID_ARGUMENT_V2);

  api->close(model);
  model = nullptr;
  auto bad = payload("[]");
  CHECK_V2(api->open(&bad, &model, nullptr) ==
               BUDDY_STATUS_INVALID_ARGUMENT_V2 &&
           !model);
  dlclose(library);
}

int main(int argc, char **argv) {
  CHECK_V2(argc == 3);
  faulty(argv[2]);
  streaming(argv[1]);
  directCancellation();
  direct(argv[1], true);
  direct(argv[2], false);
}

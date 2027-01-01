//===- PluginAdapter.cpp - Frozen V2 plugin dispatch ---------------------===//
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

#include "buddy/runtime/server/PluginAdapter.h"
#include <cstring>

using namespace buddy::runtime::v2;

struct BuddyModelV2 {
  explicit BuddyModelV2(Registry registry)
      : registry(std::move(registry)), description(makeDescription()),
        capabilities(parseObject(description)) {}

  std::string makeDescription() const {
    json::Object operations;
    for (const auto &entry : registry.entries)
      operations[entry.first] = json::Object(entry.second.declaration);
    json::Value snapshot =
        json::Object{{"operations", std::move(operations)},
                     {"max_concurrency", registry.concurrency}};
    normalizeDeclarationIntegers(snapshot);
    return serialize(snapshot);
  }

  void dispatch(const BuddyRequestV2 &request, BuddyEmitFnV2 emit,
                void *data) const {
    auto name = operation(&request);
    auto body = capabilities.validate(request);
    Call call(body, request, emit, data);
    call.check();
    if (name == describe) {
      call.send(BUDDY_EVENT_FINAL_V2, description);
      return;
    }
    json::Object result;
    try {
      result = registry.entries.at(name.str()).handler(call);
    } catch (...) {
      // A handler may wrap the exception from delta() or check(). Preserve
      // the first interruption without polling again on unrelated failures.
      if (call.stopped)
        call.check();
      throw;
    }
    call.send(BUDDY_EVENT_FINAL_V2, serialize(std::move(result)));
  }

  const Registry registry;
  const std::string description;
  const Capabilities capabilities;
};

namespace buddy::runtime::v2 {

void Registry::add(StringRef name, json::Object declaration, Handler handler) {
  support(name == completion || name == chat || name == status,
          "unsupported operation " + name.str());
  require(handler && !entries.count(name.str()),
          "missing or duplicate handler " + name.str());
  entries.emplace(name.str(),
                  Entry{std::move(declaration), std::move(handler)});
}

void Registry::setMaxConcurrency(uint32_t limit) {
  require(limit != 0, "invalid concurrency");
  concurrency = limit;
}

namespace adapter {
namespace {
uint32_t fail(BuddyErrorV2 *error, uint32_t code,
              const char *message) noexcept {
  if (error && error->capacity) {
    try {
      auto detail =
          serialize(json::Object{{"message", json::fixUTF8(message)}});
      if (detail.size() <= error->capacity) {
        std::memcpy(error->data, detail.data(), detail.size());
        error->size = detail.size();
      }
    } catch (...) {
      // Reporting an error must not mask it, even on allocation failure.
    }
  }
  return code;
}

template <typename Fn> uint32_t protect(BuddyErrorV2 *error, Fn run) noexcept {
  if (error) {
    if (error->structSize < BUDDY_V2_FIELD_END(BuddyErrorV2, size))
      return BUDDY_STATUS_INVALID_ARGUMENT_V2;
    error->size = 0;
    if (!error->data && error->capacity)
      return BUDDY_STATUS_INVALID_ARGUMENT_V2;
  }
  try {
    run();
    return BUDDY_STATUS_OK_V2;
  } catch (const Error &e) {
    return fail(error, e.code, e.what());
  } catch (const std::invalid_argument &e) {
    return fail(error, BUDDY_STATUS_INVALID_ARGUMENT_V2, e.what());
  } catch (const std::bad_alloc &) {
    return BUDDY_STATUS_RESOURCE_EXHAUSTED_V2;
  } catch (const std::exception &e) {
    return fail(error, BUDDY_STATUS_MODEL_ERROR_V2, e.what());
  } catch (...) {
    return fail(error, BUDDY_STATUS_INTERNAL_ERROR_V2,
                "unknown plugin failure");
  }
}
} // namespace

uint32_t open(Configure configure, const BuddyPayloadV2 *config,
              BuddyModelV2 **out, BuddyErrorV2 *error) noexcept {
  if (out)
    *out = nullptr;
  return protect(error, [&] {
    require(out && configure, "missing output or configuration hook");
    auto body = metadata(config);
    Registry registry;
    configure(registry, body, *config);
    *out = new BuddyModelV2(std::move(registry));
  });
}

uint32_t invoke(BuddyModelV2 *model, const BuddyRequestV2 *request,
                BuddyEmitFnV2 emit, void *data, BuddyErrorV2 *error) noexcept {
  return protect(error, [&] {
    require(model && request && emit, "missing model, request or callback");
    model->dispatch(*request, emit, data);
  });
}

void close(BuddyModelV2 *model) noexcept { delete model; }
} // namespace adapter
} // namespace buddy::runtime::v2

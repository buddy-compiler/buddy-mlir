//===- ServerModelV2.cpp - Open, describe and call a V2 plugin -----------===//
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

#include "ServerModelV2.h"
#include "llvm/ADT/ScopeExit.h"
#include <stdexcept>

namespace buddy::server {
namespace {

const BuddyServerModelDescriptorV2 *resolve(const ServerModelLibrary &library) {
  auto entry =
      reinterpret_cast<BuddyServerModelDescriptorFnV2>(library.entry());
  auto *d = entry();
  if (!d ||
      d->structSize < BUDDY_V2_FIELD_END(BuddyServerModelDescriptorV2, close) ||
      d->abiVersion != BUDDY_SERVER_MODEL_ABI_VERSION_V2 || !d->open ||
      !d->invoke || !d->close)
    throw std::runtime_error("invalid V2 descriptor");
  return d;
}

using namespace runtime::v2;

struct Events {
  const BuddyRequestV2 &request;
  bool streaming;
  const EventListener &listener;
  bool final = false;
  InvocationResult result{BUDDY_STATUS_OK_V2};

  uint32_t stop(uint32_t code) {
    result = {code};
    return code == BUDDY_STATUS_CANCELLED_V2 ? BUDDY_EMIT_CANCEL_V2
                                             : BUDDY_EMIT_ERROR_V2;
  }

  uint32_t accept(const BuddyEventV2 *event) {
    if (result.status || final || !event ||
        event->structSize < BUDDY_V2_FIELD_END(BuddyEventV2, payload) ||
        event->requestId != request.requestId)
      return stop(BUDDY_STATUS_INTERNAL_ERROR_V2);
    if (auto code = interruption(request))
      return stop(code);
    auto body = metadata(event->payload);
    validateOutput(operation(&request), event->kind, body);
    if (event->kind == BUDDY_EVENT_CHUNK_V2) {
      if (!streaming)
        return stop(BUDDY_STATUS_INTERNAL_ERROR_V2);
    } else if (event->kind == BUDDY_EVENT_FINAL_V2) {
      final = true;
      auto &payload = *event->payload;
      result.metadata.assign(payload.metadata.data, payload.metadata.size);
      for (uint64_t i = 0; i < payload.bufferCount; ++i) {
        auto bytes = payload.buffers[i];
        auto &copy = result.buffers.emplace_back();
        if (bytes.size)
          copy.assign(bytes.data, bytes.data + bytes.size);
      }
    } else
      return stop(BUDDY_STATUS_INTERNAL_ERROR_V2);

    auto response = listener ? listener(*event) : BUDDY_EMIT_CONTINUE_V2;
    if (response == BUDDY_EMIT_CANCEL_V2)
      return stop(BUDDY_STATUS_CANCELLED_V2);
    if (response != BUDDY_EMIT_CONTINUE_V2)
      return stop(BUDDY_STATUS_INTERNAL_ERROR_V2);
    return BUDDY_EMIT_CONTINUE_V2;
  }

  static uint32_t receive(void *data, const BuddyEventV2 *event) noexcept {
    auto &self = *static_cast<Events *>(data);
    try {
      return self.accept(event);
    } catch (...) {
      return self.stop(BUDDY_STATUS_INTERNAL_ERROR_V2);
    }
  }
};

} // namespace

ServerModelV2::ServerModelV2(const std::string &path,
                             const BuddyPayloadV2 &config)
    : library(path, ServerABI::V2), descriptor(resolve(library)),
      model(nullptr, descriptor->close) {
  runtime::v2::metadata(&config);
  BuddyModelV2 *handle = nullptr;
  char bytes[1024]{};
  BuddyErrorV2 error{sizeof(error), bytes, sizeof(bytes), 0};
  auto status = descriptor->open(&config, &handle, &error);
  if (status != BUDDY_STATUS_OK_V2 || !handle)
    throw std::runtime_error(
        "V2 open failed: " +
        std::string(bytes, error.size <= sizeof(bytes) ? error.size : 0));
  model.reset(handle);
  BuddyPayloadV2 empty{sizeof(empty), {"{}", 2}, nullptr, 0};
  BuddyRequestV2 query{
      sizeof(query), 0,       0,      {describe.data(), describe.size()},
      &empty,        nullptr, nullptr};
  auto result = dispatch(query, false, {});
  if (result.status != BUDDY_STATUS_OK_V2)
    throw std::runtime_error("V2 describe failed: " + result.detail);
  snapshot = std::move(result.metadata);
  capabilities = std::make_unique<const runtime::v2::Capabilities>(
      runtime::v2::parseObject(snapshot));
}

bool ServerModelV2::tryAcquire() const {
  uint32_t count = active.load();
  while (count < maxConcurrency())
    if (active.compare_exchange_weak(count, count + 1))
      return true;
  return false;
}

InvocationResult ServerModelV2::invoke(const BuddyRequestV2 &request,
                                       const EventListener &listener) const {
  if (!tryAcquire())
    return {BUDDY_STATUS_RESOURCE_EXHAUSTED_V2};
  llvm::scope_exit release([&] { --active; });
  return invokeAcquired(request, listener);
}

InvocationResult
ServerModelV2::invokeAcquired(const BuddyRequestV2 &request,
                              const EventListener &listener) const {
  try {
    if (auto code = interruption(request))
      return {code};
    auto body = capabilities->validate(request);
    // Discovery runs exactly once, before publication. Later queries use
    // the frozen data even if a plugin would return different declarations.
    if (operation(&request) == describe) {
      Events events{request, false, listener};
      BuddyPayloadV2 payload{
          sizeof(payload), {snapshot.data(), snapshot.size()}, nullptr, 0};
      BuddyEventV2 event{sizeof(event), BUDDY_EVENT_FINAL_V2, request.requestId,
                         &payload};
      Events::receive(&events, &event);
      if (!events.result.status)
        if (auto code = interruption(request))
          return {code};
      return std::move(events.result);
    }
    return dispatch(request, flag(body, "stream"), listener);
  } catch (const runtime::v2::Error &e) {
    return {e.code, e.what()};
  }
}

InvocationResult ServerModelV2::dispatch(const BuddyRequestV2 &request,
                                         bool streaming,
                                         const EventListener &listener) const {
  Events events{request, streaming, listener};
  char bytes[1024]{};
  BuddyErrorV2 error{sizeof(error), bytes, sizeof(bytes), 0};
  auto status = descriptor->invoke(model.get(), &request, Events::receive,
                                   &events, &error);
  if (events.result.status)
    return std::move(events.result);
  if (status != BUDDY_STATUS_OK_V2)
    return {status,
            std::string(bytes, error.size <= sizeof(bytes) ? error.size : 0)};
  if (!events.final)
    return {BUDDY_STATUS_INTERNAL_ERROR_V2, "missing FINAL"};
  if (auto code = interruption(request))
    return {code};
  return std::move(events.result);
}
} // namespace buddy::server

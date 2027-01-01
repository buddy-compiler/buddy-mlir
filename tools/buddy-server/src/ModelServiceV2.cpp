//===- ModelServiceV2.cpp - Schedule calls against one published instance ===//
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

#include "ModelServiceV2.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/SaveAndRestore.h"
#include <chrono>

namespace buddy::server {
namespace {
// A callback can enter other services before calling back into this one.
// Each frame lives until its synchronous invocation and callbacks return.
struct Invocation {
  const ModelServiceV2 *service;
  const Invocation *parent;
};
thread_local const Invocation *currentInvocation = nullptr;

bool inCallChain(const ModelServiceV2 *service) {
  for (auto *call = currentInvocation; call; call = call->parent)
    if (call->service == service)
      return true;
  return false;
}

bool hasCancellationProbe(const BuddyRequestV2 &request) {
  return request.structSize >=
             BUDDY_V2_FIELD_END(BuddyRequestV2, cancellationUserData) &&
         request.isCancelled;
}

struct CancellationProbe {
  const Invocation *frame;
  const BuddyRequestV2 &request;

  static uint32_t poll(void *data) noexcept {
    const auto &probe = *static_cast<const CancellationProbe *>(data);
    llvm::SaveAndRestore scope(currentInvocation, probe.frame);
    return probe.request.isCancelled(probe.request.cancellationUserData);
  }
};
} // namespace

ModelServiceV2::~ModelServiceV2() { unload(); }

void ModelServiceV2::reload(const std::string &path,
                            const BuddyPayloadV2 &config) {
  std::lock_guard<std::mutex> transition(lifecycle);
  drain();
  auto ready = std::make_unique<ServerModelV2>(path, config);
  std::lock_guard<std::mutex> lock(mutex);
  instance = std::move(ready);
  closing = false;
}

void ModelServiceV2::unload() {
  std::lock_guard<std::mutex> transition(lifecycle);
  drain();
}

void ModelServiceV2::drain() {
  std::unique_lock<std::mutex> lock(mutex);
  if (!instance)
    return;
  closing = true;
  changed.notify_all();
  changed.wait(lock, [&] { return queue.empty() && !instance->active.load(); });
  auto retired = std::move(instance);
  lock.unlock();
  // Run plugin destructors without the admission lock. Lifecycle operations
  // remain serialized until close and dlclose have both returned.
}

std::string ModelServiceV2::description() const {
  std::lock_guard<std::mutex> lock(mutex);
  return instance && !closing ? instance->description() : std::string{};
}

uint32_t ModelServiceV2::acquire(const BuddyRequestV2 &request,
                                 std::unique_lock<std::mutex> &lock,
                                 bool canWait) {
  if (!instance || closing)
    return BUDDY_STATUS_NOT_READY_V2;
  if (queue.empty() && instance->tryAcquire())
    return BUDDY_STATUS_OK_V2;
  if (!canWait || queue.size() >= capacity)
    return BUDDY_STATUS_RESOURCE_EXHAUSTED_V2;
  auto ticket = queue.insert(queue.end(), &request);
  llvm::scope_exit remove([&] {
    queue.erase(ticket);
    changed.notify_all();
  });
  for (;;) {
    // User cancellation probes can call back into the host. The queue entry
    // keeps this instance alive while the scheduler lock is dropped.
    lock.unlock();
    auto code = runtime::v2::interruption(request);
    lock.lock();
    if (closing)
      return BUDDY_STATUS_CANCELLED_V2;
    if (code)
      return code;
    if (queue.begin() == ticket && instance->tryAcquire())
      return BUDDY_STATUS_OK_V2;

    // The C cancellation probe has no notification primitive.
    if (request.deadlineUnixNs || hasCancellationProbe(request))
      changed.wait_for(lock, std::chrono::milliseconds(5));
    else
      changed.wait(lock);
  }
}

InvocationResult ModelServiceV2::invoke(const BuddyRequestV2 &request,
                                        const EventListener &listener) {
  // The outer call cannot release its slot (or advance its queue ticket
  // during a cancellation probe) until the nested call returns.
  const bool canWait = !inCallChain(this);
  const Invocation frame{this, currentInvocation};
  llvm::SaveAndRestore scope(currentInvocation, &frame);
  std::unique_lock<std::mutex> lock(mutex);
  if (auto code = acquire(request, lock, canWait))
    return {code};
  lock.unlock();
  llvm::scope_exit release([&] {
    lock.lock();
    --instance->active;
    changed.notify_all();
  });
  // A plugin can poll for cancellation or emit events on a worker thread.
  // Both callbacks borrow the same call chain until invokeAcquired returns.
  EventListener onEvent;
  if (listener)
    onEvent = [&](const BuddyEventV2 &event) {
      llvm::SaveAndRestore callbackScope(currentInvocation, &frame);
      return listener(event);
    };
  if (!hasCancellationProbe(request))
    return instance->invokeAcquired(request, onEvent);

  CancellationProbe probe{&frame, request};
  auto forwarded = request;
  forwarded.structSize = sizeof(forwarded);
  forwarded.isCancelled = CancellationProbe::poll;
  forwarded.cancellationUserData = &probe;
  return instance->invokeAcquired(forwarded, onEvent);
}
} // namespace buddy::server

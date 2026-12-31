//===- LifecycleTest.cpp - Coordinate saturation, unload and failed reload ===//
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
#include "TestSupport.h"
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iostream>
#include <optional>
#include <thread>

using buddy::server::ModelServiceV2;
using namespace std::chrono;

namespace {
struct Probe {
  std::promise<void> queued;
  std::atomic<bool> cancel{false};
  bool seen = false;
  static uint32_t poll(void *context) {
    auto &probe = *static_cast<Probe *>(context);
    if (!probe.seen) {
      probe.seen = true;
      probe.queued.set_value();
    }
    return probe.cancel.load();
  }
};

void reentrantEvents(const char *path) {
  ModelServiceV2 service(1);
  service.reload(path, payload());
  auto empty = payload();
  auto status = request(empty, "buddy.status@1");
  status.requestId = 2;
  auto caller = std::this_thread::get_id();
  for (bool stream : {false, true}) {
    auto body =
        stream
            ? payload(
                  R"({"prompt":"worker","stream":true,"generation":{"max_new_tokens":1}})")
            : payload(R"({"prompt":"x"})");
    std::string events;
    int nestedEvents = 0;
    auto result = service.invoke(request(body), [&](const BuddyEventV2 &event) {
      if (event.kind == BUDDY_EVENT_CHUNK_V2)
        CHECK_V2(std::this_thread::get_id() != caller);
      events += event.kind == BUDDY_EVENT_FINAL_V2 ? 'F' : 'C';
      // No deadline or cancellation can break a wait on our own slot.
      auto nested = service.invoke(status, [&](const BuddyEventV2 &) {
        ++nestedEvents;
        return BUDDY_EMIT_CONTINUE_V2;
      });
      CHECK_V2(nested.status == BUDDY_STATUS_RESOURCE_EXHAUSTED_V2);
      return BUDDY_EMIT_CONTINUE_V2;
    });
    CHECK_V2(result.status == BUDDY_STATUS_OK_V2 && nestedEvents == 0);
    CHECK_V2(events == (stream ? "CF" : "F"));
    CHECK_V2(service.invoke(status).status == BUDDY_STATUS_OK_V2);
  }
}

void nestedServices(const char *path) {
  ModelServiceV2 first(1), second(1);
  first.reload(path, payload(R"({"status_only":true})")); // One slot.
  second.reload(path, payload());                         // Two slots.
  auto empty = payload();
  auto status = request(empty, "buddy.status@1");
  auto nested = status;
  nested.requestId = 2;
  uint32_t busy = BUDDY_STATUS_OK_V2, spare = BUDDY_STATUS_NOT_READY_V2;
  auto result = first.invoke(status, [&](const BuddyEventV2 &) {
    auto other = second.invoke(status, [&](const BuddyEventV2 &) {
      // The first service is still on the stack. The second can admit
      // another call immediately without bypassing a waiter.
      busy = first.invoke(nested).status;
      spare = second.invoke(nested).status;
      return BUDDY_EMIT_CONTINUE_V2;
    });
    CHECK_V2(other.status == BUDDY_STATUS_OK_V2);
    return BUDDY_EMIT_CONTINUE_V2;
  });
  CHECK_V2(result.status == BUDDY_STATUS_OK_V2);
  CHECK_V2(busy == BUDDY_STATUS_RESOURCE_EXHAUSTED_V2);
  CHECK_V2(spare == BUDDY_STATUS_OK_V2);
}

void reentrantProbe(const char *path) {
  ModelServiceV2 service(2);
  service.reload(path, payload(R"({"status_only":true})"));
  auto empty = payload();
  auto status = request(empty, "buddy.status@1");
  std::promise<void> entered, release;
  auto gate = release.get_future();
  auto active = std::async(std::launch::async, [&] {
    return service.invoke(status, [&](const BuddyEventV2 &) {
      entered.set_value();
      gate.wait();
      return BUDDY_EMIT_CONTINUE_V2;
    });
  });
  entered.get_future().wait();

  // Free the slot while the waiting call holds the first ticket. Its
  // nested call must neither jump the queue nor wait behind that ticket.
  uint32_t nested = BUDDY_STATUS_OK_V2;
  auto probe = [&] {
    release.set_value();
    active.wait();
    nested = service.invoke(status).status;
    return 1u;
  };
  auto waiting = status;
  waiting.requestId = 2;
  waiting.cancellationUserData = &probe;
  waiting.isCancelled = [](void *data) -> uint32_t {
    return (*static_cast<decltype(probe) *>(data))();
  };
  auto result = service.invoke(waiting);
  CHECK_V2(active.get().status == BUDDY_STATUS_OK_V2);
  CHECK_V2(result.status == BUDDY_STATUS_CANCELLED_V2);
  CHECK_V2(nested == BUDDY_STATUS_RESOURCE_EXHAUSTED_V2);
  CHECK_V2(service.invoke(status).status == BUDDY_STATUS_OK_V2);
}

void reentrantWorkerProbe(const char *path) {
  ModelServiceV2 service(1);
  service.reload(path, payload());
  auto body = payload(
      R"({"prompt":"worker","stream":true,"generation":{"max_new_tokens":1}})");
  auto empty = payload();
  auto status = request(empty, "buddy.status@1");
  status.requestId = 2;
  auto caller = std::this_thread::get_id();
  for (bool timed : {true, false}) {
    std::optional<uint32_t> nested;
    auto probe = [&] {
      // Reenter on the worker's first poll, before it emits the CHUNK.
      if (std::this_thread::get_id() != caller && !nested) {
        auto query = status;
        if (timed)
          query.deadlineUnixNs =
              duration_cast<nanoseconds>(
                  system_clock::now().time_since_epoch() + milliseconds(150))
                  .count();
        nested = service.invoke(query).status;
      }
      return 0u;
    };
    auto input = request(body);
    input.isCancelled = [](void *data) -> uint32_t {
      return (*static_cast<decltype(probe) *>(data))();
    };
    input.cancellationUserData = &probe;
    CHECK_V2(service.invoke(input).status == BUDDY_STATUS_OK_V2);
    CHECK_V2(nested == BUDDY_STATUS_RESOURCE_EXHAUSTED_V2);
    CHECK_V2(service.invoke(status).status == BUDDY_STATUS_OK_V2);
  }

  // A real cancellation on the worker must still stop event delivery.
  auto input = request(body);
  input.isCancelled = [](void *data) -> uint32_t {
    return std::this_thread::get_id() != *static_cast<std::thread::id *>(data);
  };
  input.cancellationUserData = &caller;
  int events = 0;
  auto result = service.invoke(input, [&](const BuddyEventV2 &) {
    ++events;
    return BUDDY_EMIT_CONTINUE_V2;
  });
  CHECK_V2(result.status == BUDDY_STATUS_CANCELLED_V2 && events == 0);

  // The optional callback is absent unless the context field is covered too.
  input.structSize = BUDDY_V2_FIELD_END(BuddyRequestV2, isCancelled);
  CHECK_V2(service.invoke(input).status == BUDDY_STATUS_OK_V2);
}

void concurrent(const char *path, const char *log) {
  setenv("BUDDY_TEST_TRACE", log, 1);
  setenv("BUDDY_TEST_FAULT", "trace-exit", 1);
  setenv(
      "BUDDY_TEST_DESCRIPTION",
      R"({"max_concurrency":2,"operations":{"buddy.completion@1":{"input":["text"]}}})",
      1);
  std::ofstream{log};
  auto trace = [&] {
    std::string events;
    std::ifstream(log) >> events;
    return events;
  };
  ModelServiceV2 service(1);
  service.reload(path, payload());
  auto body = payload(R"({"prompt":"x"})");
  std::promise<void> bothEntered, release;
  auto gate = release.get_future().share();
  std::atomic<int> callbacks{0};
  auto block = [&](uint64_t id) {
    auto input = request(body);
    input.requestId = id;
    return service
        .invoke(input,
                [&](const BuddyEventV2 &) {
                  if (++callbacks == 2)
                    bothEntered.set_value();
                  gate.wait();
                  return BUDDY_EMIT_CONTINUE_V2;
                })
        .status;
  };
  auto first = std::async(std::launch::async, block, 1);
  auto second = std::async(std::launch::async, block, 2);
  bothEntered.get_future().get();
  CHECK_V2(trace() == "ODII");
  std::cout << "open -> describe -> two plugin callbacks entered" << std::endl;
  auto wait = [&](Probe &probe, uint64_t deadline) {
    auto input = request(body);
    input.requestId = 3;
    input.deadlineUnixNs = deadline;
    input.isCancelled = Probe::poll;
    input.cancellationUserData = &probe;
    return service.invoke(input).status;
  };
  Probe cancelled;
  auto cancel = std::async(std::launch::async, wait, std::ref(cancelled), 0);
  cancelled.queued.get_future().get();
  cancelled.cancel = true;
  CHECK_V2(cancel.get() == BUDDY_STATUS_CANCELLED_V2);
  Probe timed;
  auto deadline = duration_cast<nanoseconds>(
                      system_clock::now().time_since_epoch() + milliseconds(25))
                      .count();
  CHECK_V2(wait(timed, deadline) == BUDDY_STATUS_DEADLINE_EXCEEDED_V2 &&
           timed.seen);
  CHECK_V2(trace() == "ODII");

  Probe third;
  auto waiting = std::async(std::launch::async, wait, std::ref(third), 0);
  third.queued.get_future().get();
  auto fourth = request(body);
  fourth.requestId = 4;
  CHECK_V2(service.invoke(fourth).status == BUDDY_STATUS_RESOURCE_EXHAUSTED_V2);
  std::cout << "third queued -> fourth rejected" << std::endl;
  auto draining = std::async(std::launch::async, [&] { service.unload(); });
  CHECK_V2(waiting.get() == BUDDY_STATUS_CANCELLED_V2);
  CHECK_V2(service.description().empty() && trace() == "ODII");
  CHECK_V2(service.invoke(fourth).status == BUDDY_STATUS_NOT_READY_V2);
  std::cout << "third cancelled -> no new admissions, still open" << std::endl;
  release.set_value();
  CHECK_V2(first.get() == BUDDY_STATUS_OK_V2 &&
           second.get() == BUDDY_STATUS_OK_V2);
  draining.get();
  CHECK_V2(trace() == "ODIIRRC");
  std::cout << "two callbacks returned -> close: " << trace() << std::endl;
  unsetenv("BUDDY_TEST_TRACE");
  unsetenv("BUDDY_TEST_FAULT");
  unsetenv("BUDDY_TEST_DESCRIPTION");
}

void reload(const char *path, const char *other) {
  ModelServiceV2 service(0);
  auto body = payload(R"({"prompt":"x"})");
  for (bool conflict : {false, true}) {
    service.reload(path, payload());
    CHECK_V2(!service.description().empty());
    CHECK_V2(service.invoke(request(body)).status == BUDDY_STATUS_OK_V2);
    if (conflict)
      setenv(
          "BUDDY_TEST_DESCRIPTION",
          R"({"operations":{"buddy.completion@1":{"input":["text"],"parameters":{"max_new_tokens":{"maximum":-2}}}}})",
          1);
    else
      setenv("BUDDY_TEST_FAULT", "open", 1);
    bool failed = false;
    try {
      service.reload(path, payload());
    } catch (const std::runtime_error &e) {
      failed = true;
      CHECK_V2(std::string(e.what()).find(conflict ? "max_new_tokens"
                                                   : "open failed") !=
               std::string::npos);
    }
    CHECK_V2(failed && service.description().empty());
    CHECK_V2(service.invoke(request(body)).status == BUDDY_STATUS_NOT_READY_V2);
    unsetenv("BUDDY_TEST_FAULT");
    unsetenv("BUDDY_TEST_DESCRIPTION");
  }
  service.reload(other, payload(R"({"status_only":true})"));
  CHECK_V2(service.description().find("buddy.completion@1") ==
           std::string::npos);
  CHECK_V2(service.invoke(request(body)).status ==
           BUDDY_STATUS_NOT_SUPPORTED_V2);
  CHECK_V2(service.invoke(request(payload(), "buddy.status@1")).status ==
           BUDDY_STATUS_OK_V2);
}
} // namespace

int main(int argc, char **argv) {
  CHECK_V2(argc == 5);
  reentrantEvents(argv[4]);
  nestedServices(argv[2]);
  reentrantProbe(argv[2]);
  reentrantWorkerProbe(argv[4]);
  concurrent(argv[1], argv[3]);
  reload(argv[1], argv[2]);
}

//===- ServerModelV2.h - A loaded V2 instance ----------------------------===//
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

#ifndef BUDDY_SERVER_SERVERMODELV2_H
#define BUDDY_SERVER_SERVERMODELV2_H

#include "ServerModelLibrary.h"
#include "buddy/runtime/core/ServerModelABIV2.h"
#include "buddy/runtime/server/Capabilities.h"
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace buddy::server {

// Listeners borrow events only during this callback. FINAL is provisional
// until invoke returns successfully.
using EventListener = std::function<uint32_t(const BuddyEventV2 &)>;

struct InvocationResult {
  uint32_t status;
  std::string detail{};
  std::string metadata{};
  std::vector<std::vector<uint8_t>> buffers{};
};

class ServerModelV2 {
public:
  ServerModelV2(const std::string &path, const BuddyPayloadV2 &config);
  const std::string &description() const { return snapshot; }
  uint32_t maxConcurrency() const { return capabilities->maxConcurrency(); }
  InvocationResult invoke(const BuddyRequestV2 &request,
                          const EventListener &listener = {}) const;

private:
  friend class ModelServiceV2;
  // The loader grants slots without waiting. Only the server queues callers.
  mutable std::atomic<uint32_t> active{0};
  bool tryAcquire() const;
  InvocationResult invokeAcquired(const BuddyRequestV2 &request,
                                  const EventListener &listener) const;

  // Reverse destruction order keeps the close function mapped during cleanup,
  // including when construction fails after open.
  ServerModelLibrary library;
  const BuddyServerModelDescriptorV2 *descriptor;
  std::unique_ptr<BuddyModelV2, void (*)(BuddyModelV2 *)> model;
  std::string snapshot;
  std::unique_ptr<const runtime::v2::Capabilities> capabilities;
  InvocationResult dispatch(const BuddyRequestV2 &request, bool streaming,
                            const EventListener &listener) const;
};

} // namespace buddy::server
#endif

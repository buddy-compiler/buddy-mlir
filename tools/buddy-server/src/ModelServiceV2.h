//===- ModelServiceV2.h - Bounded admission and instance lifetime --------===//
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

#ifndef BUDDY_SERVER_MODELSERVICEV2_H
#define BUDDY_SERVER_MODELSERVICEV2_H

#include "ServerModelV2.h"
#include <condition_variable>
#include <list>
#include <mutex>

namespace buddy::server {

// Transport-independent server scheduling. The caller owns its request and
// callbacks until invoke returns, including time spent waiting for admission.
class ModelServiceV2 {
public:
  explicit ModelServiceV2(size_t queueCapacity) : capacity(queueCapacity) {}
  ~ModelServiceV2();
  void reload(const std::string &path, const BuddyPayloadV2 &config);
  void unload();
  std::string description() const;
  // A synchronous call back into this service may take a free slot, but
  // returns RESOURCE_EXHAUSTED if admission would require waiting.
  InvocationResult invoke(const BuddyRequestV2 &request,
                          const EventListener &listener = {});

private:
  void drain();
  uint32_t acquire(const BuddyRequestV2 &request,
                   std::unique_lock<std::mutex> &lock, bool canWait);

  const size_t capacity;
  std::mutex lifecycle;
  mutable std::mutex mutex;
  std::condition_variable changed;
  std::unique_ptr<ServerModelV2> instance;
  bool closing = false;
  std::list<const BuddyRequestV2 *> queue;
};

} // namespace buddy::server
#endif

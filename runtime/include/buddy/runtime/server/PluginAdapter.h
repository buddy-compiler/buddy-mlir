//===- PluginAdapter.h - Optional C++ dispatch for V2 plugins ------------===//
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

#ifndef BUDDY_RUNTIME_SERVER_PLUGINADAPTER_H
#define BUDDY_RUNTIME_SERVER_PLUGINADAPTER_H

#include "buddy/runtime/server/Capabilities.h"
#include <functional>

namespace buddy::runtime::v2 {

// Valid only during the handler. Return an owned JSON object for the FINAL.
struct Call {
  Call(const Call &) = delete;
  Call &operator=(const Call &) = delete;
  const json::Object &body;
  const BuddyPayloadV2 &payload;
  // Poll between long steps. Cancellation and callback errors interrupt the
  // handler by exception and stay terminal even if the handler catches them.
  void check();
  void delta(StringRef text, int tokenId = -1);

private:
  friend struct ::BuddyModelV2;
  Call(const json::Object &body, const BuddyRequestV2 &request,
       BuddyEmitFnV2 emit, void *data)
      : body(body), payload(*request.payload), request(request), emit(emit),
        data(data) {}
  void send(uint32_t kind, const std::string &json);
  const BuddyRequestV2 &request;
  BuddyEmitFnV2 emit;
  void *data;
  uint32_t stopped = BUDDY_STATUS_OK_V2;
};

class Registry {
public:
  using Handler = std::function<json::Object(Call &)>;
  void add(StringRef name, json::Object declaration, Handler handler);
  void setMaxConcurrency(uint32_t limit);

private:
  friend struct ::BuddyModelV2;
  struct Entry {
    json::Object declaration;
    Handler handler;
  };
  std::map<std::string, Entry> entries;
  uint32_t concurrency = 1;
};

// Register only operations available for this artifact. Capture resources in
// handlers by value. Configuration views expire when open returns.
using Configure = void (*)(Registry &, const json::Object &,
                           const BuddyPayloadV2 &);

namespace adapter {
uint32_t open(Configure configure, const BuddyPayloadV2 *config,
              BuddyModelV2 **out, BuddyErrorV2 *error) noexcept;
uint32_t invoke(BuddyModelV2 *model, const BuddyRequestV2 *request,
                BuddyEmitFnV2 emit, void *data, BuddyErrorV2 *error) noexcept;
void close(BuddyModelV2 *model) noexcept;
} // namespace adapter

template <Configure configure>
const BuddyServerModelDescriptorV2 *descriptor() noexcept {
  static const BuddyServerModelDescriptorV2 instance{
      sizeof(instance), BUDDY_SERVER_MODEL_ABI_VERSION_V2,
      [](const BuddyPayloadV2 *config, BuddyModelV2 **out,
         BuddyErrorV2 *error) noexcept {
        return adapter::open(configure, config, out, error);
      },
      adapter::invoke, adapter::close};
  return &instance;
}
} // namespace buddy::runtime::v2
#endif

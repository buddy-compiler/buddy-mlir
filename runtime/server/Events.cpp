//===- Events.cpp - Deliver synchronous plugin events --------------------===//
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

namespace buddy::runtime::v2 {
void Call::check() {
  if (!stopped)
    stopped = interruption(request);
  if (stopped)
    throw Error(stopped, "invocation interrupted");
}

void Call::send(uint32_t kind, const std::string &json) {
  check();
  BuddyPayloadV2 payload{
      sizeof(payload), {json.data(), json.size()}, nullptr, 0};
  BuddyEventV2 event{sizeof(event), kind, request.requestId, &payload};
  auto result = emit(data, &event);
  if (result != BUDDY_EMIT_CONTINUE_V2) {
    stopped = result == BUDDY_EMIT_CANCEL_V2 ? BUDDY_STATUS_CANCELLED_V2
                                             : BUDDY_STATUS_INTERNAL_ERROR_V2;
    throw Error(stopped, "event rejected");
  }
  check();
}

void Call::delta(StringRef text, int tokenId) {
  check();
  if (!flag(body, "stream"))
    return;
  json::Object chunk{{"delta", text}};
  if (tokenId >= 0)
    chunk["token_id"] = tokenId;
  send(BUDDY_EVENT_CHUNK_V2, serialize(std::move(chunk)));
}
} // namespace buddy::runtime::v2

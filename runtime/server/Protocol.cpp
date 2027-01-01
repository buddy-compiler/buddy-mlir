//===- Protocol.cpp - Validate borrowed views before JSON access ---------===//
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

namespace buddy::runtime::v2 {
namespace {
template <typename T> void checkArray(const T *data, uint64_t count) {
  require((data || !count) && count <= PTRDIFF_MAX / sizeof(T),
          "invalid array or byte count");
}

StringRef text(BuddyStringV2 view) {
  checkArray(view.data, view.size);
  return {view.data, static_cast<size_t>(view.size)};
}
} // namespace

uint32_t interruption(const BuddyRequestV2 &request) noexcept {
  if (request.structSize < BUDDY_V2_FIELD_END(BuddyRequestV2, payload))
    return BUDDY_STATUS_INVALID_ARGUMENT_V2;
  if (request.structSize >=
          BUDDY_V2_FIELD_END(BuddyRequestV2, cancellationUserData) &&
      request.isCancelled && request.isCancelled(request.cancellationUserData))
    return BUDDY_STATUS_CANCELLED_V2;
  if (request.deadlineUnixNs) {
    using namespace std::chrono;
    auto now =
        duration_cast<nanoseconds>(system_clock::now().time_since_epoch())
            .count();
    if (now >= 0 && static_cast<uint64_t>(now) >= request.deadlineUnixNs)
      return BUDDY_STATUS_DEADLINE_EXCEEDED_V2;
  }
  return BUDDY_STATUS_OK_V2;
}

StringRef operation(const BuddyRequestV2 *request) {
  require(request && request->structSize >=
                         BUDDY_V2_FIELD_END(BuddyRequestV2, payload),
          "short V2 request");
  auto name = text(request->operation);
  require(!name.empty() && json::isUTF8(name), "invalid operation");
  return name;
}

json::Object metadata(const BuddyPayloadV2 *payload, const Rules *extensions) {
  require(payload && payload->structSize >=
                         BUDDY_V2_FIELD_END(BuddyPayloadV2, bufferCount),
          "short V2 payload");
  checkArray(payload->buffers, payload->bufferCount);
  for (uint64_t i = 0; i < payload->bufferCount; ++i)
    checkArray(payload->buffers[i].data, payload->buffers[i].size);
  return parseObject(text(payload->metadata), extensions);
}

void validateOutput(StringRef name, uint32_t kind, const json::Object &body) {
  if (name != completion && name != chat)
    return;
  auto count = [](const json::Object &object, StringRef key) {
    auto *value = object.get(key);
    require(value && value->getAsUINT64(), "invalid " + key.str());
    return *value->getAsUINT64();
  };
  if (kind == BUDDY_EVENT_CHUNK_V2) {
    require(body.getString("delta").has_value(), "missing delta");
    if (body.get("token_id"))
      count(body, "token_id");
    return;
  }
  auto reason = body.getString("finish_reason");
  require(body.getString("content") && reason && !reason->empty(),
          "missing completion result");
  auto &usage = options(body, "usage");
  uint64_t prompt = count(usage, "prompt_tokens");
  uint64_t generated = count(usage, "completion_tokens");
  require(prompt <= UINT64_MAX - generated &&
              count(usage, "total_tokens") == prompt + generated,
          "inconsistent token usage");
}

const json::Object &options(const json::Object &parent, StringRef key) {
  static const json::Object empty;
  if (!parent.get(key))
    return empty;
  auto *object = parent.getObject(key);
  require(object, key.str() + " must be an object");
  return *object;
}

bool flag(const json::Object &object, StringRef key) {
  if (!object.get(key))
    return false;
  auto value = object.getBoolean(key);
  require(value.has_value(), key.str() + " must be boolean");
  return *value;
}
} // namespace buddy::runtime::v2

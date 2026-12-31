//===- Chat.cpp - Check ordered multimodal messages without flattening ---===//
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

namespace buddy::runtime::v2 {

BuddyBytesV2 checkedBuffer(const BuddyPayloadV2 &payload, uint64_t index,
                           llvm::ArrayRef<uint64_t> shape,
                           uint64_t elementBytes) {
  require(payload.structSize >=
                  BUDDY_V2_FIELD_END(BuddyPayloadV2, bufferCount) &&
              payload.buffers &&
              payload.bufferCount <= PTRDIFF_MAX / sizeof(BuddyBytesV2) &&
              index < payload.bufferCount,
          "buffer index out of range");
  const auto bytes = payload.buffers[index];
  require((bytes.data || !bytes.size) && bytes.size <= PTRDIFF_MAX,
          "invalid buffer");
  if (!shape.empty()) {
    require(elementBytes > 0, "invalid element size");
    uint64_t size = elementBytes;
    for (auto dimension : shape) {
      require(!dimension || size <= UINT64_MAX / dimension,
              "buffer shape overflow");
      size *= dimension;
    }
    require(size == bytes.size, "buffer shape mismatch");
  }
  return bytes;
}

void validateMessages(const json::Object &body, const BuddyPayloadV2 &payload,
                      bool text, bool images) {
  auto *messages = body.getArray("messages");
  require(messages, "expected messages array");
  for (const auto &value : *messages) {
    auto *message = value.getAsObject();
    require(message && message->getString("role") &&
                !message->getString("role")->empty() &&
                message->getArray("content"),
            "invalid message");
    support(message->size() == 2, "unsupported message field");
    for (const auto &item : *message->getArray("content")) {
      auto *block = item.getAsObject();
      require(block && block->getString("type"), "invalid content block");
      auto type = *block->getString("type");
      if (type == "text") {
        support(text, "text input unavailable");
        require(block->getString("text").has_value(), "expected text");
        support(block->size() == 2, "unsupported text field");
      } else if (type == "image") {
        support(images, "image input unavailable");
        auto *ref = block->get("buffer");
        require(ref && ref->getAsUINT64(), "invalid image reference");
        auto bytes = checkedBuffer(payload, *ref->getAsUINT64());
        require(bytes.size != 0, "empty image");
        bool mime = block->get("mime_type");
        require(!mime || block->getString("mime_type"), "invalid MIME type");
        support(block->size() == (mime ? 3u : 2u), "unsupported image field");
      } else
        support(false, "unsupported content type");
    }
  }
}
} // namespace buddy::runtime::v2

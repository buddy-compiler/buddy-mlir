//===- FrozenV1Plugin.cpp - Plugin built against the original V1 ABI ---===//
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

#include "FrozenServerModelABI.h"
#include <string>

namespace {
void *create(const BuddyServerCreateArgsV1 *, BuddyServerErrorV1 *) {
  return new int(0);
}
BuddyServerStatusCodeV1 load(void *, const BuddyServerLoadArgsV1 *,
                             BuddyServerErrorV1 *) {
  return BUDDY_SERVER_STATUS_OK;
}
BuddyServerStatusCodeV1 status(void *, BuddyServerStatusV1 *result,
                               BuddyServerErrorV1 *) {
  result->state = BUDDY_SERVER_MODEL_READY;
  return BUDDY_SERVER_STATUS_OK;
}
BuddyServerStatusCodeV1 invoke(void *, const BuddyServerCallV1 *call,
                               BuddyServerEmitFnV1 emit, void *data,
                               BuddyServerErrorV1 *) {
  const auto &request = *call->request;
  const auto &sampling = request.operation == BUDDY_SERVER_OPERATION_COMPLETION
                             ? request.completion.sampling
                             : request.chat.sampling;
  std::string content =
      std::to_string(sampling.maxTokens) + ":" + std::to_string(sampling.seed);
  BuddyServerEventV1 event{};
  event.structSize = sizeof(event);
  event.kind = BUDDY_SERVER_EVENT_FINAL;
  event.operation = request.operation;
  event.completion.content = {content.data(), content.size()};
  return emit(data, &event) == BUDDY_SERVER_EMIT_CONTINUE
             ? BUDDY_SERVER_STATUS_OK
             : BUDDY_SERVER_STATUS_CANCELLED;
}
void destroy(void *object) { delete static_cast<int *>(object); }
} // namespace
extern "C" const BuddyServerModelDescriptorV1 *
buddy_server_model_descriptor_v1() {
  static const BuddyServerModelOpsV1 ops = {sizeof(ops), 1,      create, load,
                                            status,      invoke, destroy};
  static const BuddyServerModelDescriptorV1 descriptor = {
      sizeof(descriptor),
      1,
      BUDDY_SERVER_SERVICE_RESIDENT,
      (1ull << BUDDY_SERVER_OPERATION_COMPLETION) |
          (1ull << BUDDY_SERVER_OPERATION_CHAT),
      0,
      BUDDY_SERVER_MODALITY_TEXT,
      BUDDY_SERVER_RESULT_TEXT,
      1,
      "old_v1",
      &ops,
      0};
  return &descriptor;
}

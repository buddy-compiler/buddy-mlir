//===- Standalone.c - Independent C-only plugin and fault injection ------===//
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

#include "buddy/runtime/core/ServerModelABIV2.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct BuddyModelV2 {
  int described;
};

static int fault(const char *name) {
  const char *mode = getenv("BUDDY_TEST_FAULT");
  return mode && !strcmp(mode, name);
}

static void trace(char action) {
  const char *path = getenv("BUDDY_TEST_TRACE");
  if (!path)
    return;
  FILE *file = fopen(path, "a");
  if (!file)
    abort();
  fputc(action, file);
  fclose(file);
}

static uint32_t start(const BuddyPayloadV2 *config, BuddyModelV2 **out,
                      BuddyErrorV2 *error) {
  trace('O');
  if (!out)
    return BUDDY_STATUS_INVALID_ARGUMENT_V2;
  *out = NULL;
  if (!config ||
      config->structSize < BUDDY_V2_FIELD_END(BuddyPayloadV2, bufferCount) ||
      !config->metadata.data || config->metadata.size != 2 ||
      memcmp(config->metadata.data, "{}", 2))
    return BUDDY_STATUS_INVALID_ARGUMENT_V2;
  if (fault("open"))
    return BUDDY_STATUS_MODEL_ERROR_V2;
  if (fault("handle"))
    return BUDDY_STATUS_OK_V2;
  *out = calloc(1, sizeof(BuddyModelV2));
  return *out ? BUDDY_STATUS_OK_V2 : BUDDY_STATUS_RESOURCE_EXHAUSTED_V2;
}

static int matches(BuddyStringV2 view, const char *name) {
  return view.data && view.size == strlen(name) &&
         !memcmp(view.data, name, view.size);
}

static uint32_t interrupted(const BuddyRequestV2 *request) {
  if (request->structSize >=
          BUDDY_V2_FIELD_END(BuddyRequestV2, cancellationUserData) &&
      request->isCancelled &&
      request->isCancelled(request->cancellationUserData))
    return BUDDY_STATUS_CANCELLED_V2;
  if (request->deadlineUnixNs) {
    struct timespec now;
    if (!timespec_get(&now, TIME_UTC))
      return BUDDY_STATUS_INTERNAL_ERROR_V2;
    if ((uint64_t)now.tv_sec * UINT64_C(1000000000) + now.tv_nsec >=
        request->deadlineUnixNs)
      return BUDDY_STATUS_DEADLINE_EXCEEDED_V2;
  }
  return BUDDY_STATUS_OK_V2;
}

static uint32_t call(BuddyModelV2 *model, const BuddyRequestV2 *request,
                     BuddyEmitFnV2 emit, void *data, BuddyErrorV2 *error) {
  if (!model || !request ||
      request->structSize < BUDDY_V2_FIELD_END(BuddyRequestV2, payload) ||
      !request->payload ||
      request->payload->structSize <
          BUDDY_V2_FIELD_END(BuddyPayloadV2, bufferCount) ||
      !emit)
    return BUDDY_STATUS_INVALID_ARGUMENT_V2;
  uint32_t status = interrupted(request);
  if (status)
    return status;
  const char *json;
  if (matches(request->operation, "buddy.describe@1")) {
    trace('D');
    if (fault("describe") || model->described++ || request->requestId != 0 ||
        !matches(request->payload->metadata, "{}"))
      return BUDDY_STATUS_MODEL_ERROR_V2;
    if (fault("no-final"))
      return BUDDY_STATUS_OK_V2;
    json = "{\"operations\":{\"buddy.completion@1\":{\"input\":[\"text\"],"
           "\"parameters\":{}}}}";
    if (getenv("BUDDY_TEST_DESCRIPTION"))
      json = getenv("BUDDY_TEST_DESCRIPTION");
  } else if (matches(request->operation, "buddy.completion@1")) {
    trace('I');
    if (!model->described || !request->requestId)
      return BUDDY_STATUS_NOT_READY_V2;
    json = "{\"content\":\"C\",\"finish_reason\":\"length\",\"usage\":{"
           "\"prompt_tokens\":1,\"completion_tokens\":1,\"total_tokens\":2}}";
  } else
    return BUDDY_STATUS_NOT_SUPPORTED_V2;
  BuddyPayloadV2 payload = {sizeof(payload), {json, strlen(json)}, NULL, 0};
  BuddyEventV2 event = {sizeof(event), BUDDY_EVENT_FINAL_V2, request->requestId,
                        &payload};
  if (request->requestId) {
    if (fault("missing-final"))
      return BUDDY_STATUS_OK_V2;
    if (fault("wrong-id"))
      ++event.requestId;
    if (fault("short-event"))
      event.structSize = 1;
    if (fault("short-payload"))
      payload.structSize = 1;
    if (fault("bad-json"))
      payload.metadata = (BuddyStringV2){"[", 1};
    if (fault("bad-usage")) {
      const char *invalid =
          "{\"content\":\"x\",\"finish_reason\":\"stop\",\"usage\":{\"prompt_"
          "tokens\":2,\"completion_tokens\":1,\"total_tokens\":1}}";
      payload.metadata = (BuddyStringV2){invalid, strlen(invalid)};
    }
    if (fault("chunk"))
      event.kind = BUDDY_EVENT_CHUNK_V2;
    if (fault("binary")) {
      uint8_t bytes[] = {1, 2, 3};
      BuddyBytesV2 buffer = {bytes, 3};
      payload.buffers = &buffer;
      payload.bufferCount = 1;
      uint32_t response = emit(data, &event);
      memset(bytes, 0, sizeof(bytes));
      return response == BUDDY_EMIT_CONTINUE_V2
                 ? BUDDY_STATUS_OK_V2
                 : BUDDY_STATUS_INTERNAL_ERROR_V2;
    }
  }
  uint32_t result = emit(data, &event);
  if (request->requestId && fault("trace-exit"))
    trace('R');
  if (request->requestId && fault("duplicate")) {
    emit(data, &event);
    return BUDDY_STATUS_OK_V2;
  }
  if (request->requestId && fault("after-final")) {
    event.kind = BUDDY_EVENT_CHUNK_V2;
    emit(data, &event);
    return BUDDY_STATUS_OK_V2;
  }
  if (request->requestId && fault("late-error"))
    return BUDDY_STATUS_MODEL_ERROR_V2;
  if (result == BUDDY_EMIT_CANCEL_V2)
    return BUDDY_STATUS_CANCELLED_V2;
  return result == BUDDY_EMIT_CONTINUE_V2 ? BUDDY_STATUS_OK_V2
                                          : BUDDY_STATUS_INTERNAL_ERROR_V2;
}

static void finish(BuddyModelV2 *model) {
  trace('C');
  free(model);
}

const BuddyServerModelDescriptorV2 *buddy_server_model_descriptor_v2(void) {
  static const BuddyServerModelDescriptorV2 good = {sizeof(good), 2, start,
                                                    call, finish};
  static const struct {
    BuddyServerModelDescriptorV2 descriptor;
    uint64_t optional;
  } future = {{sizeof(future), 2, start, call, finish}, 0};
  if (fault("extended"))
    return &future.descriptor;
  static BuddyServerModelDescriptorV2 bad;
  if (fault("null"))
    return NULL;
  bad = good;
  if (fault("short"))
    bad.structSize =
        BUDDY_V2_FIELD_END(BuddyServerModelDescriptorV2, close) - 1;
  else if (fault("version"))
    bad.abiVersion = 1;
  else if (fault("no-open"))
    bad.open = NULL;
  else if (fault("no-invoke"))
    bad.invoke = NULL;
  else if (fault("no-close"))
    bad.close = NULL;
  else
    return &good;
  return &bad;
}

//===- ServerModelABIV2.h - Synchronous server plugin C ABI --------------===//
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

#ifndef BUDDY_RUNTIME_CORE_SERVERMODELABIV2_H
#define BUDDY_RUNTIME_CORE_SERVERMODELABIV2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BUDDY_SERVER_MODEL_ABI_VERSION_V2 2u
#define BUDDY_SERVER_MODEL_DESCRIPTOR_SYMBOL_V2                                \
  "buddy_server_model_descriptor_v2"

#define BUDDY_STATUS_OK_V2 0u
#define BUDDY_STATUS_INVALID_ARGUMENT_V2 1u
#define BUDDY_STATUS_NOT_SUPPORTED_V2 2u
#define BUDDY_STATUS_NOT_READY_V2 3u
#define BUDDY_STATUS_RESOURCE_EXHAUSTED_V2 4u
#define BUDDY_STATUS_CANCELLED_V2 5u
#define BUDDY_STATUS_DEADLINE_EXCEEDED_V2 6u
#define BUDDY_STATUS_MODEL_ERROR_V2 7u
#define BUDDY_STATUS_INTERNAL_ERROR_V2 8u

// Only these two views have fixed size and array stride. Sizes count bytes,
// strings are UTF-8 without a required terminator. Null requires zero length.
typedef struct BuddyStringV2 {
  const char *data;
  uint64_t size;
} BuddyStringV2;

typedef struct BuddyBytesV2 {
  const uint8_t *data;
  uint64_t size;
} BuddyBytesV2;

// Other records are append-only, passed by pointer. Check the required prefix
// and each optional tail before reading. Never require sizeof(local record).
#define BUDDY_V2_FIELD_END(type, field)                                        \
  (offsetof(type, field) + sizeof(((type *)0)->field))

typedef struct BuddyPayloadV2 {
  uint32_t structSize;
  BuddyStringV2 metadata;
  const BuddyBytesV2 *buffers;
  uint64_t bufferCount;
} BuddyPayloadV2;

// Callbacks must not throw. A nonzero cancellation result is terminal.
typedef uint32_t (*BuddyIsCancelledFnV2)(void *userData);

// The host lends this request and all reachable data until invoke returns.
// A zero deadline means no deadline. The cancellation pair is an optional tail.
typedef struct BuddyRequestV2 {
  uint32_t structSize;
  uint64_t requestId;
  uint64_t deadlineUnixNs;
  BuddyStringV2 operation;
  const BuddyPayloadV2 *payload;
  BuddyIsCancelledFnV2 isCancelled;
  void *cancellationUserData;
} BuddyRequestV2;

#define BUDDY_EVENT_CHUNK_V2 1u
#define BUDDY_EVENT_FINAL_V2 2u

// The plugin lends the event and its payload only until emit returns.
typedef struct BuddyEventV2 {
  uint32_t structSize;
  uint32_t kind;
  uint64_t requestId;
  const BuddyPayloadV2 *payload;
} BuddyEventV2;

#define BUDDY_EMIT_CONTINUE_V2 0u
#define BUDDY_EMIT_CANCEL_V2 1u
#define BUDDY_EMIT_ERROR_V2 2u
typedef uint32_t (*BuddyEmitFnV2)(void *userData, const BuddyEventV2 *event);

// Optional host storage for a complete JSON error. Set size to zero if it
// does not fit. A missing detail never changes the returned status.
typedef struct BuddyErrorV2 {
  uint32_t structSize;
  char *data;
  uint64_t capacity;
  uint64_t size;
} BuddyErrorV2;

typedef struct BuddyModelV2 BuddyModelV2;

// No exceptions or ownership transfers across this boundary.
typedef struct BuddyServerModelDescriptorV2 {
  uint32_t structSize;
  uint32_t abiVersion;
  // Borrow config until return. On failure clean up and leave *outModel null.
  uint32_t (*open)(const BuddyPayloadV2 *config, BuddyModelV2 **outModel,
                   BuddyErrorV2 *error);
  // Ordered synchronous callbacks only. Stop on cancel/error. Success requires
  // exactly one accepted FINAL for this request ID followed by OK.
  uint32_t (*invoke)(BuddyModelV2 *model, const BuddyRequestV2 *request,
                     BuddyEmitFnV2 emit, void *userData, BuddyErrorV2 *error);
  // Called once after all invocations and callbacks finish, before unload.
  void (*close)(BuddyModelV2 *model);
} BuddyServerModelDescriptorV2;

typedef const BuddyServerModelDescriptorV2 *(*BuddyServerModelDescriptorFnV2)(
    void);
// The returned descriptor is immutable until library unload.
const BuddyServerModelDescriptorV2 *buddy_server_model_descriptor_v2(void);

#ifdef __cplusplus
}
#endif
#endif

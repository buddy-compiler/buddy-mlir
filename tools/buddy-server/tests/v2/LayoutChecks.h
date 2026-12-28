//===- LayoutChecks.h - Published V2 prefixes in C and C++ ---------------===//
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

#ifndef BUDDY_TESTS_V2_LAYOUTCHECKS_H
#define BUDDY_TESTS_V2_LAYOUTCHECKS_H

#include "buddy/runtime/core/ServerModelABIV2.h"

#ifdef __cplusplus
#define CHECK_LAYOUT static_assert
#else
#define CHECK_LAYOUT _Static_assert
#endif

#define OFFSET(type, field, n)                                                 \
  CHECK_LAYOUT(offsetof(type, field) == (n), #type "." #field)
#define PREFIX(type, field, n)                                                 \
  CHECK_LAYOUT(BUDDY_V2_FIELD_END(type, field) == (n), #type " prefix")

OFFSET(BuddyStringV2, data, 0);
OFFSET(BuddyBytesV2, data, 0);
OFFSET(BuddyPayloadV2, structSize, 0);
OFFSET(BuddyRequestV2, structSize, 0);
OFFSET(BuddyEventV2, structSize, 0);
OFFSET(BuddyErrorV2, structSize, 0);
OFFSET(BuddyServerModelDescriptorV2, structSize, 0);
CHECK_LAYOUT(sizeof(((BuddyRequestV2 *)0)->payload) == sizeof(void *),
             "request payload");
CHECK_LAYOUT(sizeof(((BuddyEventV2 *)0)->payload) == sizeof(void *),
             "event payload");

// Linux x86-64 SysV LP64 baseline. Only the two array strides are frozen
// sizes. New optional fields may increase all the other structure sizes.
#if defined(__linux__) && defined(__x86_64__) && defined(__LP64__)
CHECK_LAYOUT(sizeof(BuddyStringV2) == 16 && sizeof(BuddyBytesV2) == 16,
             "fixed view stride");
OFFSET(BuddyStringV2, size, 8);
OFFSET(BuddyBytesV2, size, 8);
OFFSET(BuddyPayloadV2, metadata, 8);
OFFSET(BuddyPayloadV2, buffers, 24);
OFFSET(BuddyPayloadV2, bufferCount, 32);
PREFIX(BuddyPayloadV2, bufferCount, 40);
OFFSET(BuddyRequestV2, requestId, 8);
OFFSET(BuddyRequestV2, deadlineUnixNs, 16);
OFFSET(BuddyRequestV2, operation, 24);
OFFSET(BuddyRequestV2, payload, 40);
PREFIX(BuddyRequestV2, payload, 48);
OFFSET(BuddyRequestV2, isCancelled, 48);
OFFSET(BuddyRequestV2, cancellationUserData, 56);
PREFIX(BuddyRequestV2, cancellationUserData, 64);
OFFSET(BuddyEventV2, kind, 4);
OFFSET(BuddyEventV2, requestId, 8);
OFFSET(BuddyEventV2, payload, 16);
PREFIX(BuddyEventV2, payload, 24);
OFFSET(BuddyErrorV2, data, 8);
OFFSET(BuddyErrorV2, capacity, 16);
OFFSET(BuddyErrorV2, size, 24);
PREFIX(BuddyErrorV2, size, 32);
OFFSET(BuddyServerModelDescriptorV2, abiVersion, 4);
OFFSET(BuddyServerModelDescriptorV2, open, 8);
OFFSET(BuddyServerModelDescriptorV2, invoke, 16);
OFFSET(BuddyServerModelDescriptorV2, close, 24);
PREFIX(BuddyServerModelDescriptorV2, close, 32);
#endif

#undef PREFIX
#undef OFFSET
#undef CHECK_LAYOUT
#endif

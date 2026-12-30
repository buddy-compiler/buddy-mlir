//===- BuddyTrace.h - Linux userspace Chrome-Trace runtime ----------------===//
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

#ifndef BUDDY_RUNTIME_TRACE_BUDDYTRACE_H
#define BUDDY_RUNTIME_TRACE_BUDDYTRACE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void _mlir_ciface_buddyTraceCycleStartPath(int64_t id, int64_t depth,
                                           int64_t path0, int64_t path1,
                                           int64_t path2, int64_t path3);

void _mlir_ciface_buddyTraceCycleEndPath(int64_t id, int64_t depth,
                                         int64_t path0, int64_t path1,
                                         int64_t path2, int64_t path3);

#ifdef __cplusplus
}
#endif

#endif // BUDDY_RUNTIME_TRACE_BUDDYTRACE_H

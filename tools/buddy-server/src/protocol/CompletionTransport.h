//===- CompletionTransport.h - ABI completion events to HTTP/SSE ---===//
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

#ifndef BUDDY_SERVER_COMPLETIONTRANSPORT_H
#define BUDDY_SERVER_COMPLETIONTRANSPORT_H

#include "buddy/runtime/core/ServerModelABI.h"
#include "buddy/runtime/core/ServingTypes.h"

namespace buddy::server {
class ResponseWriter;
struct CompletionEmitContext {
  ResponseWriter *writer = nullptr;
  bool chat = false;
  bool serving = false;
  bool includeUsage = false;
  buddy::runtime::CompletionResult result;
  bool gotResult = false;
  bool gotSummary = false;
  bool sentRole = false;
};

BuddyServerEmitResultV1 emitCompletion(void *userData,
                                       const BuddyServerEventV1 *event);
} // namespace buddy::server
#endif

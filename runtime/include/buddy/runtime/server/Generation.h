//===- Generation.h - Bridge validated JSON to the serving controller ----===//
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

#ifndef BUDDY_RUNTIME_SERVER_GENERATION_H
#define BUDDY_RUNTIME_SERVER_GENERATION_H

#include "buddy/runtime/core/ServingTypes.h"
#include "buddy/runtime/server/Protocol.h"

namespace buddy::runtime::v2 {

// Apply only explicit options to plugin defaults after capabilities.validate().
// Include mandatory model and template stop IDs in defaults.stopTokenIds.
SamplingParams samplingParams(const json::Object &body,
                              SamplingParams defaults);
struct Call;
bool forwardChunk(Call &call, const CompletionChunk &chunk);
json::Object finalResult(const CompletionResult &result);

} // namespace buddy::runtime::v2
#endif

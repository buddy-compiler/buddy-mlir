//===- GenerationCapabilities.h - Shared generation capability checks ---===//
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
#ifndef BUDDY_RUNTIME_CORE_GENERATIONCAPABILITIES_H
#define BUDDY_RUNTIME_CORE_GENERATIONCAPABILITIES_H

#include "buddy/runtime/core/ModelError.h"
#include "buddy/runtime/core/ServingTypes.h"

namespace buddy::runtime {

inline void validateGenerationCapabilities(const SamplingParams &sampling,
                                           const GenerationCapabilities &caps,
                                           bool chat, bool hasImages) {
  if (sampling.contract != caps.contract)
    throw ModelException(ModelErrorCode::NotSupported,
                         "generation contract changed; rebuild/upgrade the "
                         "server and model package together");
  if (caps.contract == GenerationContract::Legacy)
    return;
  if (sampling.requestedOptions & ~caps.options)
    throw ModelException(ModelErrorCode::NotSupported,
                         "requested generation option is not supported");
  if (chat && !caps.chat)
    throw ModelException(ModelErrorCode::NotSupported,
                         "chat template is not configured");
  if (hasImages && !caps.images)
    throw ModelException(
        ModelErrorCode::NotSupported,
        "images are not supported by this generation contract");
}

} // namespace buddy::runtime
#endif

//===- SmolVLM2Runtime.h - Generation results and callbacks ===//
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

#ifndef BUDDY_MODELS_SMOLVLM2_RUNTIME_H
#define BUDDY_MODELS_SMOLVLM2_RUNTIME_H

#include "buddy/runtime/core/InferenceRunner.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <cstddef>
#include <string>
#include <vector>

namespace buddy::runtime::smolvlm2 {

struct Result {
  size_t inputTokens;
  int top1;
  float logit;
  std::vector<int> tokens;
  std::string text;
  const char *finishReason;
  double preprocessMs, visionMs, textMs, forwardMs;
  double ttftMs, decodeMs, generationMs;
};

// Callbacks run synchronously. Emit one result per prompt, even in streaming
// mode. A token can have an empty delta while a UTF-8 sequence is incomplete.
using TokenCallback = llvm::function_ref<void(
    size_t iteration, int id, const std::string &delta, bool eos)>;
using ResultCallback = llvm::function_ref<void(Result &&)>;
void run(const RunConfig &cfg, ResultCallback finish,
         TokenCallback token = nullptr);

} // namespace buddy::runtime::smolvlm2

#endif // BUDDY_MODELS_SMOLVLM2_RUNTIME_H

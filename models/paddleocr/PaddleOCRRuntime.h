//===- PaddleOCRRuntime.h -------------------------------------------------===//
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

#ifndef BUDDY_MODELS_PADDLEOCR_RUNTIME_H
#define BUDDY_MODELS_PADDLEOCR_RUNTIME_H

#include "buddy/runtime/core/InferenceRunner.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace buddy::runtime {
struct PaddleOCRResult {
  std::vector<float> firstLogits;
  std::vector<int64_t> generatedTokens;
  double imageSeconds = 0.0;
  double prefillSeconds = 0.0;
  double decodeSeconds = 0.0;
  std::string decodedText;
  size_t logitsSeqLen = 1;
  double postprocessSeconds = 0.0;
  double ocrSeconds = 0.0;
  bool reachedEos = false;
};

PaddleOCRResult runPaddleOCR(const RunConfig &cfg);
} // namespace buddy::runtime
#endif

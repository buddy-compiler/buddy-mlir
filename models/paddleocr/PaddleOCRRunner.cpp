//===- PaddleOCRRunner.cpp - PaddleOCR-VL CLI output ----------------------===//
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

#include "buddy/runtime/models/PaddleOCRRunner.h"
#include "PaddleOCRRuntime.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace buddy {
namespace runtime {

void PaddleOCRRunner::run(const RunConfig &cfg) {
  const auto result = runPaddleOCR(cfg);
  const auto &lastLogits = result.firstLogits;
  const size_t vocabSize = lastLogits.size();
  const bool suppress = cfg.suppressStats;

  if (const char *dumpPath = std::getenv("BUDDY_PADDLEOCR_LOGITS_DUMP")) {
    std::ofstream dump(dumpPath, std::ios::binary);
    dump.write(reinterpret_cast<const char *>(lastLogits.data()),
               vocabSize * sizeof(float));
    if (!dump)
      throw std::runtime_error("PaddleOCRRunner: failed to dump logits");
  }

  std::vector<std::pair<float, int64_t>> topK;
  topK.reserve(vocabSize);
  for (size_t v = 0; v < vocabSize; ++v)
    topK.emplace_back(lastLogits[v], static_cast<int64_t>(v));
  std::partial_sort(
      topK.begin(), topK.begin() + 5, topK.end(),
      [](const auto &a, const auto &b) { return a.first > b.first; });
  topK.resize(5);

  llvm::json::Object output;
  output["logits_shape"] = llvm::json::Array{1, result.logitsSeqLen, vocabSize};
  if (!result.generatedTokens.empty()) {
    const double totalSeconds = result.prefillSeconds + result.decodeSeconds;
    const size_t decodeSteps = result.generatedTokens.size() - 1;
    if (!suppress) {
      std::cerr << "\033[33;1mPaddleOCR-VL OCR Result\033[0m\n";
      std::cerr << "  prefill time : " << result.prefillSeconds << "s\n";
      std::cerr << "  decode time  : " << result.decodeSeconds << "s ("
                << decodeSteps << " tokens";
      if (result.decodeSeconds > 0.0 && decodeSteps > 0)
        std::cerr << ", "
                  << (static_cast<double>(decodeSteps) / result.decodeSeconds)
                  << " tok/s";
      std::cerr << ")\n";
      std::cerr << "  graph time   : " << totalSeconds << "s\n";
      std::cerr << "  OCR time     : " << result.ocrSeconds << "s\n";
      if (!result.reachedEos)
        std::cerr << "  Output truncated at the generation limit.\n";
      std::cerr << "  text         :\n" << result.decodedText << "\n";
    }
    output["text"] = result.decodedText;
    output["generated_tokens"] = result.generatedTokens;
    output["image_time_s"] = result.imageSeconds;
    output["postprocess_time_s"] = result.postprocessSeconds;
    output["prefill_time_s"] = result.prefillSeconds;
    output["decode_time_s"] = result.decodeSeconds;
    output["total_time_s"] = totalSeconds;
    output["ocr_time_s"] = result.ocrSeconds;
    output["finish_reason"] = result.reachedEos ? "eos" : "length";
  } else {
    double sum = 0.0, sumSq = 0.0;
    float maxV = lastLogits.front();
    for (size_t v = 0; v < vocabSize; ++v) {
      sum += lastLogits[v];
      sumSq += static_cast<double>(lastLogits[v]) * lastLogits[v];
      maxV = std::max(maxV, lastLogits[v]);
    }
    const double mean = sum / static_cast<double>(vocabSize);

    if (!suppress) {
      std::cerr << "\033[33;1mPaddleOCR-VL Last-Token Logits\033[0m\n";
      std::cerr << "  logits shape : 1 x " << result.logitsSeqLen << " x "
                << vocabSize << "\n";
      std::cerr << "  time         : " << result.prefillSeconds << "s\n";
    }
    output["last_logits_sum"] = sum;
    output["last_logits_mean"] = mean;
    output["last_logits_max"] = maxV;
    output["last_logits_rms"] = std::sqrt(sumSq / vocabSize);
  }
  llvm::json::Array top5;
  for (auto [logit, token] : topK)
    top5.emplace_back(llvm::json::Object{{"token", token}, {"logit", logit}});
  output["top5"] = std::move(top5);
  llvm::outs() << llvm::json::Value(std::move(output)) << "\n";
  llvm::outs().flush();
}

} // namespace runtime
} // namespace buddy

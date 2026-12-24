//===- SmolVLM2Runner.cpp - CLI output for SmolVLM2 ----------------------===//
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

#include "buddy/runtime/models/SmolVLM2Runner.h"
#include "SmolVLM2Runtime.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"
#include <iostream>
#include <utility>

namespace buddy::runtime {
namespace {
void emit(llvm::json::Object object) {
  llvm::outs() << llvm::json::Value(std::move(object)) << '\n';
  llvm::outs().flush();
}

void emitToken(size_t iteration, int id, const std::string &delta, bool eos) {
  emit(llvm::json::Object{{"event", "token"},
                          {"phase", iteration ? "decode" : "prefill"},
                          {"iteration", iteration},
                          {"user", 0},
                          {"token_id", id},
                          {"text", delta},
                          {"stopped", eos}});
}

void emitResult(const RunConfig &cfg, smolvlm2::Result &&r) {
  if (!cfg.suppressStats)
    std::cerr << "preprocess_ms=" << r.preprocessMs
              << " vision_ms=" << r.visionMs << " text_ms=" << r.textMs
              << " forward_ms=" << r.forwardMs
              << " images_per_s=" << 1000.0 / r.forwardMs
              << " ttft_ms=" << r.ttftMs
              << " decode_tokens=" << r.tokens.size() - 1
              << " decode_ms=" << r.decodeMs
              << " generation_ms=" << r.generationMs << '\n';
  llvm::json::Object result{{"input_tokens", r.inputTokens},
                            {"top1", r.top1},
                            {"logit", r.logit},
                            {"finish_reason", r.finishReason},
                            {"generated_tokens", r.tokens},
                            {"text", std::move(r.text)}};
  if (cfg.streamJsonl) {
    result["event"] = "done";
    result["user"] = 0;
  }
  emit(std::move(result));
}
} // namespace

void SmolVLM2Runner::run(const RunConfig &cfg) {
  auto finish = [&](smolvlm2::Result &&result) {
    emitResult(cfg, std::move(result));
  };
  if (cfg.streamJsonl)
    smolvlm2::run(cfg, finish, emitToken);
  else
    smolvlm2::run(cfg, finish);
}
} // namespace buddy::runtime

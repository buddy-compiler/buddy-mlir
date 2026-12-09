//===- Qwen4MoeRunner.cpp - Qwen4-MoE text inference loop -----------------===//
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
//
// Implements Qwen4MoeRunner::run() for the text decoder of a Qwen4-MoE model
// (Qwen/Qwen4-35B-A3B, text-only prompts): weight loading, the Qwen4
// tokenizer and chat scaffold, perplexity, interactive and single-shot
// generation.
//
// The reasoning effort of the chat scaffold (Text::tokenizeQwen4) is that of
// the environment variable BUDDY_QWEN4_REASONING: off (the default: the
// answer without a reasoning block), low, high or xhigh.
//
//===----------------------------------------------------------------------===//

#include "buddy/runtime/models/Qwen4MoeRunner.h"
#include "buddy/LLM/ChatTemplate.h"
#include "buddy/LLM/ConversationManager.h"
#include "buddy/LLM/TextContainer.h"
#include "buddy/runtime/core/ModelManifest.h"
#include "buddy/runtime/llm/InteractiveSession.h"
#include "buddy/runtime/llm/Perplexity.h"
#include "buddy/runtime/llm/TextGeneration.h"
#include "buddy/runtime/models/ModelSession.h"

#include "buddy/Core/Container.h"

using buddy::Text;

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace buddy {
namespace runtime {

namespace {
static constexpr int kEndOfText = 248044; // <|endoftext|>
static constexpr int kImEnd = 248046;     // <|im_end|>

std::string reasoningEffort() {
  const char *env = std::getenv("BUDDY_QWEN4_REASONING");
  return env && *env ? std::string(env) : std::string("off");
}
} // namespace

void Qwen4MoeRunner::run(const RunConfig &cfgIn) {
  RunConfig cfg = cfgIn;
  const bool suppress = cfg.suppressStats || cfg.streamJsonl;
  if (!suppress)
    std::cerr << "\033[33;1mQwen4-MoE Inference (buddy-cli / "
                 "BuddyRuntime)\033[0m\n";

  std::vector<long long> stopTokenIds = {kImEnd, kEndOfText};
  std::unique_ptr<buddy::ChatTemplate> chatTmpl;
  if (!cfg.chatTemplatePath.empty()) {
    chatTmpl = std::make_unique<buddy::ChatTemplate>(
        buddy::ChatTemplate::fromFile(cfg.chatTemplatePath));
    for (int id : chatTmpl->stopTokenIds())
      if (std::find(stopTokenIds.begin(), stopTokenIds.end(), id) ==
          stopTokenIds.end())
        stopTokenIds.push_back(static_cast<long long>(id));
    printLog("Chat template loaded: " + cfg.chatTemplatePath, suppress);
  }

  if (cfg.raxPath.empty())
    throw std::runtime_error("Qwen4-MoE needs a .rax model (--model).");
  printLog("Manifest: " + cfg.raxPath, suppress);
  ModelManifest manifest;
  std::unique_ptr<ModelSession> session =
      ModelSession::createFromRax(cfg.raxPath, manifest);
  const std::string vocabPath =
      manifest.vocabPath.empty()
          ? (std::filesystem::path(manifest.soPath).parent_path() / "vocab.txt")
                .string()
          : manifest.vocabPath;
  printLog("  .so     = " + manifest.soPath, suppress);
  for (const auto &wp : manifest.weightPaths)
    printLog("  weights = " + wp, suppress);
  printLog("  vocab   = " + vocabPath, suppress);

  session->loadWeights(manifest.weightPaths);
  printLog("Weights loaded.", suppress);

  if (!cfg.perplexityIdsPath.empty()) {
    if (cfg.perplexityContext > BUDDY_QWEN4_MOE_MAX_TOKEN_LEN)
      throw std::runtime_error(
          "--ppl-context " + std::to_string(cfg.perplexityContext) +
          " exceeds the context (" +
          std::to_string(BUDDY_QWEN4_MOE_MAX_TOKEN_LEN) + " tokens)");
    PerplexityOptions opts;
    opts.context = cfg.perplexityContext;
    opts.maxChunks = cfg.perplexityChunks;
    opts.quiet = suppress;
    runPerplexity(*session, readTokenIds(cfg.perplexityIdsPath), opts);
    return;
  }

  const std::string effort = reasoningEffort();
  printLog("Context: " + std::to_string(BUDDY_QWEN4_MOE_MAX_TOKEN_LEN) +
               " tokens, reasoning effort " + effort,
           suppress);

  // Qwen4 byte-level BPE with the chat scaffold. A prompt formatted by a
  // chat template is tokenized as text (the scaffold's system turn first).
  TextCodec codec;
  codec.tokenize = [effort](Text<size_t, 2> &t, const std::string &vocab) {
    t.tokenizeQwen4(vocab, BUDDY_QWEN4_MOE_MAX_TOKEN_LEN, effort);
  };
  codec.detokenize = [](Text<size_t, 2> &t) { return t.revertQwen4(); };
  codec.maxTokenLen = BUDDY_QWEN4_MOE_MAX_TOKEN_LEN;

  buddy::Sampler sampler(cfg.samplerConfig);

  if (cfg.interactive) {
    if (!chatTmpl)
      throw std::runtime_error(
          "--interactive requires --chat-template <path.json>");
    buddy::ConversationManager conv(
        std::move(*chatTmpl),
        [&vocabPath, effort](const std::string &text) -> size_t {
          Text<size_t, 2> tmp(text);
          tmp.tokenizeQwen4(vocabPath, BUDDY_QWEN4_MOE_MAX_TOKEN_LEN, effort);
          return tmp.getTokenCnt();
        });
    if (!cfg.prompt.empty())
      conv.setSystemPrompt(cfg.prompt);
    runInteractiveSession(*session, vocabPath, cfg, stopTokenIds, conv, codec,
                          sampler);
    return;
  }

  std::string finalPrompt = cfg.prompt;
  if (chatTmpl) {
    std::vector<buddy::Message> msgs = {{"user", cfg.prompt}};
    finalPrompt = chatTmpl->apply(msgs);
  }
  GenerationResult result =
      runGeneration(finalPrompt, *session, vocabPath, cfg.maxNewTokens,
                    stopTokenIds, sampler, codec, suppress, cfg.streamJsonl);
  if (!suppress)
    printStats(result, /*verbose=*/true);
}

} // namespace runtime
} // namespace buddy

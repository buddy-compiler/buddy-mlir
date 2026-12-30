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
// tokenizer and chat scaffold, perplexity, single-shot and interactive
// generation.
//
// The reasoning effort of the chat scaffold (Text::tokenizeQwen4) is that of
// the environment variable BUDDY_QWEN4_REASONING: off (the default: the
// answer without a reasoning block), low, high or xhigh.
//
// The chat scaffold is built by tokenizeQwen4 itself: there is no chat
// template to apply (--chat-template is ignored). In interactive mode
// --prompt is the system prompt of every turn, the lines read from stdin
// are the user turns.
//
//===----------------------------------------------------------------------===//

#include "buddy/runtime/models/Qwen4MoeRunner.h"
#include "buddy/LLM/TextContainer.h"
#include "buddy/runtime/core/ModelManifest.h"
#include "buddy/runtime/llm/Perplexity.h"
#include "buddy/runtime/llm/TextGeneration.h"
#include "buddy/runtime/models/ModelSession.h"

#include "buddy/Core/Container.h"

using buddy::Text;

#include <csignal>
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

// The REPL of the other runners (runInteractiveSession), with the Qwen4
// scaffold tokens from tokenizeQwen4: each input line is one turn with the
// current system prompt (no conversation history, no chat template).
void runInteractive(LLMSession &session, const std::string &vocabPath,
                    const RunConfig &cfg,
                    const std::vector<long long> &stopTokenIds,
                    buddy::Sampler &sampler, const TextCodec &codec,
                    std::string &systemPrompt) {
  const bool suppress = cfg.suppressStats || cfg.streamJsonl;

  std::cerr << "\033[33;1mInteractive mode\033[0m (type :exit to quit)\n"
            << "  :exit / :quit   Exit\n"
            << "  /system <text>  Set system prompt\n"
            << "  Line ending \\  Multi-line continuation\n\n";

  // Install SIGINT handler (Ctrl+C interrupts generation, not process).
  struct sigaction sa, oldSa;
  sa.sa_handler = interruptHandler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0; // Don't restart getline on signal.
  sigaction(SIGINT, &sa, &oldSa);

  std::string bufferedInput;

  while (true) {
    // Prompt.
    std::cerr << (bufferedInput.empty() ? ">>> " : "... ");
    std::cerr.flush();
    std::string line;
    if (!std::getline(std::cin, line)) {
      // EOF or interrupted.
      if (g_interrupted) {
        g_interrupted = false;
        std::cin.clear();
        std::cerr << "\n";
        bufferedInput.clear();
        continue;
      }
      break; // Real EOF.
    }

    if (g_interrupted) {
      g_interrupted = false;
      bufferedInput.clear();
      continue;
    }

    // ── Commands (only when not in multi-line continuation) ──
    if (bufferedInput.empty()) {
      if (line == ":exit" || line == ":quit")
        break;

      if (line.rfind("/system ", 0) == 0) {
        systemPrompt = line.substr(8);
        std::cerr << "System prompt updated.\n";
        continue;
      }
    }

    // ── Multi-line continuation with backslash ──
    if (!line.empty() && line.back() == '\\') {
      line.pop_back();
      if (!bufferedInput.empty())
        bufferedInput += '\n';
      bufferedInput += line;
      continue;
    }

    if (!bufferedInput.empty()) {
      bufferedInput += '\n';
      bufferedInput += line;
    } else {
      bufferedInput = line;
    }

    if (bufferedInput.empty())
      continue;

    // ── Generate response ──
    GenerationResult result =
        runGeneration(bufferedInput, session, vocabPath, cfg.maxNewTokens,
                      stopTokenIds, sampler, codec, suppress, cfg.streamJsonl);

    if (!suppress)
      printStats(result);

    bufferedInput.clear();
  }

  // Restore original signal handler.
  sigaction(SIGINT, &oldSa, nullptr);
  std::cerr << "\nBye.\n";
}
} // namespace

void Qwen4MoeRunner::run(const RunConfig &cfgIn) {
  RunConfig cfg = cfgIn;
  if (cfg.draftTokens)
    throw std::runtime_error(
        "this Qwen4 build does not support --draft-tokens");
  const bool suppress = cfg.suppressStats || cfg.streamJsonl;
  if (!suppress)
    std::cerr << "\033[33;1mQwen4-MoE Inference (buddy-cli / "
                 "BuddyRuntime)\033[0m\n";

  // tokenizeQwen4 wraps the prompt in the Qwen4 chat scaffold itself (and
  // encodes no special tokens in the text): a chat template would be wrapped
  // twice, so --chat-template is ignored.
  if (!cfg.chatTemplatePath.empty())
    printLog("Chat template ignored: the Qwen4 chat scaffold is built into "
             "the tokenizer",
             suppress);
  const std::vector<long long> stopTokenIds = {kImEnd, kEndOfText};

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

  // Qwen4 byte-level BPE with the chat scaffold; the system prompt of the
  // interactive turns is --prompt (empty for a single shot, whose --prompt
  // is the user turn).
  std::string systemPrompt = cfg.interactive ? cfg.prompt : std::string();
  TextCodec codec;
  codec.tokenize = [effort, &systemPrompt](Text<size_t, 2> &t,
                                           const std::string &vocab) {
    t.tokenizeQwen4(vocab, BUDDY_QWEN4_MOE_MAX_TOKEN_LEN, effort, systemPrompt);
  };
  codec.detokenize = [](Text<size_t, 2> &t) { return t.revertQwen4(); };
  codec.maxTokenLen = BUDDY_QWEN4_MOE_MAX_TOKEN_LEN;

  buddy::Sampler sampler(cfg.samplerConfig);

  if (cfg.interactive) {
    runInteractive(*session, vocabPath, cfg, stopTokenIds, sampler, codec,
                   systemPrompt);
    return;
  }

  GenerationResult result =
      runGeneration(cfg.prompt, *session, vocabPath, cfg.maxNewTokens,
                    stopTokenIds, sampler, codec, suppress, cfg.streamJsonl);
  if (!suppress)
    printStats(result, /*verbose=*/true);
}

} // namespace runtime
} // namespace buddy

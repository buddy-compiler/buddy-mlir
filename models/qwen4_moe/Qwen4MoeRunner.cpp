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
#include "buddy/runtime/llm/SpeculativeSession.h"
#include "buddy/runtime/llm/TextGeneration.h"
#include "buddy/runtime/models/ModelSession.h"

#include "buddy/Core/Container.h"

using buddy::Text;

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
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

constexpr int kMtpAcceptanceWindow = 64;

#ifdef BUDDY_QWEN4_MOE_MTP
std::vector<std::string> separateMtpWeights(ModelManifest &manifest) {
  std::vector<std::string> paths(2);
  for (const auto &constant : manifest.constants) {
    if (constant.name != "mtp_f32" && constant.name != "mtp_q4")
      continue;
    const size_t index = constant.name == "mtp_f32" ? 0 : 1;
    auto &weights = manifest.weightPaths;
    const auto found = std::find(weights.begin(), weights.end(), constant.path);
    if (constant.storage != rhal::rax::ConstantStorage_External ||
        constant.path.empty() || !paths[index].empty() ||
        found == weights.end())
      throw std::runtime_error("Invalid Qwen4 MTP constant: " + constant.name);
    paths[index] = constant.path;
    weights.erase(found);
  }
  return paths;
}

double mtpMinTokensPerRound() {
  const char *value = std::getenv("BUDDY_QWEN4_MIN_TOKENS_PER_ROUND");
  if (!value)
    return 1.6;
  char *end = nullptr;
  const double threshold = std::strtod(value, &end);
  if (end == value || *end || !std::isfinite(threshold) || threshold < 0)
    throw std::invalid_argument(
        "BUDDY_QWEN4_MIN_TOKENS_PER_ROUND must be a finite nonnegative number");
  return threshold;
}
#endif

void reportGeneration(const GenerationResult &result,
                      const SpeculativeSession *speculative, int maxTokens,
                      bool suppress, bool verbose = false) {
  const auto stats =
      speculative ? speculative->stats() : SpeculativeSession::Stats();
  const double perRound =
      stats.rounds ? 1.0 + static_cast<double>(stats.accepted) / stats.rounds
                   : 0;
  if (!suppress) {
    if (result.hitTokenLimit)
      printLog("Stopped at the limit of " + std::to_string(maxTokens) +
               " tokens, prompt included");
    printStats(result, verbose);
    if (speculative)
      std::cerr << "\033[33;1m[Speculative]\033[0m " << perRound
                << " tokens/round (" << stats.rounds << " rounds, "
                << stats.accepted << "/" << stats.drafts << " drafts accepted"
                << (stats.disableRound ? ", then ordinary decoding" : "")
                << ")\n";
  }

  if (!std::getenv("BUDDY_QWEN4_TIMING"))
    return;
  std::fprintf(stderr, "[Qwen4] generation prefill_ms=%.3f decode_ms=%.3f\n",
               result.prefillSecs * 1000.0, result.decodeSecs * 1000.0);
  if (!speculative)
    return;
  const double rate =
      result.decodeSecs > 0 ? result.generatedTokens / result.decodeSecs : 0;
  std::fprintf(stderr,
               "[Qwen4] speculation rounds=%ld drafts=%ld accepted=%ld "
               "tokens_per_round=%.3f plain=%ld decode_tok_s=%.3f\n",
               stats.rounds, stats.drafts, stats.accepted, perRound,
               stats.plain, rate);
  if (stats.disableRound)
    std::fprintf(
        stderr, "[Qwen4] MTP disabled round=%ld window=%d window_tokens=%d\n",
        stats.disableRound, kMtpAcceptanceWindow, stats.disableWindowTokens);
}

// The REPL of the other runners (runInteractiveSession), with the Qwen4
// scaffold tokens from tokenizeQwen4: each input line is one turn with the
// current system prompt (no conversation history, no chat template).
void runInteractive(LLMSession &session, const std::string &vocabPath,
                    const RunConfig &cfg,
                    const std::vector<long long> &stopTokenIds,
                    buddy::Sampler &sampler, const TextCodec &codec,
                    std::string &systemPrompt,
                    const SpeculativeSession *speculative) {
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

    reportGeneration(result, speculative, cfg.maxNewTokens, suppress);

    bufferedInput.clear();
  }

  // Restore original signal handler.
  sigaction(SIGINT, &oldSa, nullptr);
  std::cerr << "\nBye.\n";
}
} // namespace

void Qwen4MoeRunner::run(const RunConfig &cfgIn) {
  RunConfig cfg = cfgIn;
  if (cfg.speculative && !cfg.perplexityIdsPath.empty())
    throw std::runtime_error(
        "--speculative cannot be combined with --perplexity");
#ifndef BUDDY_QWEN4_MOE_MTP
  if (cfg.speculative)
    throw std::runtime_error("Qwen4 --speculative requires a package built "
                             "with k3_w4g32_mtp2.json");
#endif
  // Stop at the end of the context: the linear-attention states cannot drop
  // tokens to go on. The limit counts the prompt too.
  if (cfg.maxNewTokens <= 0 || cfg.maxNewTokens > BUDDY_QWEN4_MOE_MAX_TOKEN_LEN)
    cfg.maxNewTokens = BUDDY_QWEN4_MOE_MAX_TOKEN_LEN;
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

  LLMSession *generationSession = session.get();
  SpeculativeSession *speculative = nullptr;
#ifdef BUDDY_QWEN4_MOE_MTP
  std::optional<MtpDrafter> drafter;
  std::optional<SpeculativeSession> speculativeSession;
  const auto mtpWeights = separateMtpWeights(manifest);
  if (cfg.speculative) {
    if (mtpWeights[0].empty() || mtpWeights[1].empty())
      throw std::runtime_error(
          "Qwen4 MTP weights are absent from the manifest. "
          "Repack with k3_w4g32_mtp2.json.");
    session->loadDraftWeights(mtpWeights);
    // At 176.1 ms per round and 97.6 ms per ordinary step, the K3
    // breaks even at about 1.80 tokens per round. A lower threshold
    // gives acceptance time to recover from short dips.
    speculative = &speculativeSession.emplace(
        *session, drafter.emplace(*session), mtpMinTokensPerRound(),
        kMtpAcceptanceWindow);
    generationSession = speculative;
  }
#endif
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
    runInteractive(*generationSession, vocabPath, cfg, stopTokenIds, sampler,
                   codec, systemPrompt, speculative);
    return;
  }

  GenerationResult result =
      runGeneration(cfg.prompt, *generationSession, vocabPath, cfg.maxNewTokens,
                    stopTokenIds, sampler, codec, suppress, cfg.streamJsonl);
  reportGeneration(result, speculative, cfg.maxNewTokens, suppress,
                   /*verbose=*/true);
}

} // namespace runtime
} // namespace buddy

//===- DeepSeekR1ResidentModel.cpp - DeepSeekR1 serving model -------------===//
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

#include "buddy/runtime/models/DeepSeekR1ResidentModel.h"

#include "buddy/LLM/ChatTemplate.h"
#include "buddy/runtime/core/ModelError.h"
#include "buddy/runtime/core/ModelManifest.h"
#include "buddy/runtime/llm/ServingGeneration.h"
#include "buddy/runtime/models/DeepSeekR1RawCodec.h"
#include "buddy/runtime/models/ModelSession.h"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace buddy {
namespace runtime {

namespace {

std::string nextCompletionId() {
  static std::atomic<unsigned long long> nextId{1};
  return "cmpl-" + std::to_string(nextId.fetch_add(1));
}

std::vector<long long>
mergeStopTokenIds(const std::vector<long long> &base,
                  const std::vector<long long> &requestStopTokenIds) {
  std::vector<long long> merged = base;
  for (long long id : requestStopTokenIds) {
    if (std::find(merged.begin(), merged.end(), id) == merged.end())
      merged.push_back(id);
  }
  return merged;
}

} // namespace

class DeepSeekR1ResidentModel::Impl {
public:
  void load(const ResidentModelConfig &cfg) {
    std::lock_guard<std::mutex> lock(mutex);

    statusValue = {};
    statusValue.state = ModelLoadState::Loading;
    statusValue.modelName =
        cfg.modelName.empty() ? "deepseek_r1" : cfg.modelName;
    statusValue.backend = "cpu";

    try {
      loadUnlocked(cfg);
      statusValue.state = ModelLoadState::Ready;
      statusValue.message = "model loaded";
    } catch (const std::exception &ex) {
      session.reset();
      chatTemplate.reset();
      rawCodec.reset();
      stopTokenIds.clear();
      defaultStopStrings.clear();
      loaded = false;
      statusValue.state = ModelLoadState::Error;
      statusValue.message = ex.what();
      throw;
    }
  }

  ModelStatus status() const {
    std::lock_guard<std::mutex> lock(mutex);
    return statusValue;
  }

  GenerationCapabilities generationCapabilities() const {
    std::lock_guard<std::mutex> lock(mutex);
    if (!loaded)
      return {};
    return {GenerationContract::Serving, HostGenerationOptions,
            static_cast<bool>(chatTemplate)};
  }

  std::string renderChat(const ChatCompletionRequest &request) {
    std::lock_guard<std::mutex> lock(mutex);
    ensureLoadedUnlocked();
    return renderChatUnlocked(request);
  }

  TokenizeResult tokenize(const TokenizeRequest &request) {
    std::lock_guard<std::mutex> lock(mutex);
    ensureLoadedUnlocked();
    return tokenizeUnlocked(request);
  }

  CompletionResult complete(const CompletionRequest &request) {
    return completeStream(request, nullptr);
  }

  CompletionResult completeStream(const CompletionRequest &request,
                                  const CompletionStreamCallback &callback) {
    std::lock_guard<std::mutex> lock(mutex);
    ensureLoadedUnlocked();
    return completeStreamUnlocked(request, callback);
  }

  CompletionResult chat(const ChatCompletionRequest &request) {
    return chatStream(request, nullptr);
  }

  CompletionResult chatStream(const ChatCompletionRequest &request,
                              const CompletionStreamCallback &callback) {
    std::lock_guard<std::mutex> lock(mutex);
    ensureLoadedUnlocked();
    CompletionRequest completion;
    completion.prompt = renderChatUnlocked(request);
    completion.sampling = request.sampling;
    // Rendering and generation share the lock: a reload cannot change the
    // template/session between them. The template alone supplies chat BOS.
    return completeStreamUnlocked(completion, callback, false);
  }

private:
  void loadUnlocked(const ResidentModelConfig &cfg) {
    loaded = false;
    std::vector<std::string> resolvedWeightPaths;

    if (!cfg.raxPath.empty()) {
      ModelManifest manifest;
      session = ModelSession::createFromRax(cfg.raxPath, manifest);
      resolvedWeightPaths = manifest.weightPaths;
      vocabPath = manifest.vocabPath.empty()
                      ? (std::filesystem::path(manifest.soPath).parent_path() /
                         "vocab.txt")
                            .string()
                      : manifest.vocabPath;
      if (!manifest.modelName.empty())
        statusValue.modelName = manifest.modelName;
    } else {
      if (cfg.modelSoPath.empty())
        throw std::invalid_argument(
            "DeepSeekR1ResidentModel: modelSoPath is empty");
      if (cfg.weightPaths.empty())
        throw std::invalid_argument("DeepSeekR1ResidentModel: no weight paths");

      ModelSession::Config mcfg;
      mcfg.modelSoPath = cfg.modelSoPath;
      session = ModelSession::create(mcfg);
      resolvedWeightPaths = cfg.weightPaths;
      vocabPath = cfg.vocabPath.empty()
                      ? (std::filesystem::path(cfg.modelSoPath).parent_path() /
                         "vocab.txt")
                            .string()
                      : cfg.vocabPath;
    }

    if (vocabPath.empty())
      throw std::invalid_argument(
          "DeepSeekR1ResidentModel: vocab path is empty");

    session->loadWeights(resolvedWeightPaths);

    rawCodec = std::make_unique<DeepSeekR1RawCodec>(vocabPath);
    if (rawCodec->tokenId("<|begin▁of▁sentence|>") < 0)
      throw std::invalid_argument("DeepSeek vocabulary has no BOS token");
    if (rawCodec->vocabSize() > session->vocabSize())
      throw std::invalid_argument("DeepSeek vocabulary exceeds session logits");
    stopTokenIds.clear();
    for (const char *piece : {"<|end▁of▁sentence|>", "<|EOT|>"}) {
      const int id = rawCodec->tokenId(piece);
      if (id >= 0)
        stopTokenIds.push_back(id);
    }
    defaultStopStrings.clear();
    if (!cfg.chatTemplatePath.empty()) {
      chatTemplate = std::make_unique<buddy::ChatTemplate>(
          buddy::ChatTemplate::fromFile(cfg.chatTemplatePath));
      defaultStopStrings = chatTemplate->stopTokens();
      for (int id : chatTemplate->stopTokenIds()) {
        (void)rawCodec->tokenBytes(id);
        const auto value = static_cast<long long>(id);
        if (std::find(stopTokenIds.begin(), stopTokenIds.end(), value) ==
            stopTokenIds.end())
          stopTokenIds.push_back(value);
      }
    } else {
      chatTemplate.reset();
    }

    statusValue.contextLength = BUDDY_DSR1_MAX_TOKEN_LEN;
    loaded = true;
  }

  void ensureLoadedUnlocked() const {
    if (!loaded || !session)
      throw ModelException(ModelErrorCode::ModelNotReady,
                           "DeepSeekR1ResidentModel: model is not loaded");
  }

  std::string renderChatUnlocked(const ChatCompletionRequest &request) const {
    if (!chatTemplate)
      throw ModelException(
          ModelErrorCode::NotSupported,
          "DeepSeekR1ResidentModel: chat template is not configured");

    if (!request.images.empty())
      throw std::invalid_argument("DeepSeek does not support images");
    std::vector<buddy::Message> messages;
    messages.reserve(request.messages.empty() ? 1 : request.messages.size());

    if (!request.messages.empty()) {
      for (size_t index = 0; index < request.messages.size(); ++index) {
        const ChatMessage &msg = request.messages[index];
        if (!chatTemplate->supportsRole(msg.role))
          throw std::invalid_argument("unsupported chat role: " + msg.role);
        if (msg.role == "system" && chatTemplate->systemInFirstUser() &&
            (index != 0 || request.messages.size() < 2 ||
             request.messages[1].role != "user"))
          throw std::invalid_argument("this template requires a leading system "
                                      "message followed by user");
        if (!msg.images.empty())
          throw std::invalid_argument("DeepSeek does not support images");
        messages.push_back({msg.role, msg.content});
      }
    } else {
      if (!chatTemplate->supportsRole("user"))
        throw std::invalid_argument("template does not support the user role");
      messages.push_back({"user", request.input});
    }

    return chatTemplate->apply(messages);
  }

  TokenizeResult tokenizeUnlocked(const TokenizeRequest &request) const {
    return rawCodec->tokenize(request);
  }

  CompletionResult
  completeStreamUnlocked(const CompletionRequest &request,
                         const CompletionStreamCallback &callback,
                         bool addSpecial = true) {
    if (!request.images.empty())
      throw std::invalid_argument("DeepSeek does not support images");
    if (request.sampling.requestedOptions & ~HostGenerationOptions)
      throw std::invalid_argument("unsupported generation option");
    const std::string id = nextCompletionId();
    SamplingParams sampling = request.sampling;
    sampling.stopTokenIds =
        mergeStopTokenIds(stopTokenIds, sampling.stopTokenIds);
    sampling.stop.insert(sampling.stop.end(), defaultStopStrings.begin(),
                         defaultStopStrings.end());
    ServingTextCodec codec;
    codec.contextLength = statusValue.contextLength;
    codec.vocabSize = rawCodec->vocabSize();
    codec.encode = [&](const std::string &prompt) {
      return rawCodec->encode(prompt, addSpecial);
    };
    codec.tokenBytes = [&](int token) { return rawCodec->tokenBytes(token); };
    CompletionResult result = runServingGeneration(
        request.prompt, *session, sampling, codec,
        callback ? CompletionStreamCallback([&](const CompletionChunk &chunk) {
          CompletionChunk out = chunk;
          out.id = id;
          out.model = statusValue.modelName;
          return callback(out);
        })
                 : CompletionStreamCallback{});
    result.id = id;
    result.model = statusValue.modelName;
    return result;
  }

  mutable std::mutex mutex;
  bool loaded = false;
  ModelStatus statusValue;
  std::unique_ptr<ModelSession> session;
  std::unique_ptr<buddy::ChatTemplate> chatTemplate;
  std::string vocabPath;
  std::unique_ptr<DeepSeekR1RawCodec> rawCodec;
  std::vector<std::string> defaultStopStrings;
  std::vector<long long> stopTokenIds;
};

DeepSeekR1ResidentModel::DeepSeekR1ResidentModel()
    : impl(std::make_unique<Impl>()) {}

DeepSeekR1ResidentModel::~DeepSeekR1ResidentModel() = default;

void DeepSeekR1ResidentModel::load(const ResidentModelConfig &cfg) {
  impl->load(cfg);
}

ModelStatus DeepSeekR1ResidentModel::status() const { return impl->status(); }

GenerationCapabilities DeepSeekR1ResidentModel::generationCapabilities() const {
  return impl->generationCapabilities();
}

std::string
DeepSeekR1ResidentModel::renderChat(const ChatCompletionRequest &request) {
  return impl->renderChat(request);
}

TokenizeResult
DeepSeekR1ResidentModel::tokenize(const TokenizeRequest &request) {
  return impl->tokenize(request);
}

CompletionResult
DeepSeekR1ResidentModel::complete(const CompletionRequest &request) {
  return impl->complete(request);
}

CompletionResult DeepSeekR1ResidentModel::completeStream(
    const CompletionRequest &request,
    const CompletionStreamCallback &callback) {
  return impl->completeStream(request, callback);
}

CompletionResult
DeepSeekR1ResidentModel::chat(const ChatCompletionRequest &request) {
  return impl->chat(request);
}

CompletionResult
DeepSeekR1ResidentModel::chatStream(const ChatCompletionRequest &request,
                                    const CompletionStreamCallback &callback) {
  return impl->chatStream(request, callback);
}

} // namespace runtime
} // namespace buddy

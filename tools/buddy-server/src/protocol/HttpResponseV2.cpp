//===- HttpResponseV2.cpp - OpenAI JSON and SSE payloads ------------------===//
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

#include "HttpJsonV2.h"
#include <ctime>

namespace buddy::server::httpv2 {
using runtime::v2::serialize;

std::string Error::jsonBody() const {
  const auto &type = status == 400 || status == 404 || status == 405
                         ? "invalid_request_error"
                         : code;
  return serialize(json::Object{
      {"error", json::Object{{"message", message},
                             {"type", type},
                             {"code", code},
                             {"param", param ? json::Value(*param)
                                             : json::Value(nullptr)}}}});
}

Error invocationError(uint32_t status) {
  switch (status) {
  case BUDDY_STATUS_INVALID_ARGUMENT_V2:
    return {400, "invalid_argument", "The model rejected the request"};
  case BUDDY_STATUS_NOT_SUPPORTED_V2:
    return {400, "not_supported", "The model does not support this request"};
  case BUDDY_STATUS_NOT_READY_V2:
    return {503, "model_not_ready", "Model is not ready"};
  case BUDDY_STATUS_RESOURCE_EXHAUSTED_V2:
    return {429, "resource_exhausted", "Model concurrency limit reached"};
  case BUDDY_STATUS_CANCELLED_V2:
    return {499, "cancelled", "Generation cancelled"};
  case BUDDY_STATUS_DEADLINE_EXCEEDED_V2:
    return {504, "deadline_exceeded", "Model deadline exceeded"};
  case BUDDY_STATUS_MODEL_ERROR_V2:
    return {500, "model_error", "Model execution failed"};
  default:
    return {500, "internal_error", "Internal server error"};
  }
}

Response::Response(const Model &model, const Generation &request, uint64_t id)
    : request(request), chat(request.operation == runtime::v2::chat),
      common{{"id", (chat ? "chatcmpl-" : "cmpl-") + std::to_string(id)},
             {"object", chat ? (request.stream ? "chat.completion.chunk"
                                               : "chat.completion")
                             : "text_completion"},
             {"created", std::time(nullptr)},
             {"model", model.name}} {}

std::string Response::encode(json::Array choices, const json::Object *result,
                             const json::Value *token) const {
  auto body = common;
  body["choices"] = std::move(choices);
  if (request.includeTokenId && token)
    body["buddy"] = json::Object{{"token_id", *token}};
  if (result) {
    const auto &usage = *result->getObject("usage");
    body["usage"] =
        json::Object{{"prompt_tokens", *usage.get("prompt_tokens")},
                     {"completion_tokens", *usage.get("completion_tokens")},
                     {"total_tokens", *usage.get("total_tokens")}};
  } else if (request.includeUsage)
    body["usage"] = nullptr;
  return serialize(std::move(body));
}

std::string Response::complete(const json::Object &result) const {
  json::Object choice{{"index", 0},
                      {"finish_reason", *result.get("finish_reason")}};
  const auto &content = *result.get("content");
  if (chat)
    choice["message"] =
        json::Object{{"role", "assistant"}, {"content", content}};
  else
    choice["text"] = content;
  return encode(json::Array{std::move(choice)}, &result);
}

std::string Response::chunk(StringRef text, const json::Value *token) {
  json::Object choice{{"index", 0}, {"finish_reason", nullptr}};
  if (chat) {
    json::Object delta{{"content", text}};
    if (!sentRole) {
      delta["role"] = "assistant";
      sentRole = true;
    }
    choice["delta"] = std::move(delta);
  } else {
    choice["text"] = text;
  }
  sentText |= !text.empty();
  return encode(json::Array{std::move(choice)}, nullptr, token);
}

std::optional<std::string> Response::fallback(StringRef content) {
  // Even an empty chat reply needs a role and content for the next turn.
  // An empty token can already have carried the role without any text.
  if ((chat && !sentRole) || (!sentText && !content.empty()))
    return chunk(content, nullptr);
  return std::nullopt;
}

std::string Response::finish(const json::Object &result) const {
  json::Object choice{{"index", 0},
                      {"finish_reason", *result.get("finish_reason")}};
  if (chat)
    choice["delta"] = json::Object{};
  else
    choice["text"] = "";
  return encode(json::Array{std::move(choice)}, nullptr);
}

std::string Response::usage(const json::Object &result) const {
  return encode({}, &result);
}
} // namespace buddy::server::httpv2

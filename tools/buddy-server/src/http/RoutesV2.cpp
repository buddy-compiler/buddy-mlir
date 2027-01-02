//===- RoutesV2.cpp - HTTP service for a V2 deployment --------------------===//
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

#include "RoutesV2.h"
#include "llvm/ADT/StringExtras.h"
#include <iostream>

namespace buddy::server {
namespace {
using httpv2::Error;
using llvm::StringRef;

void sendError(ResponseWriter &writer, const Error &error,
               StringRef allow = {}) {
  if (writer.cancelled())
    return;
  if (writer.isSse()) {
    writer.writeSseData(error.jsonBody());
  } else if (!writer.hasStarted()) {
    auto response = jsonResponse(error.status, error.jsonBody());
    if (!allow.empty())
      response.headers["Allow"] = allow.str();
    writer.sendResponse(response);
  }
}

std::string decodeName(StringRef segment) {
  const Error invalid{400, "invalid_argument", "Invalid model encoding",
                      "model"};
  std::string name;
  while (!segment.empty()) {
    if (segment.consume_front("%")) {
      if (segment.size() < 2 || !llvm::isHexDigit(segment[0]) ||
          !llvm::isHexDigit(segment[1]))
        throw invalid;
      name.push_back(llvm::hexFromNibbles(segment[0], segment[1]));
      segment = segment.drop_front(2);
    } else {
      name.push_back(segment.front());
      segment = segment.drop_front();
    }
  }
  if (!llvm::json::isUTF8(name))
    throw invalid;
  return name;
}

uint32_t cancelled(void *data) noexcept {
  return static_cast<ResponseWriter *>(data)->cancelled();
}
} // namespace

void RoutesV2::load(const std::string &path, const std::string &name,
                    const std::string &config) {
  BuddyPayloadV2 payload{
      sizeof(payload), {config.data(), config.size()}, nullptr, 0};
  service.reload(path, payload);
  model = std::make_unique<const httpv2::Model>(
      name, runtime::v2::parseObject(service.description()));
  // Readers may use the immutable view and the service only after this store.
  state.store(State::Ready, std::memory_order_release);
}

void RoutesV2::operator()(const HttpRequest &request, ResponseWriter &writer) {
  try {
    route(request, writer);
  } catch (const Error &error) {
    sendError(writer, error);
  } catch (const std::exception &e) {
    std::cerr << "[buddy-server] " << e.what() << "\n";
    sendError(writer, httpv2::invocationError(BUDDY_STATUS_INTERNAL_ERROR_V2));
  }
}

void RoutesV2::route(const HttpRequest &request, ResponseWriter &writer) {
  StringRef path = request.path;
  StringRef segment = path;
  bool discovery = segment.consume_front("/v1/models/") &&
                   segment.consume_back("/capabilities") && !segment.empty() &&
                   !segment.contains('/');
  bool generation = path == httpv2::completionsPath || path == httpv2::chatPath;
  if (!generation && !discovery && path != "/health" && path != "/v1/models")
    throw Error{404, "not_found", "Unknown path"};
  StringRef method = generation ? "POST" : "GET";
  if (request.method != method)
    return sendError(writer, {405, "method_not_allowed", "Method not allowed"},
                     method);
  if (state.load(std::memory_order_acquire) != State::Ready)
    throw Error{503, "model_not_ready", "Model is not ready"};
  if (generation)
    return generate(
        httpv2::decode(*model, path == httpv2::chatPath, request.body), writer);
  if (discovery) {
    if (decodeName(segment) != model->name)
      throw Error{404, "model_not_found", "Unknown model", "model"};
    writer.sendResponse(jsonResponse(200, model->capabilitiesJson));
  } else if (path == "/v1/models") {
    writer.sendResponse(jsonResponse(200, model->modelsJson));
  } else {
    writer.sendResponse(
        jsonResponse(200, runtime::v2::serialize(llvm::json::Object{
                              {"status", "ok"}, {"model", model->name}})));
  }
}

void RoutesV2::generate(const httpv2::Generation &request,
                        ResponseWriter &writer) {
  if (request.stream && !writer.startSse())
    return;
  auto id = nextId.fetch_add(1);
  httpv2::Response response(*model, request, id);
  BuddyPayloadV2 payload{sizeof(payload),
                         {request.metadata.data(), request.metadata.size()},
                         nullptr,
                         0};
  BuddyRequestV2 call{sizeof(call),
                      id,
                      0,
                      {request.operation.data(), request.operation.size()},
                      &payload,
                      cancelled,
                      &writer};
  auto result = service.invoke(call, [&](const BuddyEventV2 &event) {
    // The loader already copied FINAL. Only CHUNK may reach the wire here.
    if (event.kind == BUDDY_EVENT_CHUNK_V2) {
      auto body = runtime::v2::metadata(event.payload);
      auto delta = *body.getString("delta");
      if (!writer.writeSseData(response.chunk(delta, body.get("token_id"))))
        return BUDDY_EMIT_CANCEL_V2;
    }
    return BUDDY_EMIT_CONTINUE_V2;
  });

  if (result.status) {
    if (!result.detail.empty())
      std::cerr << "[buddy-server] invoke " << id << ": " << result.detail
                << "\n";
    return sendError(writer, httpv2::invocationError(result.status));
  }
  auto final = runtime::v2::parseObject(result.metadata);
  if (!request.stream) {
    writer.sendResponse(jsonResponse(200, response.complete(final)));
    return;
  }
  if (auto fallback = response.fallback(*final.getString("content"));
      fallback && !writer.writeSseData(*fallback))
    return;
  if (!writer.writeSseData(response.finish(final)))
    return;
  if (request.includeUsage && !writer.writeSseData(response.usage(final)))
    return;
  writer.writeSseData("[DONE]");
}
} // namespace buddy::server

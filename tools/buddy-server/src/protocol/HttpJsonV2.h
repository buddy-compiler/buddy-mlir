//===- HttpJsonV2.h - Text generation over HTTP ---------------------------===//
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

#ifndef BUDDY_SERVER_HTTPJSONV2_H
#define BUDDY_SERVER_HTTPJSONV2_H

#include "buddy/runtime/server/Capabilities.h"

namespace buddy::server::httpv2 {
using runtime::v2::StringRef;
namespace json = runtime::v2::json;

inline constexpr StringRef completionsPath = "/v1/completions";
inline constexpr StringRef chatPath = "/v1/chat/completions";

struct Error {
  int status;
  std::string code;
  std::string message;
  std::optional<std::string> param{};
  std::string jsonBody() const;
};

Error invocationError(uint32_t status);

struct Model {
  Model(const std::string &name, const json::Object &description);
  std::string name;
  runtime::v2::Capabilities capabilities;
  std::string modelsJson;
  std::string capabilitiesJson;
};

struct Generation {
  StringRef operation;
  std::string metadata;
  bool stream;
  bool includeUsage;
  bool includeTokenId;
};

Generation decode(const Model &model, bool chat, StringRef body);

class Response {
public:
  Response(const Model &model, const Generation &request, uint64_t id);
  std::string complete(const json::Object &result) const;
  std::string chunk(StringRef text, const json::Value *token);
  std::optional<std::string> fallback(StringRef content);
  std::string finish(const json::Object &result) const;
  std::string usage(const json::Object &result) const;

private:
  std::string encode(json::Array choices, const json::Object *result,
                     const json::Value *token = nullptr) const;
  const Generation &request;
  bool chat;
  bool sentRole = false;
  bool sentText = false;
  json::Object common;
};
} // namespace buddy::server::httpv2
#endif

//===- Capabilities.cpp - Discover and validate versioned operations -----===//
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

#include "buddy/runtime/server/Capabilities.h"

namespace buddy::runtime::v2 {

Capabilities::Capabilities(const json::Object &description) {
  if (auto *limit = description.get("max_concurrency")) {
    auto n = limit->getAsUINT64();
    require(n && *n && *n <= UINT32_MAX, "invalid max_concurrency");
    concurrency = *n;
  }
  auto *declared = description.getObject("operations");
  require(declared, "missing operations");
  for (const auto &entry : *declared) {
    StringRef name = entry.first;
    auto *spec = entry.second.getAsObject();
    require(spec, name.str() + ": expected operation declaration");
    if (name != completion && name != chat && name != status &&
        name != describe) {
      require(!flag(*spec, "required"),
              name.str() + ": unknown required operation");
      continue;
    }
    try {
      Operation op{};
      op.streaming = flag(*spec, "streaming");
      if (name == completion || name == chat) {
        auto *input = spec->getArray("input");
        require(input && !input->empty(), "missing input modalities");
        for (const auto &value : *input) {
          auto modality = value.getAsString();
          require(modality && !modality->empty(), "invalid input modality");
          op.inputs.insert(modality->str());
        }
        require(op.inputs.count("text") ||
                    (name == chat && op.inputs.count("image")),
                "input has no compatible modality");
        op.parameters = compileRules(options(*spec, "parameters"), false);
        op.extensions = compileRules(options(*spec, "extensions"), true);
      } else {
        require(!op.streaming && options(*spec, "parameters").empty() &&
                    options(*spec, "extensions").empty(),
                "invalid management declaration");
      }
      operations.emplace(name.str(), std::move(op));
    } catch (const Error &e) {
      throw Error(e.code, name.str() + ": " + e.what());
    }
  }
}

json::Object Capabilities::validate(const BuddyRequestV2 &request) const {
  auto name = operation(&request);
  auto it = operations.find(name.str());
  support(name == describe || it != operations.end(),
          "unsupported operation " + name.str());
  auto body =
      metadata(request.payload,
               it == operations.end() ? nullptr : &it->second.extensions);
  if (name == describe || name == status) {
    require(body.empty(), "expected empty management request");
    return body;
  }
  const auto &op = it->second;
  for (const auto &item : body) {
    StringRef key = item.first;
    support(key == (name == chat ? "messages" : "prompt") || key == "stream" ||
                key == "generation" || key == "extensions",
            "unknown field " + key.str());
  }
  support(!flag(body, "stream") || op.streaming, "streaming unavailable");
  if (name == chat) {
    validateMessages(body, *request.payload, op.inputs.count("text"),
                     op.inputs.count("image"));
  } else {
    support(op.inputs.count("text"), "text input unavailable");
    require(body.getString("prompt").has_value(), "missing or invalid prompt");
  }
  validateOptions(op.parameters, options(body, "generation"));
  validateOptions(op.extensions, options(body, "extensions"));
  return body;
}
} // namespace buddy::runtime::v2

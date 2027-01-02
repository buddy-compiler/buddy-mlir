//===- HttpJsonV2.cpp - Text request mapping and discovery ----------------===//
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
namespace {
namespace v2 = runtime::v2;
using Operation = v2::Capabilities::Operation;

bool publicOption(StringRef key) {
  return key == "temperature" || key == "top_p" || key == "seed" ||
         key == "stop";
}

bool buddyOption(StringRef key) {
  return key == "max_new_tokens" || key == "top_k" || key == "min_p" ||
         key == "repeat_penalty" || key == "repeat_last_n" ||
         key == "stop_token_ids";
}

bool textOperation(const Operation *op) {
  return op && op->inputs.count("text");
}

// Public budget aliases have a narrower domain than buddy.max_new_tokens.
void publicBudget(json::Object &parameters, json::Array &aliases,
                  json::Object rule, bool chat) {
  if (auto max = rule.getNumber("maximum"); max && *max < 1)
    return;
  if (rule.getNumber("minimum").value_or(-1) < 1)
    rule["minimum"] = 1;
  if (auto *choices = rule.getArray("enum")) {
    json::Array positive;
    for (const auto &value : *choices)
      if (*value.getAsNumber() >= 1)
        positive.push_back(value);
    if (positive.empty())
      return;
    *choices = std::move(positive);
  }
  auto addAlias = [&](StringRef name) {
    aliases.push_back(name);
    parameters[name] = json::Object(rule);
  };
  addAlias("max_tokens");
  if (chat)
    addAlias("max_completion_tokens");
}

json::Object endpoint(const Operation &op, const json::Object &spec,
                      bool chat) {
  json::Object result{{"input", json::Array{"text"}},
                      {"streaming", op.streaming}};
  json::Object parameters, buddy;
  for (const auto &entry : v2::options(spec, "parameters")) {
    StringRef key = entry.first;
    if (publicOption(key))
      parameters[key] = entry.second;
    if (buddyOption(key))
      buddy[key] = entry.second;
  }
  if (auto *rule = buddy.getObject("max_new_tokens")) {
    // One generation option may be supplied under several HTTP names.
    // Requiredness applies to the group, never to each alias independently.
    bool required = v2::flag(*rule, "required");
    rule->erase("required");
    json::Array aliases;
    publicBudget(parameters, aliases, *rule, chat);
    aliases.push_back("buddy.max_new_tokens");
    result["budget"] = json::Object{{"aliases", std::move(aliases)},
                                    {"required", required},
                                    {"mutually_exclusive", true}};
  }
  buddy["extensions"] = json::Object(v2::options(spec, "extensions"));
  result["parameters"] = std::move(parameters);
  result["buddy"] = std::move(buddy);
  return result;
}

[[noreturn]] void invalid(const std::string &path) {
  throw Error{400, "invalid_argument", "Missing or invalid parameter: " + path,
              path};
}

[[noreturn]] void unsupported(const std::string &path) {
  throw Error{400, "unsupported_parameter", "Unsupported parameter: " + path,
              path};
}

const json::Object &object(const json::Object &parent, StringRef name,
                           StringRef prefix = {}) {
  static const json::Object empty;
  if (!parent.get(name))
    return empty;
  auto *child = parent.getObject(name);
  if (!child)
    invalid(prefix.str() + name.str());
  return *child;
}

bool boolean(const json::Object &parent, StringRef key, StringRef prefix = {}) {
  if (!parent.get(key))
    return false;
  auto value = parent.getBoolean(key);
  if (!value)
    invalid(prefix.str() + key.str());
  return *value;
}

void normalizeMessages(json::Object &body) {
  auto *messages = body.getArray("messages");
  if (!messages)
    invalid("messages");
  for (size_t i = 0; i < messages->size(); ++i) {
    const auto path = "messages[" + std::to_string(i) + "]";
    auto *message = (*messages)[i].getAsObject();
    if (!message)
      invalid(path);
    for (const auto &item : *message)
      if (item.first != "role" && item.first != "content")
        unsupported(path + "." + item.first.str());
    if (message->getString("role").value_or("").empty())
      invalid(path + ".role");
    if (auto text = message->getString("content")) {
      (*message)["content"] =
          json::Array{json::Object{{"type", "text"}, {"text", text->str()}}};
      continue;
    }
    auto *blocks = message->getArray("content");
    if (!blocks)
      invalid(path + ".content");
    for (size_t j = 0; j < blocks->size(); ++j) {
      auto field = path + ".content[" + std::to_string(j) + "]";
      auto *block = (*blocks)[j].getAsObject();
      if (!block)
        invalid(field);
      if (block->getString("type") != "text")
        invalid(field + ".type");
      for (const auto &item : *block)
        if (item.first != "type" && item.first != "text")
          unsupported(field + "." + item.first.str());
      if (!block->getString("text"))
        invalid(field + ".text");
    }
  }
}

json::Object parse(StringRef bytes, const Operation *op) {
  // Validate inexact decimals using the original HTTP spelling, including
  // array elements. Exact integers have already been restored as integers.
  try {
    return v2::parseObject(
        bytes, nullptr,
        [&](StringRef group, StringRef key, v2::NumberIssue issue) {
          if (issue == v2::NumberIssue::OutOfRange) {
            if (group.empty())
              invalid(key.str());
            if (group == "extensions")
              invalid("buddy.extensions." + key.str());
            invalid(group.str() + "." + key.str());
          }
          if (group.empty() &&
              (key == "n" || key == "max_tokens" ||
               key == "max_completion_tokens" || key == "seed"))
            invalid(key.str());
          if (group == "buddy" && buddyOption(key) &&
              v2::standardRules().at(key.str()).type != "number")
            invalid("buddy." + key.str());
          if (group == "extensions" && op) {
            auto it = op->extensions.find(key.str());
            if (it != op->extensions.end() && it->second.type != "number")
              invalid("buddy.extensions." + key.str());
          }
        });
  } catch (const v2::Error &) {
    throw Error{400, "invalid_argument", "Expected a valid JSON object"};
  }
}

void checkOptions(const v2::Rules &rules, const json::Object &values,
                  bool extensions, const std::string &budget = {}) {
  std::string field;
  try {
    v2::validateOptions(rules, values, &field);
  } catch (const v2::Error &e) {
    if (extensions)
      field = "buddy.extensions." + field;
    else if (field == "max_new_tokens" && !budget.empty())
      field = budget;
    else if (buddyOption(field))
      field = "buddy." + field;
    if (e.code == BUDDY_STATUS_NOT_SUPPORTED_V2)
      unsupported(field);
    invalid(field);
  }
}

} // namespace

Model::Model(const std::string &name, const json::Object &description)
    : name(name), capabilities(description) {
  json::Object item{{"id", name},
                    {"object", "model"},
                    {"created", std::time(nullptr)},
                    {"owned_by", "buddy"}};
  modelsJson = v2::serialize(
      json::Object{{"object", "list"}, {"data", json::Array{std::move(item)}}});
  json::Object endpoints;
  for (auto operation : {v2::completion, v2::chat}) {
    auto *op = capabilities.find(operation);
    if (!textOperation(op))
      continue;
    bool chat = operation == v2::chat;
    const auto *spec =
        description.getObject("operations")->getObject(operation);
    endpoints[chat ? chatPath : completionsPath] = endpoint(*op, *spec, chat);
  }
  capabilitiesJson = v2::serialize(
      json::Object{{"model", name},
                   {"max_concurrency", capabilities.maxConcurrency()},
                   {"endpoints", std::move(endpoints)}});
}

Generation decode(const Model &model, bool chat, StringRef bytes) {
  const auto operation = chat ? v2::chat : v2::completion;
  const auto *op = model.capabilities.find(operation);
  auto body = parse(bytes, op);
  auto name = body.getString("model");
  if (!name || name->empty())
    invalid("model");
  if (*name != model.name)
    throw Error{404, "model_not_found", "Unknown model", "model"};
  if (!textOperation(op))
    throw Error{400, "unsupported_operation", "Text operation unavailable"};

  const auto &buddy = object(body, "buddy");
  const bool stream = boolean(body, "stream");
  if (stream && !op->streaming)
    throw Error{400, "unsupported_streaming", "Streaming unavailable",
                "stream"};
  if (!stream && body.get("stream_options"))
    invalid("stream_options");
  if (!stream && buddy.get("include_token_id"))
    invalid("buddy.include_token_id");
  const auto &options = object(body, "stream_options");
  for (const auto &item : options)
    if (item.first != "include_usage")
      unsupported("stream_options." + item.first.str());
  bool usage = boolean(options, "include_usage", "stream_options.");
  bool tokenId = boolean(buddy, "include_token_id", "buddy.");
  if (auto *n = body.get("n"); n && n->getAsUINT64() != 1)
    invalid("n");

  json::Object payload, generation;
  const StringRef input = chat ? "messages" : "prompt";
  for (const auto &item : body) {
    StringRef key = item.first;
    if (publicOption(key)) {
      if (key == "stop" && item.second.getAsString())
        generation[key] = json::Array{item.second};
      else
        generation[key] = item.second;
    } else if (key != input && key != "model" && key != "n" && key != "buddy" &&
               key != "stream" && key != "stream_options" &&
               key != "max_tokens" && !(chat && key == "max_completion_tokens"))
      unsupported(key.str());
  }
  std::string budget;
  for (StringRef key : {"max_tokens", "max_completion_tokens"}) {
    if (auto *value = body.get(key)) {
      if (!budget.empty() || !value->getAsUINT64().value_or(0))
        invalid(key.str());
      budget = key.str();
      generation["max_new_tokens"] = *value;
    }
  }
  for (const auto &item : buddy) {
    StringRef key = item.first;
    if (key == "extensions" || key == "include_token_id")
      continue;
    if (!buddyOption(key))
      unsupported("buddy." + key.str());
    if (key == "max_new_tokens" && !budget.empty())
      invalid("buddy.max_new_tokens");
    generation[key] = item.second;
  }

  if (chat)
    normalizeMessages(body);
  else if (!body.getString(input))
    invalid("prompt");

  // Use the very same compiled constraints as invoke, before sending SSE
  // headers or reserving an execution slot. Do not synthesize defaults.
  const auto &extensions = object(buddy, "extensions", "buddy.");
  checkOptions(op->parameters, generation, false, budget);
  checkOptions(op->extensions, extensions, true);
  payload[input] = std::move(*body.get(input));
  if (body.get("stream"))
    payload["stream"] = stream;
  if (!generation.empty())
    payload["generation"] = std::move(generation);
  if (buddy.get("extensions"))
    payload["extensions"] = json::Object(extensions);
  return {operation, v2::serialize(std::move(payload)), stream, usage, tokenId};
}
} // namespace buddy::server::httpv2

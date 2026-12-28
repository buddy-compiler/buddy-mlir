//===- RegistryTest.cpp - Compare frozen declarations and dispatch -------===//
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

#include "TestSupport.h"

using namespace buddy::runtime::v2;
using buddy::server::ServerModelV2;

static void checkIntegerEnum(const char *plugin, std::string literal,
                             std::string canonical, std::string neighbor,
                             bool fromDouble = false) {
  auto config =
      fromDouble ? R"({"double_id":true})"
                 : R"({"id_rule":{"type":"integer","enum":[)" + literal + "]}}";
  ServerModelV2 model(plugin, payload(config));
  auto describe = model.invoke(request(payload(), "buddy.describe@1"));
  CHECK_V2(describe.status == BUDDY_STATUS_OK_V2);
  auto snapshot = parseObject(describe.metadata);
  const auto &op = options(options(snapshot, "operations"), completion);
  auto *choices =
      options(options(op, "extensions"), "custom_id").getArray("enum");
  CHECK_V2(choices && choices->size() == 1 &&
           serialize((*choices)[0]) == canonical);
  auto invoke = [&](const std::string &id) {
    auto raw = R"({"prompt":"x","extensions":{"custom_id":)" + id + "}}";
    return model.invoke(request(payload(raw))).status;
  };
  CHECK_V2(invoke(literal) == BUDDY_STATUS_OK_V2);
  CHECK_V2(invoke(canonical) == BUDDY_STATUS_OK_V2);
  CHECK_V2(invoke(neighbor) == BUDDY_STATUS_INVALID_ARGUMENT_V2);
}

int main(int argc, char **argv) {
  CHECK_V2(argc == 2);
  for (auto literal : {"9223372036854775808", "9223372036854775808.0",
                       "9.223372036854775808e18"})
    checkIntegerEnum(argv[1], literal, "9223372036854775808",
                     "9223372036854775809");
  checkIntegerEnum(argv[1], "-9223372036854775808.0", "-9223372036854775808",
                   "-9223372036854775807");
  checkIntegerEnum(argv[1], "9223372036854775808.0", "9223372036854775808",
                   "9223372036854775809", true);
  ServerModelV2 full(argv[1], payload());
  ServerModelV2 limited(argv[1], payload(R"({"status_only":true})"));
  auto original = full.description();
  CHECK_V2(options(parseObject(original), "operations").size() == 2);
  CHECK_V2(full.maxConcurrency() == 2 && limited.maxConcurrency() == 1);
  CHECK_V2(!options(parseObject(limited.description()), "operations")
                .get(completion));
  auto body = payload(R"({"prompt":"abc"})");
  CHECK_V2(limited.invoke(request(body)).status ==
           BUDDY_STATUS_NOT_SUPPORTED_V2);
  for (auto *model : {&full, &limited}) {
    auto info = model->invoke(request(payload(), "buddy.status@1"));
    CHECK_V2(info.status == BUDDY_STATUS_OK_V2);
    CHECK_V2(parseObject(info.metadata).getString("state") == "ready");
    CHECK_V2(model->invoke(request(body, "buddy.completion@2")).status ==
             BUDDY_STATUS_NOT_SUPPORTED_V2);
  }
  auto output = parseObject(full.invoke(request(body)).metadata);
  CHECK_V2(output.getInteger("budget") == 23 &&
           output.getString("content") == "abc");
  body = payload(
      R"({"prompt":"x","generation":{"max_new_tokens":0},"extensions":{"private_value":8}})");
  output = parseObject(full.invoke(request(body)).metadata);
  CHECK_V2(output.getInteger("budget") == 0 &&
           output.getInteger("private") == 8);
  auto maximum = payload(
      R"({"prompt":"x","extensions":{"private_value":9223372036854775807}})");
  CHECK_V2(parseObject(full.invoke(request(maximum)).metadata)
               .getInteger("private") == INT64_MAX);
  auto overflow = payload(
      R"({"prompt":"x","extensions":{"private_value":9223372036854775808}})");
  CHECK_V2(full.invoke(request(overflow)).status ==
           BUDDY_STATUS_INVALID_ARGUMENT_V2);
  CHECK_V2(full.description() == original);
  try {
    ServerModelV2 duplicate(argv[1], payload(R"({"duplicate":true})"));
  } catch (const std::runtime_error &e) {
    CHECK_V2(std::string(e.what()).find("duplicate handler") !=
             std::string::npos);
    return 0;
  }
  CHECK_V2(false);
}

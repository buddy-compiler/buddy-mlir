//===- RegistryPlugin.cpp - Artifact-dependent operation registration ----===//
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

#include "buddy/runtime/server/PluginAdapter.h"

#include <cstdlib>
using namespace buddy::runtime::v2;

namespace {
void configure(Registry &registry, const json::Object &config,
               const BuddyPayloadV2 &) {
  registry.add(status, {},
               [](Call &) { return json::Object{{"state", "ready"}}; });
  if (flag(config, "duplicate"))
    registry.add(status, {}, [](Call &) { return json::Object{}; });
  if (flag(config, "status_only"))
    return;
  registry.setMaxConcurrency(2);
  auto declaration =
      parseObject(R"({"input":["text"],"parameters":{"max_new_tokens":{}},
      "extensions":{"private_value":{"type":"integer","maximum":9223372036854775807}}})");
  if (auto rule = config.getObject("id_rule"))
    (*declaration.getObject("extensions"))["custom_id"] = json::Object(*rule);
  if (flag(config, "double_id"))
    (*declaration.getObject("extensions"))["custom_id"] =
        json::Object{{"type", "integer"}, {"enum", json::Array{0x1p63}}};
  registry.add(completion, std::move(declaration), [](Call &call) {
    const auto &gen = options(call.body, "generation");
    const auto &ext = options(call.body, "extensions");
    auto privateValue = ext.getInteger("private_value");
    require(!ext.get("private_value") || privateValue,
            "private_value outside int64 range");
    return json::Object{
        {"content", call.body.getString("prompt")->str()},
        {"finish_reason", "length"},
        {"usage", json::Object{{"prompt_tokens", 1},
                               {"completion_tokens", 1},
                               {"total_tokens", 2}}},
        {"budget", gen.getInteger("max_new_tokens").value_or(23)},
        {"private", privateValue.value_or(0)}};
  });
}
} // namespace
extern "C" const BuddyServerModelDescriptorV2 *
buddy_server_model_descriptor_v2() {
  if (std::getenv("BUDDY_TEST_BROKEN_V2"))
    return nullptr;
  return descriptor<configure>();
}

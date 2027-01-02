//===- Protocol.h - Shared JSON and payload checks for server ABI V2 -----===//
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

#ifndef BUDDY_RUNTIME_SERVER_PROTOCOL_H
#define BUDDY_RUNTIME_SERVER_PROTOCOL_H

#include "buddy/runtime/core/ServerModelABIV2.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/JSON.h"
#include <map>
#include <stdexcept>

namespace buddy::runtime::v2 {
namespace json = llvm::json;
using llvm::StringRef;

inline constexpr StringRef describe = "buddy.describe@1";
inline constexpr StringRef status = "buddy.status@1";
inline constexpr StringRef chat = "buddy.chat@1";
inline constexpr StringRef completion = "buddy.completion@1";

struct Error : std::runtime_error {
  Error(uint32_t code, const std::string &message)
      : std::runtime_error(message), code(code) {}
  uint32_t code;
};

inline void require(bool condition, const std::string &message) {
  if (!condition)
    throw Error(BUDDY_STATUS_INVALID_ARGUMENT_V2, message);
}

inline void support(bool condition, const std::string &message) {
  if (!condition)
    throw Error(BUDDY_STATUS_NOT_SUPPORTED_V2, message);
}

struct Rule {
  std::string type;
  std::optional<json::Value> minimum{}, maximum{};
  bool positive = false;
  bool required = false;
  bool floatTarget = false;
  json::Array choices{};

  void check(const json::Value &value, const std::string &path) const;
};
using Rules = std::map<std::string, Rule>;
const Rules &standardRules();
float checkedFloat(double number, StringRef key);

// C++ declarations can contain integral doubles constructed without parsing
// JSON. Store them as integers before the description is serialized.
void normalizeDeclarationIntegers(json::Value &value);
Rules compileRules(const json::Object &declarations, bool extensions);
// On failure, report the option name separately from the diagnostic.
void validateOptions(const Rules &rules, const json::Object &values,
                     std::string *field = nullptr);

uint32_t interruption(const BuddyRequestV2 &request) noexcept;
StringRef operation(const BuddyRequestV2 *request);
// Transports can report range errors at the original field and check
// inexact conversions before serialization turns 1.0000000000000001 into 1.
enum class NumberIssue { OutOfRange, RoundedToInteger };
using CheckNumber =
    llvm::function_ref<void(StringRef group, StringRef key, NumberIssue issue)>;
json::Object parseObject(StringRef bytes, const Rules *extensions = nullptr,
                         CheckNumber checkNumber = nullptr);
json::Object metadata(const BuddyPayloadV2 *payload,
                      const Rules *extensions = nullptr);
BuddyBytesV2 checkedBuffer(const BuddyPayloadV2 &payload, uint64_t index,
                           llvm::ArrayRef<uint64_t> shape = {},
                           uint64_t elementBytes = 1);
void validateMessages(const json::Object &body, const BuddyPayloadV2 &payload,
                      bool text, bool images);
void validateOutput(StringRef name, uint32_t kind, const json::Object &body);
std::string serialize(const json::Value &value);
const json::Object &options(const json::Object &parent, StringRef key);
bool flag(const json::Object &object, StringRef key);
} // namespace buddy::runtime::v2
#endif

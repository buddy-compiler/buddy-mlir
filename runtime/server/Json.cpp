//===- Json.cpp - Check V2 numeric tokens before LLVM JSON conversion ----===//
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

#include "buddy/runtime/server/Protocol.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/raw_ostream.h"

namespace buddy::runtime::v2 {
namespace {
void digits(StringRef &rest) {
  require(!rest.empty() && llvm::isDigit(rest.front()), "expected JSON digit");
  rest = rest.drop_while(llvm::isDigit);
}

struct Number {
  json::Value value;
  bool roundedToInteger = false;
  const char *rangeError = nullptr;
};

// LLVM JSON accepts strtod extensions and silently falls back to double on
// integer overflow. Check the original token while its spelling is available.
Number number(StringRef &rest) {
  StringRef start = rest;
  rest.consume_front("-");
  if (!rest.consume_front("0"))
    digits(rest);
  bool fraction = rest.consume_front(".");
  if (fraction)
    digits(rest);
  bool exponent = rest.consume_front("e") || rest.consume_front("E");
  if (exponent) {
    if (!rest.consume_front("-"))
      rest.consume_front("+");
    digits(rest);
  }
  require(rest.empty() || StringRef(" \t\r\n,]}").contains(rest.front()),
          "invalid JSON number");
  StringRef token = start.take_front(start.size() - rest.size());
  if (!fraction && !exponent) {
    int64_t i;
    if (!token.getAsInteger(10, i))
      return {i};
    uint64_t u;
    if (token.starts_with("-") || token.getAsInteger(10, u))
      return {nullptr, false, "JSON integer outside 64-bit range"};
    return {u};
  }

  // Use one conversion for validation and consumption, independent of the
  // calling thread's floating point environment.
  llvm::APFloat value(0.0);
  auto status =
      value.convertFromString(token, llvm::APFloat::rmNearestTiesToEven);
  if (!status)
    throw Error(BUDDY_STATUS_INVALID_ARGUMENT_V2,
                llvm::toString(status.takeError()));
  double n = value.convertToDouble();
  if (!value.isFinite())
    return {nullptr, false, "JSON number overflows"};
  if (value.isInteger() && n >= -0x1p63 && n < 0x1p64) {
    if (*status & llvm::APFloat::opInexact) {
      if (n == 0)
        return {nullptr, false, "JSON number underflows"};
      return {n, true};
    }
    // Preserve exact integer spellings across describe/parse round trips.
    if (n < 0x1p63)
      return {static_cast<int64_t>(n)};
    return {static_cast<uint64_t>(n)};
  }
  return {n};
}

// LLVM JSON uses strtod for decimals, which may round a second time in a
// different direction. Let it parse structure and strings with numeric
// indices, then restore the checked values. Index every number so ordinary
// input cannot collide with a marker, even when object keys are reordered.
StringRef indexNumbers(StringRef rest, std::string &indexed,
                       llvm::SmallVectorImpl<Number> &numbers,
                       bool deferRangeErrors) {
  StringRef pending = rest;
  bool quoted = false;
  while (!rest.empty()) {
    if (rest.consume_front("\"")) {
      quoted = !quoted;
    } else if (quoted && rest.consume_front("\\")) {
      require(!rest.empty(), "incomplete JSON escape");
      rest = rest.drop_front();
    } else if (!quoted && (llvm::isDigit(rest.front()) ||
                           StringRef("+-.").contains(rest.front()))) {
      indexed.append(pending.data(), pending.size() - rest.size());
      indexed += std::to_string(numbers.size());
      numbers.push_back(number(rest));
      if (numbers.back().rangeError && !deferRangeErrors)
        throw Error(BUDDY_STATUS_INVALID_ARGUMENT_V2,
                    numbers.back().rangeError);
      pending = rest;
    } else {
      rest = rest.drop_front();
    }
  }
  if (numbers.empty())
    return pending;
  indexed.append(pending.data(), pending.size());
  return indexed;
}

// The same decimal can be a valid temperature but an invalid budget.
// Check only ambiguous conversions here. The normal rules still validate
// type, range, enum membership and support after the values are restored.
bool requiresInteger(StringRef group, StringRef key, const json::Object &owner,
                     const Rules *extensions) {
  auto integerRule = [](const Rules &rules, StringRef name) {
    auto it = rules.find(name.str());
    return it != rules.end() && it->second.type != "number";
  };
  if (group == "extensions" && extensions)
    return integerRule(*extensions, key);
  if (key == "minimum" || key == "maximum" || key == "enum") {
    if (auto type = owner.getString("type"))
      return *type != "number";
    return integerRule(standardRules(), group);
  }
  if (group == "generation")
    return integerRule(standardRules(), key);
  return key == "max_concurrency";
}

struct NumberReader {
  llvm::ArrayRef<Number> numbers;
  const Rules *extensions;
  CheckNumber checkNumber;

  void restore(json::Value &value, const json::Object &owner, StringRef group,
               StringRef key) const {
    if (auto *object = value.getAsObject()) {
      for (auto &member : *object)
        restore(member.second, *object, key, member.first);
    } else if (auto *array = value.getAsArray()) {
      for (auto &item : *array)
        restore(item, owner, group, key);
    } else if (value.kind() == json::Value::Number) {
      auto index = value.getAsUINT64();
      require(index && *index < numbers.size(), "invalid JSON numeric index");
      const auto &number = numbers[*index];
      if (number.rangeError) {
        // Only defer reporting until the owning field is known. The
        // callback cannot allow an unrepresentable value through.
        if (checkNumber)
          checkNumber(group, key, NumberIssue::OutOfRange);
        throw Error(BUDDY_STATUS_INVALID_ARGUMENT_V2, number.rangeError);
      }
      if (number.roundedToInteger && checkNumber)
        checkNumber(group, key, NumberIssue::RoundedToInteger);
      else if (number.roundedToInteger)
        require(!requiresInteger(group, key, owner, extensions),
                key.str() + ": inexact integer");
      value = number.value;
    }
  }
};
} // namespace

json::Object parseObject(StringRef bytes, const Rules *extensions,
                         CheckNumber checkNumber) {
  std::string indexed;
  llvm::SmallVector<Number, 8> numbers;
  auto parsed =
      json::parse(indexNumbers(bytes, indexed, numbers, bool(checkNumber)));
  if (!parsed)
    throw Error(BUDDY_STATUS_INVALID_ARGUMENT_V2,
                llvm::toString(parsed.takeError()));
  auto *object = parsed->getAsObject();
  require(object, "expected a JSON object");
  if (!numbers.empty())
    NumberReader{numbers, extensions, checkNumber}.restore(*parsed, *object, {},
                                                           {});
  return std::move(*object);
}

std::string serialize(const json::Value &value) {
  std::string out;
  llvm::raw_string_ostream(out) << value;
  return out;
}
} // namespace buddy::runtime::v2

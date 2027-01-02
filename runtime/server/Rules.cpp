//===- Rules.cpp - Compile and apply declarative parameter rules ---------===//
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
#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <variant>

namespace buddy::runtime::v2 {
const Rules &standardRules() {
  auto floatRule = [](double min, double max, bool positive = false) {
    Rule rule{"number", min, max, positive};
    rule.floatTarget = true;
    return rule;
  };
  static const Rules rules{{"max_new_tokens", {"integer", -1, INT_MAX}},
                           {"seed", {"seed", 0, UINT32_MAX - 1}},
                           {"temperature", floatRule(-FLT_MAX, FLT_MAX)},
                           {"top_k", {"integer", INT_MIN, INT_MAX}},
                           {"top_p", floatRule(0, 1, true)},
                           {"min_p", floatRule(0, 1)},
                           {"repeat_penalty", floatRule(0, FLT_MAX, true)},
                           {"repeat_last_n", {"integer", 0, INT_MAX}},
                           {"stop", {"string_array"}},
                           {"stop_token_ids", {"integer_array"}}};
  return rules;
}

float checkedFloat(double number, StringRef key) {
  require(std::isfinite(number) && std::abs(number) <= FLT_MAX,
          key.str() + ": outside float range");
  float value = static_cast<float>(number);
  require(value != 0 || number == 0, key.str() + ": underflows float");
  return value;
}

namespace {
// Negative and nonnegative values occupy disjoint, ordered alternatives.
// LLVM JSON compares two uint64_t values via double, losing adjacent IDs.
using Integer = std::variant<int64_t, uint64_t>;
std::optional<Integer> integer(const json::Value &value) {
  if (auto exact = value.getAsUINT64())
    return Integer(*exact);
  auto n = value.getAsNumber();
  if (!n || !std::isfinite(*n) || std::trunc(*n) != *n)
    return std::nullopt;
  if (*n < 0 && *n >= -0x1p63)
    return Integer(*value.getAsInteger());
  // An integral decimal or exponent may have been parsed as a double.
  if (*n >= 0 && *n < 0x1p64)
    return Integer(static_cast<uint64_t>(*n));
  return std::nullopt;
}

bool less(const json::Value &a, const json::Value &b) {
  auto left = integer(a), right = integer(b);
  if (left && right)
    return *left < *right;
  // UINT64_MAX rounds up to 2^64, the first double above our domain.
  if (left && *b.getAsNumber() >= 0x1p64)
    return true;
  return *a.getAsNumber() < *b.getAsNumber();
}

bool equalChoice(const json::Value &a, const json::Value &b) {
  auto left = integer(a), right = integer(b);
  if (left || right)
    return left == right;
  return a == b;
}

void narrow(const json::Object &spec, StringRef key,
            std::optional<json::Value> &limit, bool lower,
            const std::string &name) {
  auto *value = spec.get(key);
  if (!value)
    return;
  auto n = value->getAsNumber();
  require(
      n && std::isfinite(*n) &&
          (!limit || (lower ? !less(*value, *limit) : !less(*limit, *value))),
      name + ": invalid or wider " + key.str());
  limit = *value;
}

Rule compile(const std::string &name, const json::Object &spec,
             bool extension) {
  Rule rule;
  if (extension) {
    auto type = spec.getString("type");
    require(type && (*type == "number" || *type == "integer" ||
                     *type == "string" || *type == "boolean" ||
                     *type == "string_array" || *type == "integer_array"),
            name + ": invalid extension type");
    rule.type = type->str();
    if (rule.type == "integer") {
      rule.minimum = INT64_MIN;
      rule.maximum = UINT64_MAX;
    }
  } else {
    rule = standardRules().at(name);
    require(!spec.get("type") || spec.getString("type") == rule.type,
            name + ": type conflict");
  }
  for (const auto &item : spec) {
    StringRef key = item.first;
    require(key == "type" || key == "required" || key == "enum" ||
                key == "minimum" || key == "maximum",
            name + ": unknown rule " + key.str());
  }
  rule.required = flag(spec, "required");
  if (spec.get("minimum") || spec.get("maximum")) {
    require(rule.type == "number" || rule.type == "integer" ||
                rule.type == "seed",
            name + ": not numeric");
    narrow(spec, "minimum", rule.minimum, true, name);
    narrow(spec, "maximum", rule.maximum, false, name);
    if (rule.minimum && rule.maximum) {
      const auto &min = *rule.minimum;
      const auto &max = *rule.maximum;
      // Fractional bounds may leave a nonempty interval with no integers.
      require(
          !less(max, min) && (!rule.positive || *max.getAsNumber() > 0) &&
              (rule.type == "number" || (integer(min) && integer(max)) ||
               std::ceil(*min.getAsNumber()) <= std::floor(*max.getAsNumber())),
          name + ": empty range");
      // If zero is excluded, only the endpoint farthest from zero needs
      // to survive conversion for the range to be usable.
      if (rule.floatTarget) {
        if (rule.positive || *min.getAsNumber() > 0)
          checkedFloat(*max.getAsNumber(), name);
        else if (*max.getAsNumber() < 0)
          checkedFloat(*min.getAsNumber(), name);
      }
    }
  }
  if (spec.get("enum")) {
    auto *choices = spec.getArray("enum");
    require(choices && !choices->empty(), name + ": empty enum");
    for (const auto &value : *choices)
      rule.check(value, name);
    rule.choices = *choices;
  }
  return rule;
}
} // namespace

void normalizeDeclarationIntegers(json::Value &value) {
  if (auto *object = value.getAsObject()) {
    for (auto &member : *object)
      normalizeDeclarationIntegers(member.second);
  } else if (auto *items = value.getAsArray()) {
    for (auto &item : *items)
      normalizeDeclarationIntegers(item);
  } else if (auto exact = integer(value)) {
    std::visit([&](auto n) { value = n; }, *exact);
  }
}

void Rule::check(const json::Value &value, const std::string &path) const {
  const auto invalid = path + ": invalid value";
  if (type == "string")
    require(value.getAsString().has_value(), invalid);
  else if (type == "boolean")
    require(value.getAsBoolean().has_value(), invalid);
  else if (type == "string_array" || type == "integer_array") {
    auto *items = value.getAsArray();
    require(items, invalid);
    for (const auto &item : *items) {
      if (type == "string_array") {
        auto s = item.getAsString();
        require(s && !s->empty(), invalid);
      } else {
        auto id = item.getAsUINT64();
        require(id && *id <= INT_MAX, invalid);
      }
    }
  } else if (type != "seed" || value.getAsString() != "random") {
    auto n = value.getAsNumber();
    require(n && std::isfinite(*n) && (!minimum || !less(value, *minimum)) &&
                (!maximum || !less(*maximum, value)) && (!positive || *n > 0) &&
                (type == "number" || integer(value)),
            invalid);
    if (floatTarget)
      checkedFloat(*n, path);
  }
  require(choices.empty() || std::any_of(choices.begin(), choices.end(),
                                         [&](const json::Value &choice) {
                                           return equalChoice(choice, value);
                                         }),
          invalid);
}

Rules compileRules(const json::Object &declarations, bool extensions) {
  Rules rules;
  for (const auto &item : declarations) {
    auto name = item.first.str();
    auto *spec = item.second.getAsObject();
    require(spec && !name.empty(), name + ": invalid declaration");
    if (!extensions && !standardRules().count(name)) {
      require(!flag(*spec, "required"), name + ": unknown required parameter");
      continue;
    }
    require(!extensions || !standardRules().count(name),
            name + ": shadows a standard parameter");
    rules.emplace(name, compile(name, *spec, extensions));
  }
  return rules;
}

void validateOptions(const Rules &rules, const json::Object &values,
                     std::string *field) {
  for (const auto &item : values) {
    auto name = item.first.str();
    if (field)
      *field = name;
    auto it = rules.find(name);
    support(it != rules.end(), "unsupported option " + name);
    it->second.check(item.second, name);
  }
  for (const auto &entry : rules) {
    if (entry.second.required && !values.get(entry.first)) {
      if (field)
        *field = entry.first;
      throw Error(BUDDY_STATUS_INVALID_ARGUMENT_V2, "missing " + entry.first);
    }
  }
}
} // namespace buddy::runtime::v2

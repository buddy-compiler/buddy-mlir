//===- TestSupport.h - V2 integration checks -----------------------------===//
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

#ifndef BUDDY_TESTS_V2_TESTSUPPORT_H
#define BUDDY_TESTS_V2_TESTSUPPORT_H
#include "ServerModelV2.h"
#include <stdexcept>
#include <string_view>

#define CHECK_V2(expr)                                                         \
  do {                                                                         \
    if (!(expr))                                                               \
      throw std::runtime_error("failed: " #expr);                              \
  } while (false)

inline BuddyStringV2 view(std::string_view text) {
  return {text.data(), text.size()};
}
inline BuddyPayloadV2 payload(std::string_view text = "{}") {
  return {sizeof(BuddyPayloadV2), view(text), nullptr, 0};
}
inline BuddyRequestV2
request(const BuddyPayloadV2 &body,
        std::string_view operation = "buddy.completion@1") {
  return {
      sizeof(BuddyRequestV2), 42, 0, view(operation), &body, nullptr, nullptr};
}
#endif

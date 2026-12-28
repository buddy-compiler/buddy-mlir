//===- PrefixesTest.cpp - Exercise short records and extended tails ------===//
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

#include "LayoutChecks.h"
#include "TestSupport.h"
#include <type_traits>

static_assert(
    std::is_same_v<decltype(BuddyRequestV2::payload), const BuddyPayloadV2 *>);
static_assert(
    std::is_same_v<decltype(BuddyEventV2::payload), const BuddyPayloadV2 *>);
static_assert(std::is_same_v<decltype(BuddyServerModelDescriptorV2::open),
                             uint32_t (*)(const BuddyPayloadV2 *,
                                          BuddyModelV2 **, BuddyErrorV2 *)>);

int main(int argc, char **argv) {
  CHECK_V2(argc == 2);
  buddy::server::ServerModelV2 model(argv[1], payload());
  auto valid = payload(R"({"prompt":"test"})");
  auto input = request(valid);
  input.isCancelled = [](void *) -> uint32_t { return 1; };
  input.structSize = BUDDY_V2_FIELD_END(BuddyRequestV2, payload);
  CHECK_V2(model.invoke(input).status == BUDDY_STATUS_OK_V2);
  --input.structSize;
  CHECK_V2(model.invoke(input).status == BUDDY_STATUS_INVALID_ARGUMENT_V2);

  struct FuturePayload {
    BuddyPayloadV2 base;
    uint64_t optional = 0;
  } extended{valid};
  extended.base.structSize = sizeof(extended);
  struct FutureRequest {
    BuddyRequestV2 base;
    uint64_t optional = 0;
  } future{request(extended.base)};
  future.base.structSize = sizeof(future);
  CHECK_V2(model.invoke(future.base).status == BUDDY_STATUS_OK_V2);
  extended.base.structSize =
      BUDDY_V2_FIELD_END(BuddyPayloadV2, bufferCount) - 1;
  CHECK_V2(model.invoke(future.base).status ==
           BUDDY_STATUS_INVALID_ARGUMENT_V2);
  for (auto malformed :
       {BuddyStringV2{nullptr, 1}, BuddyStringV2{"{}", UINT64_MAX}, view("[]"),
        view("{\"prompt\":\"\xff\"}"), view("{")}) {
    auto body = valid;
    body.metadata = malformed;
    CHECK_V2(model.invoke(request(body)).status ==
             BUDDY_STATUS_INVALID_ARGUMENT_V2);
  }
  input = request(valid);
  input.operation = {nullptr, 1};
  CHECK_V2(model.invoke(input).status == BUDDY_STATUS_INVALID_ARGUMENT_V2);
  auto bad = payload();
  bad.structSize = BUDDY_V2_FIELD_END(BuddyPayloadV2, bufferCount) - 1;
  try {
    buddy::server::ServerModelV2 invalid(argv[1], bad);
  } catch (const buddy::runtime::v2::Error &e) {
    CHECK_V2(e.code == BUDDY_STATUS_INVALID_ARGUMENT_V2);
    return 0;
  }
  CHECK_V2(false);
}

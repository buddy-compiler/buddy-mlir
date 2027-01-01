//===- ChatTest.cpp - Preserve block position, role and image ownership --===//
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

int main(int argc, char **argv) {
  CHECK_V2(argc == 2);
  ServerModelV2 flexible(argv[1], payload());
  ServerModelV2 fixed(argv[1], payload(R"({"image_first":true})"));
  ServerModelV2 text(argv[1], payload(R"({"text_only":true})"));
  uint8_t bytes[] = {7, 8};
  BuddyBytesV2 buffers[] = {{bytes, 1}, {bytes + 1, 1}};
  auto run = [&](ServerModelV2 &model, std::string blocks,
                 uint32_t expected = BUDDY_STATUS_OK_V2) {
    auto input =
        R"({"messages":[{"role":"system","content":[]},{"role":"user","content":[)" +
        blocks + R"(]},{"role":"assistant","content":[]}]})";
    auto body = payload(input);
    body.buffers = buffers;
    body.bufferCount = 2;
    auto result = model.invoke(request(body, "buddy.chat@1"));
    CHECK_V2(result.status == expected);
    return expected == BUDDY_STATUS_OK_V2
               ? parseObject(result.metadata).getString("rendered")->str()
               : "";
  };
  std::string image = R"({"type":"image","buffer":0,"mime_type":"image/png"})";
  std::string word = R"({"type":"text","text":"abc"})";
  auto first = image + "," + word;
  auto last = word + "," + image;
  CHECK_V2(run(flexible, first) == "[system][user]<7>abc[assistant]");
  CHECK_V2(run(flexible, last) == "[system][user]abc<7>[assistant]");
  CHECK_V2(run(flexible, word + "," + image +
                             R"(,{"type":"image","buffer":1},)" + word) ==
           "[system][user]abc<7><8>abc[assistant]");
  CHECK_V2(run(fixed, first) == "[system][user]<7>abc[assistant]");
  run(fixed, last, BUDDY_STATUS_NOT_SUPPORTED_V2);
  run(text, first, BUDDY_STATUS_NOT_SUPPORTED_V2);
  for (auto invalid :
       {R"({"type":"image","buffer":2})", R"({"type":"image","buffer":-1})",
        R"({"type":"image","buffer":0.5})", R"({"type":"text","text":1})"})
    run(fixed, invalid, BUDDY_STATUS_INVALID_ARGUMENT_V2);
  auto count = [](ServerModelV2 &model) {
    return parseObject(
               model.invoke(request(payload(), "buddy.status@1")).metadata)
        .getInteger("executions");
  };
  CHECK_V2(count(fixed) == 1 && count(text) == 0);
  BuddyPayloadV2 body{sizeof(body), view("{}"), buffers, 2};
  CHECK_V2(checkedBuffer(body, 1, {1, 1}, 1).data == bytes + 1);
  for (uint64_t size : {uint64_t{2}, UINT64_MAX}) {
    try {
      checkedBuffer(body, 0, {size, 2}, 2);
      CHECK_V2(false);
    } catch (const Error &e) {
      CHECK_V2(e.code == BUDDY_STATUS_INVALID_ARGUMENT_V2);
    }
  }
}

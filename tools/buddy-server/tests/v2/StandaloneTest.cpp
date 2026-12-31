//===- StandaloneTest.cpp - Fixed host loading a separate C library ------===//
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
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <type_traits>

using buddy::server::ServerModelV2;

static_assert(
    std::is_same_v<decltype(BuddyEventV2::payload), const BuddyPayloadV2 *>);

int main(int argc, char **argv) {
  CHECK_V2(argc == 4);
  std::cout << "Loading C plugin " << argv[1] << std::endl;
  setenv("BUDDY_TEST_TRACE", argv[3], 1);
  auto run = [&](const char *mode, const std::string &expected,
                 bool success = false) {
    std::ofstream{argv[3]};
    setenv("BUDDY_TEST_FAULT", mode, 1);
    bool opened = false;
    try {
      ServerModelV2 model(std::string(mode) == "missing" ? argv[2] : argv[1],
                          payload());
      opened = true;
      CHECK_V2(model.description().find("buddy.completion@1") !=
               std::string::npos);
      auto input = payload(R"({"prompt":"hi"})");
      auto result = model.invoke(request(input));
      CHECK_V2(result.status == BUDDY_STATUS_OK_V2);
      CHECK_V2(
          result.metadata ==
          R"({"content":"C","finish_reason":"length","usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}})");
    } catch (const std::runtime_error &e) {
      if (opened || success)
        throw;
    }
    CHECK_V2(opened == success);
    std::string actual;
    std::ifstream(argv[3]) >> actual;
    CHECK_V2(actual == expected);
  };
  for (auto mode : {"missing", "null", "short", "version", "no-open",
                    "no-invoke", "no-close"})
    run(mode, "");
  run("open", "O");
  run("handle", "O");
  run("describe", "ODC");
  run("no-final", "ODC");
  run("extended", "ODIC", true);
  run("success", "ODIC", true);
}

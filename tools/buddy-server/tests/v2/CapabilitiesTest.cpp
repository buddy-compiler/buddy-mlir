//===- CapabilitiesTest.cpp - Validate model declarations ---------------===//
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

using buddy::server::ServerModelV2;
using namespace buddy::runtime::v2;

static void declare(const std::string &fields) {
  auto description =
      R"({"operations":{"buddy.completion@1":{"input":["text"],)" + fields +
      "}}}";
  setenv("BUDDY_TEST_DESCRIPTION", description.c_str(), 1);
}

static void checkIntegerRules(const char *plugin, const char *log) {
  auto setRule = [](const std::string &constraints) {
    declare(R"("extensions":{"custom_id":{"type":"integer",)" + constraints +
            "}}");
  };
  setRule(R"("minimum":9007199254740993,"maximum":9007199254740992)");
  try {
    ServerModelV2 conflict(plugin, payload());
    CHECK_V2(false);
  } catch (const Error &e) {
    CHECK_V2(std::string(e.what()).find("custom_id") != std::string::npos);
  }

  setenv("BUDDY_TEST_TRACE", log, 1);
  auto check = [&](const std::string &rule, const std::string &accepted,
                   const std::string &rejected) {
    setRule(rule);
    std::ofstream{log};
    {
      ServerModelV2 model(plugin, payload());
      auto invoke = [&](const std::string &id) {
        auto raw = R"({"prompt":"x","extensions":{"custom_id":)" + id + "}}";
        return model.invoke(request(payload(raw))).status;
      };
      CHECK_V2(invoke(accepted) == BUDDY_STATUS_OK_V2);
      CHECK_V2(invoke(rejected) == BUDDY_STATUS_INVALID_ARGUMENT_V2);
    }
    std::string events;
    std::ifstream(log) >> events;
    CHECK_V2(events == "ODIC");
  };
  check(R"("maximum":9007199254740992)", "9007199254740992",
        "9007199254740993");
  check(R"("minimum":-9007199254740992)", "-9007199254740992",
        "-9007199254740993");
  check(R"("enum":[9223372036854775808])", "9223372036854775808",
        "9223372036854775809");
  check(R"("minimum":18446744073709551615)", "18446744073709551615",
        "18446744073709551614");
  check(R"("maximum":-9223372036854775808)", "-9223372036854775808",
        "-9223372036854775807");
  check(R"("minimum":-0.5,"maximum":0.5)", "0", "1");
  check(R"("minimum":-9223372036854775808)", "0", "-9223372036854775809");
  check(R"("enum":[9007199254740992])", "9007199254740992",
        "9007199254740993.0");
  check(R"("minimum":-2)", "1", "1.0000000000000001");
  check(R"("minimum":-2)", "-1", "-0.99999999999999999");
  unsetenv("BUDDY_TEST_TRACE");
}

int main(int argc, char **argv) {
  CHECK_V2(argc == 3);
  checkIntegerRules(argv[1], argv[2]);
  // Malformed JSON fails during delivery of describe, before rule compilation.
  for (
      auto bad :
      {R"({"operations":{},"max_concurrency":01})",
       R"({"operations":{},"max_concurrency":1.0000000000000001})",
       R"({"operations":{"buddy.completion@1":{"input":["text"],"parameters":{"top_k":{"enum":[1.0000000000000001]}}}}})",
       R"({"operations":{"buddy.completion@1":{"input":["text"],"extensions":{"id":{"type":"integer","maximum":1.0000000000000001}}}}})"}) {
    setenv("BUDDY_TEST_DESCRIPTION", bad, 1);
    try {
      ServerModelV2 invalid(argv[1], payload());
      CHECK_V2(false);
    } catch (const std::runtime_error &e) {
      CHECK_V2(StringRef(e.what()).starts_with("V2 describe failed"));
    }
  }
  for (auto bad :
       {R"({"operations":{},"max_concurrency":0})",
        R"({"operations":{},"max_concurrency":4294967296})",
        R"({"operations":{"buddy.completion@1":{"input":["image"]}}})",
        R"({"operations":{"future@2":{"required":true}}})"}) {
    setenv("BUDDY_TEST_DESCRIPTION", bad, 1);
    try {
      ServerModelV2 invalid(argv[1], payload());
      CHECK_V2(false);
    } catch (const Error &e) {
      CHECK_V2(e.code == BUDDY_STATUS_INVALID_ARGUMENT_V2);
    }
  }
  for (
      auto fields :
      {R"("parameters":{"top_p":{"maximum":0}})",
       R"("parameters":{"top_p":{"required":true,"enum":[1e-60]}})",
       R"("parameters":{"top_p":{"maximum":1e-60}})",
       R"("parameters":{"repeat_penalty":{"enum":[1,1e-60]}})",
       R"("parameters":{"min_p":{"minimum":1e-61,"maximum":1e-60}})",
       R"("parameters":{"temperature":{"minimum":-1e-60,"maximum":-1e-61}})",
       R"("parameters":{"max_new_tokens":{"minimum":-2}})",
       R"("parameters":{"top_k":{"minimum":0.2,"maximum":0.5}})",
       R"("parameters":{"top_k":{"enum":[0],"minimum":1}})",
       R"("parameters":{"seed":{"type":"string"}})",
       R"("parameters":{"future":{"required":true}})",
       R"("extensions":{"vendor":{}})",
       R"("extensions":{"id":{"type":"integer","maximum":18446744073709551616.0}})",
       R"("extensions":{"seed":{"type":"integer"}})"}) {
    declare(fields);
    try {
      ServerModelV2 invalid(argv[1], payload());
      CHECK_V2(false);
    } catch (const Error &e) {
      CHECK_V2(std::string(e.what()).find("buddy.completion@1") !=
               std::string::npos);
    }
  }
  // A range can still allow zero or a nonzero subnormal. Private numbers
  // need not fit the sampler's float type.
  declare(R"("parameters":{"min_p":{"maximum":1e-60},
                           "top_p":{"minimum":1e-60,"maximum":1e-45},
                           "temperature":{"minimum":-1e-60,"maximum":1e-60}},
             "extensions":{"rate":{"type":"number","enum":[1e-60]}})");
  {
    ServerModelV2 model(argv[1], payload());
    auto valid = payload(R"({"prompt":"x",
        "generation":{"min_p":0,"top_p":1e-45,"temperature":0},
        "extensions":{"rate":1e-60}})");
    CHECK_V2(model.invoke(request(valid)).status == BUDDY_STATUS_OK_V2);
    auto tiny = payload(R"({"prompt":"x","generation":{"top_p":1e-60}})");
    CHECK_V2(model.invoke(request(tiny)).status ==
             BUDDY_STATUS_INVALID_ARGUMENT_V2);
  }
  declare(R"("parameters":{"temperature":{"enum":[1.0000000000000001]}},
             "extensions":{"rate":{"type":"number","minimum":0.99999999999999999}})");
  {
    ServerModelV2 model(argv[1], payload());
    auto input = payload(
        R"({"prompt":"x","generation":{"temperature":1},"extensions":{"rate":1}})");
    CHECK_V2(model.invoke(request(input)).status == BUDDY_STATUS_OK_V2);
  }
  declare(
      R"("parameters":{"max_new_tokens":{"maximum":4},"future":{},"stop":{}},
             "extensions":{"custom_sampling":{"type":"number","minimum":0,"maximum":1},
                           "mode":{"type":"string","enum":["fast","full"]}})");
  setenv("BUDDY_TEST_TRACE", argv[2], 1);
  std::ofstream{argv[2]};
  {
    ServerModelV2 model(argv[1], payload());
    CHECK_V2(model.maxConcurrency() == 1);
    auto cached = model.invoke(request(payload(), "buddy.describe@1"));
    CHECK_V2(cached.status == BUDDY_STATUS_OK_V2 &&
             cached.metadata == model.description());
    auto check = [&](std::string fields, uint32_t code) {
      auto input = R"({"prompt":"x",)" + fields + "}";
      CHECK_V2(model.invoke(request(payload(input))).status == code);
    };
    check(R"("generation":{})", BUDDY_STATUS_OK_V2);
    check(R"("generation":{"max_new_tokens":0,"stop":[]})", BUDDY_STATUS_OK_V2);
    check(R"("extensions":{"custom_sampling":0.8,"mode":"fast"})",
          BUDDY_STATUS_OK_V2);
    check(R"("extensions":{"custom_sampling":0.99999999999999999})",
          BUDDY_STATUS_OK_V2);
    for (auto fields :
         {R"("generation":{"seed":0})", R"("generation":{"stop_token_ids":[]})",
          R"("generation":{"future":1})", R"("extensions":{"unknown":true})",
          R"("stream":true)", R"("custom_sampling":1)"})
      check(fields, BUDDY_STATUS_NOT_SUPPORTED_V2);
    for (auto fields :
         {R"("generation":{"max_new_tokens":5})",
          R"("generation":{"max_new_tokens":-2})",
          R"("g\u0065neration":{"max_new_tok\u0065ns":1.0000000000000001})",
          R"("generation":{"stop":[""]})", R"("generation":null)",
          R"("stream":0)", R"("extensions":{"mode":"bad"})",
          R"("extensions":{"custom_sampling":2})"})
      check(fields, BUDDY_STATUS_INVALID_ARGUMENT_V2);
    auto input = payload(R"({"prompt":"x"})");
    input.bufferCount = 1;
    CHECK_V2(model.invoke(request(input)).status ==
             BUDDY_STATUS_INVALID_ARGUMENT_V2);
    BuddyBytesV2 bytes{nullptr, 1};
    input.buffers = &bytes;
    CHECK_V2(model.invoke(request(input)).status ==
             BUDDY_STATUS_INVALID_ARGUMENT_V2);
    input.bufferCount = UINT64_MAX;
    CHECK_V2(model.invoke(request(input)).status ==
             BUDDY_STATUS_INVALID_ARGUMENT_V2);
  }
  std::string trace;
  std::ifstream(argv[2]) >> trace;
  CHECK_V2(trace == "ODIIIIC");
  declare(R"("extensions":{"x":{"type":"boolean","required":true}})");
  ServerModelV2 required(argv[1], payload());
  CHECK_V2(required.invoke(request(payload(R"({"prompt":""})"))).status ==
           BUDDY_STATUS_INVALID_ARGUMENT_V2);
  CHECK_V2(
      required
          .invoke(request(payload(R"({"prompt":"","extensions":{"x":false}})")))
          .status == BUDDY_STATUS_OK_V2);
}

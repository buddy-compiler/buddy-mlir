//===- Capabilities.h - Frozen per-instance operation constraints --------===//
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

#ifndef BUDDY_RUNTIME_SERVER_CAPABILITIES_H
#define BUDDY_RUNTIME_SERVER_CAPABILITIES_H

#include "buddy/runtime/server/Protocol.h"
#include <map>
#include <set>

namespace buddy::runtime::v2 {

class Capabilities {
public:
  explicit Capabilities(const json::Object &description);
  uint32_t maxConcurrency() const { return concurrency; }
  // Preserve omission. Handlers consume the original JSON, including explicit
  // zeroes and empty arrays, after generic checks succeed.
  json::Object validate(const BuddyRequestV2 &request) const;

  struct Operation {
    bool streaming;
    std::set<std::string> inputs;
    Rules parameters, extensions;
  };
  const Operation *find(StringRef name) const {
    auto it = operations.find(name.str());
    return it == operations.end() ? nullptr : &it->second;
  }

private:
  std::map<std::string, Operation> operations;
  uint32_t concurrency = 1;
};

} // namespace buddy::runtime::v2
#endif

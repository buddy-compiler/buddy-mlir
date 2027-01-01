//===- ServerModelLibrary.h - Select one deployment ABI ------------------===//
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

#ifndef BUDDY_SERVER_SERVERMODELLIBRARY_H
#define BUDDY_SERVER_SERVERMODELLIBRARY_H

#include <memory>
#include <string>

namespace buddy::server {
enum class ServerABI { V1 = 1, V2 = 2 };

class ServerModelLibrary {
public:
  ServerModelLibrary(const std::string &path, ServerABI version);
  void *entry() const { return symbol; }

private:
  std::unique_ptr<void, int (*)(void *)> library;
  void *symbol = nullptr;
};
} // namespace buddy::server
#endif

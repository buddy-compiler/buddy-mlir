//===- BuddyServerApp.h - Buddy model HTTP server application ---*- C++ -*-===//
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

#ifndef BUDDY_TOOLS_BUDDY_SERVER_BUDDYSERVERAPP_H
#define BUDDY_TOOLS_BUDDY_SERVER_BUDDYSERVERAPP_H

#include <string>

namespace buddy::server {

struct BuddyServerOptions {
  int abiVersion = 1;
  std::string modelPath;
  std::string modelType;
  std::string host = "127.0.0.1";
  int port = 8080;
  int writeTimeout = 30;
  std::string chatTemplatePath;
};

class BuddyServerApp {
public:
  explicit BuddyServerApp(BuddyServerOptions options);

  int run();

private:
  BuddyServerOptions options;
};

} // namespace buddy::server

#endif // BUDDY_TOOLS_BUDDY_SERVER_BUDDYSERVERAPP_H

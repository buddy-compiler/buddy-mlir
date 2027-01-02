//===- RoutesV2.h - HTTP service for a V2 deployment ----------------------===//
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

#ifndef BUDDY_SERVER_ROUTESV2_H
#define BUDDY_SERVER_ROUTESV2_H

#include "HttpJsonV2.h"
#include "ModelServiceV2.h"
#include "SimpleHttpServer.h"

namespace buddy::server {
class RoutesV2 {
public:
  void load(const std::string &path, const std::string &name,
            const std::string &config);
  void fail() { state.store(State::Error); }
  void operator()(const HttpRequest &request, ResponseWriter &writer);

private:
  enum class State { Loading, Ready, Error };
  std::atomic<State> state{State::Loading};
  ModelServiceV2 service{0};
  std::unique_ptr<const httpv2::Model> model;
  std::atomic<uint64_t> nextId{1};
  void route(const HttpRequest &request, ResponseWriter &writer);
  void generate(const httpv2::Generation &request, ResponseWriter &writer);
};
} // namespace buddy::server
#endif

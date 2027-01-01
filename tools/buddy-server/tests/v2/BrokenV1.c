//===- BrokenV1.c - Invalid V1 descriptor paired with a working V2 -------===//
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

#include "buddy/runtime/core/ServerModelABI.h"

const BuddyServerModelDescriptorV1 *buddy_server_model_descriptor_v1(void) {
  static const BuddyServerModelDescriptorV1 broken = {.structSize = 1,
                                                      .abiVersion = 1};
  return &broken;
}

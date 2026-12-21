//===----------------------------------------------------------------------===//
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

// RUN: buddy-layer-ranges-test | FileCheck %s
// CHECK: Layer range tests passed

#include "buddy/runtime/llm/LayerRanges.h"
#include <iostream>

int main() {
  using namespace buddy::runtime;
  auto check = [](bool ok) {
    if (!ok)
      throw std::runtime_error("unexpected partition result");
  };
  check(parseLayerRanges("0:1", 1) == std::vector<LayerRange>{{0, 1}});
  check(parseLayerRanges("0:9,9:28", 28) ==
        std::vector<LayerRange>{{0, 9}, {9, 28}});
  check(parseLayerRanges("0:2,2:7,7:9,9:10", 10) ==
        std::vector<LayerRange>{{0, 2}, {2, 7}, {7, 9}, {9, 10}});
  for (auto bad : {"",
                   "0:4,",
                   ",0:4",
                   "0:2,,2:4",
                   "0:2,3:4",
                   "0:3,2:4",
                   "1:4",
                   "0:3",
                   "0:5",
                   "0:0,0:4",
                   "0:3,3:2,2:4",
                   "-0:4",
                   "0:+4",
                   "0:4x",
                   "0: 4",
                   "0:4:4",
                   "0:99999999999999999999",
                   ":",
                   "0",
                   "0:"}) {
    try {
      (void)parseLayerRanges(bad, 4);
    } catch (const std::invalid_argument &) {
      continue;
    }
    std::cerr << "accepted invalid split: " << bad << '\n';
    return 1;
  }
  std::cout << "Layer range tests passed\n";
}

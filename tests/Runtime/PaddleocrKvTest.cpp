//===- PaddleocrKvTest.cpp -------------------------------------===//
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

// RUN: buddy-paddleocr-kv-test

#include "PaddleocrKv.h"
using buddy::runtime::paddleocr::requireDense;

int main() {
  MemRef<float, 4> cache({18, 2, 3, 8}, 0);
  requireDense(cache, {18, 2, 3, 8});
  for (auto layers : {19u, 17u}) {
    try {
      requireDense(cache, {layers, 2, 3, 8});
      return 1;
    } catch (const std::runtime_error &) {
    }
  }
  // A padded row must never reach the flat-copy path.
  const_cast<intptr_t *>(cache.getStrides())[2] = 9;
  try {
    requireDense(cache, {18, 2, 3, 8});
    return 1;
  } catch (const std::runtime_error &) {
  }
  MemRef<float, 3> missing({1, 1, 8}, false, 0);
  try {
    requireDense(missing, {1, 1, 8});
    return 1;
  } catch (const std::runtime_error &) {
  }
  return 0;
}

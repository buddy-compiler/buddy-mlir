//===- GatedResidualTest.cpp
//-------------------------------------------------===//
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

// RUN: buddy-gated-residual-test | FileCheck %s
// CHECK: Gated residual tests passed

#include <buddy/runtime/llm/GatedResidual.h>
#include <cstdio>
#include <vector>

static bool check(size_t rows, size_t streams, size_t width) {
  const size_t n = rows * streams * width;
  std::vector<float> x(n), update(rows * width), gates(rows * streams);
  std::vector<float> expected(n), out(n + 1, -99.f);
  for (size_t i = 0; i < n; ++i)
    x[i] = (int(i % 19) - 9) * 0.1f;
  for (size_t i = 0; i < update.size(); ++i)
    update[i] = (int(i % 13) - 6) * 0.3f;
  for (size_t i = 0; i < gates.size(); ++i)
    gates[i] = (int(i % 7) - 3) * 0.2f;
  for (size_t i = 0; i < n; ++i)
    expected[i] =
        std::fma(gates[i / width],
                 update[i / (streams * width) * width + i % width], x[i]);

  buddy::gatedResidualPost(x.data(), update.data(), gates.data(), out.data(),
                           rows, streams, width);
  if (out.back() != -99.f)
    return false;
  out.pop_back();
  buddy::gatedResidualPost(x.data(), update.data(), gates.data(), x.data(),
                           rows, streams, width);
  return out == expected && x == expected;
}

int main() {
  for (auto width : {0, 1, 31, 32, 33, 129, 2048})
    for (auto streams : {1, 3, 4})
      if (!check(3, streams, width))
        return 1;
  std::puts("Gated residual tests passed");
  return 0;
}

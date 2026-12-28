//===- GatedResidual.h
//-------------------------------------------------------===//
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

#ifndef BUDDY_RUNTIME_LLM_GATEDRESIDUAL_H
#define BUDDY_RUNTIME_LLM_GATEDRESIDUAL_H

#include <cmath>
#include <cstddef>
#if defined(__riscv_vector) && defined(__riscv_zve32f)
#include <riscv_vector.h>
#endif

namespace buddy {

/// Inject each sublayer update [rows, width] into multiple residual streams
/// [rows, streams, width] using precomputed gates [rows, streams].
/// out[r,s,d] = fma(gate[r,s], update[r,d], residual[r,s,d]).
/// Output may equal residual exactly. Otherwise buffers must not overlap.
/// The caller supplies contiguous buffers whose sizes fit in size_t.
inline void gatedResidualPost(const float *residual, const float *update,
                              const float *gate, float *out, std::size_t rows,
                              std::size_t streams, std::size_t width) {
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t d = 0; d < width;) {
#if defined(__riscv_vector) && defined(__riscv_zve32f)
      const auto vl = __riscv_vsetvl_e32m1(width - d);
      const auto delta = __riscv_vle32_v_f32m1(update + r * width + d, vl);
#else
      constexpr std::size_t vl = 1;
      const float delta = update[r * width + d];
#endif
      for (std::size_t s = 0; s < streams; ++s) {
        const auto i = r * streams + s;
        const auto offset = i * width + d;
#if defined(__riscv_vector) && defined(__riscv_zve32f)
        const auto x = __riscv_vle32_v_f32m1(residual + offset, vl);
        const auto y = __riscv_vfmacc_vf_f32m1(x, gate[i], delta, vl);
        __riscv_vse32_v_f32m1(out + offset, y, vl);
#else
        out[offset] = std::fma(gate[i], delta, residual[offset]);
#endif
      }
      d += vl;
    }
  }
}

} // namespace buddy
#endif

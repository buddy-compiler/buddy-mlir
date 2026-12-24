//===- ByteLevelBPE.h  ----------------------------------------------------===//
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

#ifndef FRONTEND_INTERFACES_BUDDY_LLM_BYTELEVELBPE
#define FRONTEND_INTERFACES_BUDDY_LLM_BYTELEVELBPE

#include <array>
#include <string>

namespace buddy {

// GPT-2 byte alphabet shared by byte-level tokenizers. The 68 bytes outside
// the printable ranges map to U+0100 through U+0143 in ascending byte order.
inline const std::array<std::string, 256> &byteLevelBPEAlphabet() {
  static const auto alphabet = [] {
    std::array<std::string, 256> table;
    unsigned next = 256;
    for (unsigned c = 0; c < table.size(); ++c) {
      unsigned cp = (c >= 33 && c <= 126) || (c >= 161 && c <= 172) || c >= 174
                        ? c
                        : next++;
      if (cp < 128)
        table[c] += static_cast<char>(cp);
      else {
        table[c] += static_cast<char>(0xc0 | (cp >> 6));
        table[c] += static_cast<char>(0x80 | (cp & 63));
      }
    }
    return table;
  }();
  return alphabet;
}

} // namespace buddy

#endif // FRONTEND_INTERFACES_BUDDY_LLM_BYTELEVELBPE

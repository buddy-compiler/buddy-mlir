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

#ifndef BUDDY_RUNTIME_LLM_LAYERRANGES_H
#define BUDDY_RUNTIME_LLM_LAYERRANGES_H

#include <charconv>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace buddy::runtime {
using LayerRange = std::pair<int, int>;

/// Parse ordered, nonempty [start,end) stage intervals covering all layers.
/// Reject gaps, overlaps and partial numbers before loading any stage.
inline std::vector<LayerRange> parseLayerRanges(std::string_view text,
                                                int totalLayers) {
  auto boundary = [](std::string_view field) {
    if (field.empty() || field.front() < '0' || field.front() > '9')
      throw std::invalid_argument("expected an unsigned layer boundary");
    int value;
    const auto *end = field.data() + field.size();
    auto [ptr, ec] = std::from_chars(field.data(), end, value);
    if (ec != std::errc{} || ptr != end)
      throw std::invalid_argument("invalid layer boundary");
    return value;
  };

  std::vector<LayerRange> ranges;
  int next = 0;
  while (true) {
    auto comma = text.find(',');
    auto field = text.substr(0, comma);
    auto colon = field.find(':');
    if (colon == field.npos)
      throw std::invalid_argument("expected start:end layer interval");
    int start = boundary(field.substr(0, colon));
    int end = boundary(field.substr(colon + 1));
    if (start != next || end <= start || end > totalLayers)
      throw std::invalid_argument(
          "expected contiguous nonempty layer intervals within model bounds");
    ranges.emplace_back(start, end);
    next = end;
    if (comma == text.npos)
      break;
    text.remove_prefix(comma + 1);
  }
  if (next != totalLayers)
    throw std::invalid_argument("incomplete layer coverage");
  return ranges;
}
} // namespace buddy::runtime

#endif // BUDDY_RUNTIME_LLM_LAYERRANGES_H

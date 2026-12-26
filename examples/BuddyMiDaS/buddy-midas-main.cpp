//===- buddy-midas-main.cpp - MiDaS v2.1 Small inference ------------------===//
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

#include "mlir/ExecutionEngine/CRunnerUtils.h"

#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Tensor = StridedMemRefType<float, 4>;
using Depth = StridedMemRefType<float, 3>;
using Parameters = StridedMemRefType<float, 1>;
namespace fs = std::filesystem;

struct FeatureSpec {
  const char *name;
  std::array<int64_t, 4> shape;
};

#include "midas-config.h"

// The bufferized function transfers each result allocation to the caller.
// The aligned data pointer can differ from the allocation returned by malloc.
struct Results {
  std::array<Tensor, std::size(FEATURES)> features{};
  Depth depth{};

  Results() = default;
  Results(const Results &) = delete;
  Results &operator=(const Results &) = delete;

  ~Results() {
    for (auto &feature : features)
      std::free(feature.basePtr);
    std::free(depth.basePtr);
  }
};

extern "C" void _mlir_ciface_forward(Results *, Parameters *, Tensor *);

std::vector<float> readTensor(const fs::path &path, int64_t count) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  const auto bytes = static_cast<std::streamsize>(count * sizeof(float));
  if (!input || input.tellg() != bytes)
    throw std::runtime_error("Missing or wrong length: " + path.string());
  std::vector<float> data(count);
  if (!input.seekg(0).read(reinterpret_cast<char *>(data.data()), bytes))
    throw std::runtime_error("Cannot read " + path.string());
  return data;
}

template <int Rank>
void writeTensor(const fs::path &path,
                 const StridedMemRefType<float, Rank> &tensor,
                 const std::array<int64_t, Rank> &shape) {
  if (!tensor.basePtr || !tensor.data || tensor.offset != 0)
    throw std::runtime_error("Invalid output buffer for " + path.string());
  int64_t size = 1;
  for (int i = Rank - 1; i >= 0; --i) {
    if (tensor.sizes[i] != shape[i] || tensor.strides[i] != size)
      throw std::runtime_error("Invalid output layout for " + path.string());
    size *= shape[i];
  }
  std::ofstream output(path, std::ios::binary);
  output.write(reinterpret_cast<const char *>(tensor.data),
               size * sizeof(float));
  output.close();
  if (!output)
    throw std::runtime_error("Cannot write " + path.string());
}

double elapsedMs(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}
} // namespace

int main(int argc, char **argv) try {
  if (argc < 4)
    throw std::invalid_argument("Usage: buddy-midas-run PARAMS INPUT "
                                "OUTPUT_DIR [--features] [--repeat N]");
  int repeat = 0;
  bool saveFeatures = false;
  for (int i = 4; i < argc; ++i) {
    std::string_view option(argv[i]);
    if (option == "--features") {
      saveFeatures = true;
    } else if (option == "--repeat" && i + 1 < argc) {
      std::string_view value(argv[++i]);
      auto result = std::from_chars(value.begin(), value.end(), repeat);
      if (result.ec != std::errc{} || result.ptr != value.end() || repeat < 1)
        throw std::invalid_argument("--repeat expects a positive integer");
    } else {
      throw std::invalid_argument("Invalid argument: " + std::string(option));
    }
  }

  auto start = Clock::now();
  auto params = readTensor(argv[1], PARAMETER_COUNT);
  std::cout << "weights_ms=" << elapsedMs(start) << '\n';
  auto input = readTensor(argv[2], 3 * 256 * 256);
  Parameters packed{params.data(), params.data(), 0, {PARAMETER_COUNT}, {1}};
  Tensor image{input.data(),
               input.data(),
               0,
               {1, 3, 256, 256},
               {3 * 256 * 256, 256 * 256, 256, 1}};
  const fs::path dir(argv[3]);
  fs::create_directories(dir);
  for (int run = 0;; ++run) {
    Results results{};
    start = Clock::now();
    _mlir_ciface_forward(&results, &packed, &image);
    double ms = elapsedMs(start);
    std::cout << (run == 0 ? "first_ms=" : "network_ms=") << ms << '\n';
    if (run != repeat)
      continue;
    if (saveFeatures) {
      for (size_t i = 0; i < results.features.size(); ++i)
        writeTensor<4>(dir / FEATURES[i].name, results.features[i],
                       FEATURES[i].shape);
    }
    writeTensor<3>(dir / "inverse_depth.bin", results.depth, {1, 256, 256});
    break;
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}

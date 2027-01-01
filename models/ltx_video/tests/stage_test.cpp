//===- stage_test.cpp - One compiled stage on raw inputs ------------------===//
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
//
// stage_test <dir>: calls the stage STAGE (a macro) with <dir>/params.bin and
// <dir>/in<i>.bin and writes <dir>/out<i>.bin (all f32). <dir>/shapes.txt has
// a line per input, then per output: the rank and the sizes.
// tests/stage_test.py writes the inputs and compares the outputs.
//
//===----------------------------------------------------------------------===//

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <malloc.h>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <vector>

#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
extern "C" void CAT(_mlir_ciface_forward_, STAGE)(void *, void *, ...);

// A memref descriptor of any rank: base, aligned, offset, sizes, strides.
static std::vector<int64_t> descriptor(void *data,
                                       const std::vector<int64_t> &sizes) {
  std::vector<int64_t> d{(int64_t)data, (int64_t)data, 0};
  d.insert(d.end(), sizes.begin(), sizes.end());
  int64_t stride = 1;
  std::vector<int64_t> strides(sizes.size());
  for (size_t i = sizes.size(); i-- > 0; stride *= sizes[i])
    strides[i] = stride;
  d.insert(d.end(), strides.begin(), strides.end());
  return d;
}

// The numbers of a file: `count` of them, or as many as there are (0).
static std::vector<float> readFile(const std::string &path, size_t count = 0) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    fprintf(stderr, "cannot read %s\n", path.c_str());
    exit(1);
  }
  size_t bytes = in.tellg();
  std::vector<float> v(bytes / 4);
  in.seekg(0);
  in.read(reinterpret_cast<char *>(v.data()), bytes / 4 * 4);
  if (!in || !bytes || bytes % 4 || (count && bytes != count * 4)) {
    fprintf(stderr, "%s: wrong size or unreadable\n", path.c_str());
    exit(1);
  }
  return v;
}

int main(int argc, char **argv) {
  if (argc < 2)
    return 2;
  // as the runner: large buffers are reused, not returned to the system
  mallopt(M_MMAP_MAX, 0);
  mallopt(M_TRIM_THRESHOLD, 1 << 30);
  std::string dir = argv[1];
  int repeat = argc > 2 ? atoi(argv[2]) : 1;
  std::vector<std::vector<int64_t>> in, out;
  std::ifstream shapes(dir + "/shapes.txt");
  for (std::string line; std::getline(shapes, line);) {
    std::istringstream s(line);
    std::string kind;
    s >> kind;
    std::vector<int64_t> dims;
    for (int64_t d; s >> d;)
      dims.push_back(d);
    (kind == "in" ? in : out).push_back(dims);
  }
  if (in.empty() || in.size() > 6 || out.empty()) {
    fprintf(stderr, "%s/shapes.txt: missing or wrong\n", dir.c_str());
    return 1;
  }
  auto params = readFile(dir + "/params.bin");
  auto p = descriptor(params.data(), {(int64_t)params.size()});
  std::vector<std::vector<float>> data;
  std::vector<std::vector<int64_t>> desc;
  for (size_t i = 0; i < in.size(); ++i) {
    size_t count = 1;
    for (int64_t d : in[i])
      count *= d;
    data.push_back(readFile(dir + "/in" + std::to_string(i) + ".bin", count));
    desc.push_back(descriptor(data.back().data(), in[i]));
  }
  void *a[6] = {};
  for (size_t i = 0; i < desc.size(); ++i)
    a[i] = desc[i].data();
  size_t words = 0;
  for (auto &o : out)
    words += 3 + 2 * o.size();
  std::vector<int64_t> result(words);
  for (int r = 0; r < repeat; ++r) {
    auto t0 = std::chrono::steady_clock::now();
    CAT(_mlir_ciface_forward_, STAGE)(result.data(), p.data(), a[0], a[1], a[2],
                                      a[3], a[4], a[5]);
    double s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    rusage u;
    getrusage(RUSAGE_SELF, &u);
    printf("run %d: %.3f s, peak RSS %ld MB\n", r, s, u.ru_maxrss / 1024);
    size_t at = 0;
    for (size_t i = 0; i < out.size(); ++i) {
      const auto *d = &result[at];
      at += 3 + 2 * out[i].size();
      int64_t n = 1;
      for (int64_t v : out[i])
        n *= v;
      if (r + 1 == repeat) {
        std::ofstream f(dir + "/out" + std::to_string(i) + ".bin",
                        std::ios::binary);
        f.write((const char *)((const float *)d[1] + d[2]), n * 4);
        f.close();
        if (!f) {
          fprintf(stderr, "cannot write output %zu\n", i);
          return 1;
        }
      }
      free((void *)d[0]);
    }
  }
  return 0;
}

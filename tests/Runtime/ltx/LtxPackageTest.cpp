//===- LtxPackageTest.cpp - Tests of LtxPackage.h -------------------------===//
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

// RUN: rm -rf %t && mkdir %t && buddy-ltx-package-test %t | FileCheck %s

#include "buddy/runtime/models/LtxPackage.h"

#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>

namespace fs = std::filesystem;
using namespace buddy::runtime;

static void write(const fs::path &path, const std::string &text) {
  std::ofstream(path) << text;
}

static std::string read(const fs::path &path) {
  std::ifstream in(path);
  if (!in)
    return "none";
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

static std::string errorOf(const std::function<void()> &work) {
  try {
    work();
  } catch (const std::runtime_error &error) {
    return error.what();
  }
  return "no error";
}

/// Commits a new record and a new video; `blocked`: the video cannot be
/// renamed, as its name has become a directory.
static void commit(const char *test, const fs::path &dir, bool blocked) {
  std::string error;
  {
    ltx::PendingFile video(dir / "v.mp4"), record(dir / "v.json");
    write(video.temporary(), "new");
    write(record.temporary(), "new");
    if (blocked) {
      fs::remove(dir / "v.mp4");
      fs::create_directory(dir / "v.mp4");
    }
    error = errorOf([&] { ltx::commitTogether(record, video); });
  }
  std::cout << test << ": record " << read(dir / "v.json") << ", "
            << std::distance(fs::directory_iterator(dir), {}) << " files, "
            << error.substr(0, error.find(" /")) << "\n";
}

int main(int, char **argv) {
  const fs::path dir = argv[1];

  // CHECK: own library: 42
  void *model = ltx::openModel(MODEL_A, "ltx_model_abi1_a");
  std::cout << "own library: "
            << reinterpret_cast<int (*)()>(
                   ::dlsym(model, "_mlir_ciface_forward_dit_block"))()
            << "\n";
  // CHECK: other size: {{.*}} was built for other weights, another video size
  std::cout << "other size: " << errorOf([] {
    ltx::openModel(MODEL_B, "ltx_model_abi1_a");
  }) << "\n";
  // CHECK: other ABI: {{.*}} another version of this runner
  std::cout << "other ABI: " << errorOf([] {
    ltx::openModel(MODEL_A, "ltx_model_abi0_a");
  }) << "\n";

  // CHECK: first: record new, 2 files, no error
  commit("first", dir, false);
  // CHECK: again: record new, 2 files, no error
  commit("again", dir, false);
  // The former record stays when the video fails, ...
  write(dir / "v.json", "former");
  // CHECK: restored: record former, 2 files, LtxVideoRunner: cannot create
  commit("restored", dir, true);
  // ... and without one none is left.
  fs::remove(dir / "v.json");
  fs::remove(dir / "v.mp4");
  // CHECK: removed: record none, 1 files, LtxVideoRunner: cannot create
  commit("removed", dir, true);

  // CHECK: directory: {{.*}}v.json: it is a directory
  fs::create_directory(dir / "v.json");
  std::cout << "directory: " << errorOf([&] {
    ltx::PendingFile record(dir / "v.json");
  }) << "\n";
  return 0;
}

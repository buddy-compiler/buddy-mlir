//===- BuddyCliTestRunner.cpp - Runner plugins for buddy-cli tests --------===//
//
// Prints what it gets from buddy-cli. Built once as an ordinary runner and once
// as a file output runner (FILE_OUTPUT); used by
// tests/Python/test_buddy_cli_output.py.
//
//===----------------------------------------------------------------------===//

#include "buddy/runtime/core/InferenceRunner.h"

#include <filesystem>
#include <fstream>
#include <iostream>

namespace {
class TestRunner : public buddy::runtime::InferenceRunner {
public:
  void run(const buddy::runtime::RunConfig &cfg) override {
#ifndef FILE_OUTPUT
    std::cout << "text prompt=" << cfg.prompt << "\n";
#else
    std::cout << "file prompt=" << cfg.prompt << " output=" << cfg.outputPath
              << "\n";
    // A relative path is relative to the working directory of the caller.
    const std::filesystem::path path = cfg.outputPath;
    if (!path.empty() && path.is_relative()) {
      std::filesystem::create_directories(path.parent_path());
      std::ofstream(path) << "x";
    }
#endif
  }
};
} // namespace

#ifndef FILE_OUTPUT
#define CREATE buddy_create_inference_runner_v1
#define DESTROY buddy_destroy_inference_runner_v1
#else
#define CREATE buddy_create_file_output_runner_v1
#define DESTROY buddy_destroy_file_output_runner_v1
#endif

extern "C" buddy::runtime::InferenceRunner *CREATE() {
  return new TestRunner();
}

extern "C" void DESTROY(buddy::runtime::InferenceRunner *runner) {
  delete runner;
}

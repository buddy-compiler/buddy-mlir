//===- BuddyCliTestRunner.cpp - Runner plugins for buddy-cli tests --------===//
//
// Prints what it gets from buddy-cli. Built once for each version of the plugin
// interface (RUNNER_VERSION); used by tests/Python/test_buddy_cli_output.py.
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
#if RUNNER_VERSION == 1
    std::cout << "v1 prompt=" << cfg.prompt << "\n";
#else
    std::cout << "v2 prompt=" << cfg.prompt << " output=" << cfg.outputPath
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

#if RUNNER_VERSION == 1
#define CREATE buddy_create_inference_runner_v1
#define DESTROY buddy_destroy_inference_runner_v1
#else
#define CREATE buddy_create_inference_runner_v2
#define DESTROY buddy_destroy_inference_runner_v2
#endif

extern "C" buddy::runtime::InferenceRunner *CREATE() {
  return new TestRunner();
}

extern "C" void DESTROY(buddy::runtime::InferenceRunner *runner) {
  delete runner;
}

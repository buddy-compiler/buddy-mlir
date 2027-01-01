//===- validate_synthesis.cpp - Trace a real MMS text synthesis -----------===//
//
// Licensed under the Apache License, Version 2.0.
//
//===----------------------------------------------------------------------===//

#include "buddy/runtime/core/ModelManifest.h"
#include "buddy/runtime/core/RaxDependenciesHandle.h"
#include "buddy/runtime/models/MMSRunner.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace buddy::runtime;

int main(int argc, char **argv) {
  try {
    if (argc != 2 && argc != 5)
      throw std::invalid_argument(
          "usage: mms-synthesis-test PACKAGE [OUTPUT SEED TEXT]");
    const auto manifest = ModelManifest::loadFromRax(argv[1]);
    RaxDependenciesHandle dependencies(manifest.dependentSoPaths,
                                       "MMS synthesis");
    RunConfig cfg;
    cfg.raxPath = argv[1];
    cfg.suppressStats = true;
    MMSRunner runner;
    runner.load(cfg, /*requireSpeech=*/true);
    // Raw float32 I/O also works when the host cannot dlopen target code.
    if (argc == 2) {
      std::vector<float> latent(runner.latentCount());
      if (!std::cin.read(reinterpret_cast<char *>(latent.data()),
                         latent.size() * sizeof(float)) ||
          std::cin.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("expected one vocoder window");
      const auto audio = runner.synthesize(latent.data(), latent.size());
      std::cout.write(reinterpret_cast<const char *>(audio.data()),
                      audio.size() * sizeof(float));
      return !std::cout;
    }
    const std::filesystem::path path(argv[2]);
    std::filesystem::create_directories(path);
    auto write = [&](const char *stage, const void *data, size_t bytes) {
      std::ofstream stream(path / stage, std::ios::binary);
      stream.exceptions(std::ios::badbit | std::ios::failbit);
      stream.write(static_cast<const char *>(data), bytes);
      stream.close();
    };
    const auto audio = runner.synthesize(argv[4], std::stoull(argv[3]), write);
    write("audio", audio.data(), audio.size() * sizeof(float));
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}

//====- buddy-llc.cpp - Buddy LLVM Code Generator -------------------------===//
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
// This is LLVM's llc with a normal error for AME types that do not fit the
// selected XAME profile. Only code generation knows the profile, and LLVM
// treats the mismatch as an internal failure and aborts.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/Signals.h"

#include <cstdio>
#include <cstdlib>

extern "C" int llcMain(int argc, char **argv);

/// The ZTT checks in LLVM report invalid input, so fail without a crash dump.
/// Other failures keep the default behavior: LLVM aborts after this returns.
static void handleFatalError(void *, const char *reason, bool) {
  // Raw output streams can report fatal errors themselves, so avoid them here.
  if (!llvm::StringRef(reason).starts_with("ZTT ")) {
    std::fprintf(stderr, "LLVM ERROR: %s\n", reason);
    return;
  }
  std::fprintf(stderr, "buddy-llc: error: %s\n", reason);
  // Remove incomplete output files.
  llvm::sys::RunInterruptHandlers();
  std::exit(1);
}

int main(int argc, char **argv) {
  llvm::InitLLVM init(argc, argv);
  llvm::install_fatal_error_handler(handleFatalError);
  return llcMain(argc, argv);
}

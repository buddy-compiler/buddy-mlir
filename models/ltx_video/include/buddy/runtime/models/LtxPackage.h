//===- LtxPackage.h - Model library and output files of LTX-Video ---------===//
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

#ifndef BUDDY_RUNTIME_MODELS_LTXPACKAGE_H
#define BUDDY_RUNTIME_MODELS_LTXPACKAGE_H

#include <cerrno>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace buddy {
namespace runtime {
namespace ltx {

[[noreturn]] inline void fail(const std::string &message) {
  throw std::runtime_error("LtxVideoRunner: " + message);
}

/// The interface between this runner and the compiled model: MODEL_ABI of
/// import_ltx_video.py. The rest of a marker is a digest of the weights and of
/// all sizes the model was compiled for.
inline constexpr char kModelAbi[] = "ltx_model_abi1_";

/// Loads the model library. `marker` is the name of an empty function that
/// only the library imported together with the manifest has. The functions of
/// another one may have the same names and other static shapes, so this is
/// checked before any of them is called.
inline void *openModel(const std::string &path, const std::string &marker) {
  const std::string advice =
      ": take the .rax, the libraries and the .data files from one package";
  if (marker.rfind(kModelAbi, 0) != 0)
    fail("the package is for another version of this runner" + advice);
  // The library stays loaded: its thread pool outlives the inference.
  void *model = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!model)
    fail("cannot load the model " + path + ": " + ::dlerror());
  if (!::dlsym(model, marker.c_str()))
    fail("the model library " + path +
         " was built for other weights, another video size or other cores" +
         advice);
  return model;
}

/// A file that appears under its name only when it is complete.
class PendingFile {
public:
  explicit PendingFile(std::filesystem::path target)
      : target_(std::move(target)) {
    if (std::filesystem::is_directory(target_))
      fail("cannot write to " + target_.string() + ": it is a directory");
    temporary_ = target_;
    temporary_.replace_filename("." + target_.stem().string() + "." +
                                std::to_string(::getpid()) + ".part" +
                                target_.extension().string());
    const int fd = ::open(temporary_.c_str(),
                          O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0)
      fail("cannot write to " + target_.string() + ": " + std::strerror(errno));
    ::close(fd);
  }
  PendingFile(const PendingFile &) = delete;
  PendingFile &operator=(const PendingFile &) = delete;
  ~PendingFile() {
    std::error_code ignored;
    if (!committed_)
      std::filesystem::remove(temporary_, ignored);
  }
  const std::filesystem::path &temporary() const { return temporary_; }
  const std::filesystem::path &target() const { return target_; }
  bool committed() const { return committed_; }
  void commit() {
    std::error_code ec;
    std::filesystem::rename(temporary_, target_, ec);
    if (ec)
      fail("cannot create " + target_.string() + ": " + ec.message());
    committed_ = true;
  }

private:
  std::filesystem::path target_, temporary_;
  bool committed_ = false;
};

/// Commits the record, then the video: a video means that everything
/// succeeded. If one of them fails, the files that were there before stay.
/// (A process killed between the two leaves a record whose output_sha256 is
/// not that of the video.)
inline void commitTogether(PendingFile &record, PendingFile &video) {
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::path former = record.temporary();
  former += ".former";
  const bool replaces = fs::exists(fs::symlink_status(record.target(), ec));
  if (replaces) {
    fs::rename(record.target(), former, ec);
    if (ec)
      fail("cannot replace " + record.target().string() + ": " + ec.message());
  }
  try {
    record.commit();
    video.commit();
  } catch (const std::exception &error) {
    if (replaces)
      fs::rename(former, record.target(), ec);
    else if (record.committed())
      fs::remove(record.target(), ec);
    if (ec)
      throw std::runtime_error(std::string(error.what()) + "; cannot restore " +
                               record.target().string() +
                               (replaces ? " from " + former.string() : ""));
    throw;
  }
  if (replaces)
    fs::remove(former, ec);
}

} // namespace ltx
} // namespace runtime
} // namespace buddy

#endif // BUDDY_RUNTIME_MODELS_LTXPACKAGE_H

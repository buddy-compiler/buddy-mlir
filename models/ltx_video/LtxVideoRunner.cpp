//===- LtxVideoRunner.cpp - LTX-Video image-to-video runner ---------------===//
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
// The sampling loop follows the pipeline of Lightricks/LTX-Video for the
// distilled 0.9.6 checkpoint: rectified flow with stochastic sampling, no
// guidance, the first latent frame conditioned on the encoded image if there
// is one. The prompt and the image come from the command line, encoded here by
// T5 and the VAE encoder, or from the package (conditions.bin). The
// random numbers are those of a PyTorch CPU generator, in the order in which
// that pipeline draws them, so a run can be compared with it step by step
// (BUDDY_LTX_DUMP_DIR writes the intermediate tensors).
//
//===----------------------------------------------------------------------===//

#include "buddy/runtime/models/LtxVideoRunner.h"
#include "buddy/runtime/core/ModelManifest.h"
#include "buddy/runtime/models/BgeM3Tokenizer.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <malloc.h>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#include "stb_image.h"

#include "buddy/runtime/models/LtxPicture.h"

namespace buddy {
namespace runtime {

namespace {

namespace fs = std::filesystem;

[[noreturn]] void fail(const std::string &message) {
  throw std::runtime_error("LtxVideoRunner: " + message);
}

class Timer {
public:
  double seconds() const {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         start_)
        .count();
  }

private:
  std::chrono::steady_clock::time_point start_ =
      std::chrono::steady_clock::now();
};

/// The descriptor of a memref of rank N in the C interface of the model.
template <int N> struct Desc {
  float *base = nullptr;
  float *data = nullptr;
  int64_t offset = 0;
  int64_t sizes[N] = {};
  int64_t strides[N] = {};
};

template <int N>
Desc<N> describe(const float *data, const int64_t (&sizes)[N]) {
  Desc<N> d;
  d.base = d.data = const_cast<float *>(data);
  int64_t stride = 1;
  for (int i = N; i-- > 0;) {
    d.sizes[i] = sizes[i];
    d.strides[i] = stride;
    stride *= sizes[i];
  }
  return d;
}

/// A tensor the model allocated and the runner frees. Checked to have the
/// expected shape, to be dense and to be finite.
template <int N> class Result {
public:
  Result() = default;
  Result(const Result &) = delete;
  Result &operator=(const Result &) = delete;
  ~Result() { reset(); }

  void take(Desc<N> d, const char *what, const int64_t (&sizes)[N]) {
    reset();
    desc_ = d;
    size_ = 1;
    for (int i = N; i-- > 0;) {
      if (d.sizes[i] != sizes[i] || d.strides[i] != size_)
        fail(std::string(what) + ": unexpected shape or layout");
      size_ *= sizes[i];
    }
    const float *p = data();
    // x * 0 is 0 for finite x and NaN otherwise.
    float bad = 0;
    for (int64_t i = 0; i < size_; ++i)
      bad += p[i] * 0.0f;
    if (bad != 0)
      fail(std::string(what) + ": NaN or infinity in the output");
  }
  void reset() {
    std::free(desc_.base);
    desc_ = {};
  }
  float *data() const { return desc_.data + desc_.offset; }
  int64_t size() const { return size_; }
  Desc<N> *desc() { return &desc_; }

private:
  Desc<N> desc_;
  int64_t size_ = 0;
};

using D1 = Desc<1>;
using D2 = Desc<2>;
using D3 = Desc<3>;
using D4 = Desc<4>;
struct PrepareResult {
  D2 emb, ctx, hidden, ada;
};
using PrepareFn = void (*)(PrepareResult *, D1 *, D2 *, D2 *, D2 *);
using BlockFn = void (*)(D2 *, D1 *, D2 *, D2 *, D2 *, D2 *, D2 *, D1 *);
using FinalFn = void (*)(D2 *, D1 *, D2 *, D2 *);
using VaeFn = void (*)(D4 *, D1 *, D4 *, D2 *);
using EncoderFn = void (*)(D2 *, D1 *, D3 *);
using TextBlockFn = void (*)(D2 *, D1 *, D2 *, D3 *);
using TextFinalFn = void (*)(D2 *, D1 *, D2 *);

/// torch.randn of a CPU generator (at least 16 elements).
class TorchRandn {
public:
  explicit TorchRandn(uint32_t seed) : engine_(seed) {}

  void fill(std::vector<float> &out) {
    const size_t n = out.size();
    if (n < 16 || n % 16 != 0)
      fail("noise size must be a multiple of 16");
    for (float &x : out)
      x = static_cast<float>(engine_() & 0xFFFFFFu) * 0x1p-24f;
    for (size_t i = 0; i < n; i += 16)
      for (size_t j = i; j < i + 8; ++j) {
        const float radius = std::sqrt(-2.0f * std::log(1.0f - out[j]));
        const float theta = 2.0f * static_cast<float>(M_PI) * out[j + 8];
        out[j] = radius * std::cos(theta);
        out[j + 8] = radius * std::sin(theta);
      }
  }

private:
  std::mt19937 engine_;
};

std::string attr(const ModelManifest &m, const std::string &key) {
  auto it = m.moduleAttrs.find(key);
  if (it == m.moduleAttrs.end() || it->second.empty())
    fail("the manifest lacks '" + key + "' (rebuild the .rax)");
  return it->second;
}

int64_t intAttr(const ModelManifest &m, const std::string &key) {
  const std::string v = attr(m, key);
  size_t used = 0;
  int64_t n = -1;
  try {
    n = std::stoll(v, &used);
  } catch (const std::exception &) {
  }
  if (used != v.size() || n < 0)
    fail("bad manifest value " + key + " = " + v);
  return n;
}

std::vector<float> floatsAttr(const ModelManifest &m, const std::string &key) {
  std::istringstream in(attr(m, key));
  std::vector<float> values;
  std::string item;
  while (std::getline(in, item, ',')) {
    size_t used = 0;
    float v = 0;
    try {
      v = std::stof(item, &used);
    } catch (const std::exception &) {
    }
    if (used == 0 || used != item.size() || !std::isfinite(v))
      fail("bad manifest value in " + key + ": '" + item + "'");
    values.push_back(v);
  }
  return values;
}

float floatAttr(const ModelManifest &m, const std::string &key) {
  const auto v = floatsAttr(m, key);
  if (v.size() != 1)
    fail("expected one number for " + key);
  return v[0];
}

std::string constantPath(const ModelManifest &m, const char *name) {
  for (const auto &c : m.constants)
    if (c.name == name)
      return c.path;
  fail(std::string("the manifest lacks the constant '") + name + "'");
}

/// A read-only mapping of the weight file.
class Weights {
public:
  Weights(const std::string &path, int64_t bytes) : bytes_(bytes) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0)
      fail("cannot open the weights " + path + ": " + std::strerror(errno));
    struct stat st;
    const bool statOk = ::fstat(fd, &st) == 0;
    if (!statOk || st.st_size != bytes) {
      ::close(fd);
      fail("the weights " + path + " have " +
           (statOk ? std::to_string(st.st_size) : "?") + " bytes, expected " +
           std::to_string(bytes) + " (incomplete copy?)");
    }
    void *p = ::mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED)
      fail("cannot map the weights " + path + ": " + std::strerror(errno));
    data_ = static_cast<char *>(p);
  }
  Weights(const Weights &) = delete;
  Weights &operator=(const Weights &) = delete;
  ~Weights() { ::munmap(data_, bytes_); }

  D1 section(int64_t offset, int64_t size) const {
    if (offset % 4 || size % 4 || offset + size > bytes_)
      fail("bad weight section in the manifest");
    return describe<1>(reinterpret_cast<const float *>(data_ + offset),
                       {size / 4});
  }
  const void *bytes(int64_t offset, int64_t size) const {
    if (offset + size > bytes_)
      fail("bad weight section in the manifest");
    return data_ + offset;
  }
  /// Starts to read [offset, offset + size) from the disk.
  void prefetch(int64_t offset, int64_t size) {
    const int64_t end = std::min(offset + size, bytes_);
    offset &= ~int64_t(::sysconf(_SC_PAGESIZE) - 1);
    if (offset < end)
      ::madvise(data_ + offset, end - offset, MADV_WILLNEED);
  }
  /// Drops the pages of [0, end) from memory.
  void release(int64_t end) {
    ::madvise(data_, end & ~int64_t(::sysconf(_SC_PAGESIZE) - 1),
              MADV_DONTNEED);
  }

private:
  char *data_ = nullptr;
  int64_t bytes_ = 0;
};

/// What a video is generated from.
struct Conditions {
  std::vector<float> text;       // [text tokens, 4096]
  std::vector<float> textMask;   // [text tokens], 1 = a token of the prompt
  std::vector<float> firstFrame; // [tokens per frame, 128], or empty
  std::vector<uint8_t> title;    // [height, width, 4], straight alpha, or empty
  std::string prompt;
  std::string digest;
};

std::string hexDigest(const void *data, size_t size) {
  llvm::SHA256 sha;
  const auto *p = static_cast<const uint8_t *>(data);
  // update() takes 32 bit sizes on some hosts: feed it in pieces.
  for (size_t at = 0; at < size;) {
    const size_t n = std::min<size_t>(size - at, 1u << 30);
    sha.update(llvm::ArrayRef<uint8_t>(p + at, n));
    at += n;
  }
  return llvm::toHex(sha.final(), /*LowerCase=*/true);
}

/// conditions.bin, written by codegen/prepare_conditions.py: "LTXCOND1", the
/// size of a JSON header (u64, little endian), the header, the tensors.
Conditions loadConditions(const std::string &path, int64_t textTokens,
                          int64_t frameTokens, int64_t height, int64_t width) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    fail("cannot open the conditions " + path);
  const std::string file((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
  const std::string hint =
      " (re-create it with models/ltx_video/codegen/prepare_conditions.py)";
  uint64_t headerSize = 0;
  if (file.size() < 16 || file.compare(0, 8, "LTXCOND1") != 0)
    fail(path + " is not a conditions file" + hint);
  std::memcpy(&headerSize, file.data() + 8, 8);
  if (headerSize > file.size() - 16)
    fail(path + " is truncated" + hint);
  auto parsed =
      llvm::json::parse(llvm::StringRef(file.data() + 16, headerSize));
  if (!parsed) {
    llvm::consumeError(parsed.takeError());
    fail(path + ": corrupt header" + hint);
  }
  const auto *header = parsed->getAsObject();
  const char *payload = file.data() + 16 + headerSize;
  const size_t payloadSize = file.size() - 16 - headerSize;
  if (!header)
    fail(path + ": corrupt header" + hint);
  Conditions c;
  c.digest = hexDigest(payload, payloadSize);
  if (header->getString("sha256").value_or("") != c.digest)
    fail(path + ": corrupt data, the SHA-256 does not match" + hint);
  c.prompt = header->getString("prompt").value_or("").str();
  const auto *tensors = header->getObject("tensors");
  auto read = [&](const char *name, auto &out,
                  std::initializer_list<int64_t> shape) {
    const auto *t = tensors ? tensors->getObject(name) : nullptr;
    const auto *dims = t ? t->getArray("shape") : nullptr;
    const auto offset = t ? t->getInteger("offset") : std::nullopt;
    bool ok = dims && offset && *offset >= 0 && dims->size() == shape.size();
    size_t count = 1, i = 0;
    for (int64_t d : shape) {
      ok = ok && (*dims)[i++].getAsInteger().value_or(-1) == d;
      count *= d;
    }
    const size_t bytes = count * sizeof(out[0]);
    if (!ok || bytes > payloadSize || size_t(*offset) > payloadSize - bytes)
      fail(path + ": '" + name + "' does not fit this model" + hint);
    out.resize(count);
    std::memcpy(out.data(), payload + *offset, bytes);
  };
  read("text_embedding", c.text, {textTokens, 4096});
  read("text_mask", c.textMask, {textTokens});
  if (tensors && tensors->get("first_frame"))
    read("first_frame", c.firstFrame, {frameTokens, 128});
  read("title", c.title, {height, width, 4});
  for (const auto *v : {&c.text, &c.textMask, &c.firstFrame})
    for (float x : *v)
      if (!std::isfinite(x))
        fail(path + ": NaN or infinity in the conditions" + hint);
  return c;
}

/// The 256 sinusoidal features (cos, sin) of t * scale.
void timestepFeatures(float t, float scale, const std::vector<float> &freq,
                      float *out) {
  const float scaled = t * scale;
  for (size_t i = 0; i < freq.size(); ++i) {
    out[i] = std::cos(scaled * freq[i]);
    out[i + freq.size()] = std::sin(scaled * freq[i]);
  }
}

/// The rotary table of the tokens: cos, and sin with the sign of the first
/// element of each pair negated. Positions are the time in seconds over 20
/// and the pixel coordinates over 2048; the first latent frame covers one
/// video frame, the others eight.
void rotaryTable(int64_t frames, int64_t height, int64_t width, float fps,
                 int64_t dim, const std::vector<float> &freq,
                 std::vector<float> &cosTable, std::vector<float> &sinTable) {
  // In f32 and in the order of the official code: the highest angles are
  // around 1.5e4 rad, where f32 rounds by 1e-3 rad. The model has only seen
  // the rounded ones, exact angles change its output by 2.5e-4.
  const int64_t bands = dim / 6, pad = dim % 6;
  cosTable.assign(frames * height * width * dim, 1.0f);
  sinTable.assign(frames * height * width * dim, 0.0f);
  size_t row = 0;
  for (int64_t f = 0; f < frames; ++f)
    for (int64_t y = 0; y < height; ++y)
      for (int64_t x = 0; x < width; ++x, row += dim) {
        const float seconds =
            float(std::max<int64_t>(f * 8 - 7, 0)) * float(1.0 / fps);
        const float pos[3] = {seconds / 20.0f, float(y * 32) / 2048.0f,
                              float(x * 32) / 2048.0f};
        for (int64_t i = 0; i < bands; ++i)
          for (int a = 0; a < 3; ++a) {
            const float angle = freq[i] * (pos[a] * 2.0f - 1.0f);
            const size_t at = row + pad + (i * 3 + a) * 2;
            cosTable[at] = cosTable[at + 1] = std::cos(angle);
            sinTable[at + 1] = std::sin(angle);
            sinTable[at] = -sinTable[at + 1];
          }
      }
}

double rms(const float *p, size_t n) {
  double s = 0;
  for (size_t i = 0; i < n; ++i)
    s += double(p[i]) * p[i];
  return std::sqrt(s / double(n));
}

/// Writes the intermediate tensors as raw f32 when BUDDY_LTX_DUMP_DIR is set.
void dump(const std::string &name, const float *data, size_t n) {
  const char *dir = std::getenv("BUDDY_LTX_DUMP_DIR");
  if (!dir || !*dir)
    return;
  const fs::path path = fs::path(dir) / (name + ".f32");
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char *>(data), n * sizeof(float));
  if (!out)
    fail("cannot write " + path.string());
}

/// A file that appears under its name only when it is complete.
class PendingFile {
public:
  explicit PendingFile(fs::path target) : target_(std::move(target)) {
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
      fs::remove(temporary_, ignored);
  }
  const fs::path &temporary() const { return temporary_; }
  const fs::path &target() const { return target_; }
  void commit() {
    std::error_code ec;
    fs::rename(temporary_, target_, ec);
    if (ec)
      fail("cannot create " + target_.string() + ": " + ec.message());
    committed_ = true;
  }

private:
  fs::path target_, temporary_;
  bool committed_ = false;
};

/// Runs the packaged ffmpeg: `input` goes to its standard input or, if `output`
/// is given, that many bytes come from its standard output.
void runFfmpeg(const std::string &ffmpeg, std::vector<std::string> args,
               const std::vector<uint8_t> *input,
               std::vector<uint8_t> *output) {
  const std::vector<std::string> common = {ffmpeg, "-nostdin", "-v", "error",
                                           "-y"};
  args.insert(args.begin(), common.begin(), common.end());
  std::vector<char *> argv;
  for (std::string &a : args)
    argv.push_back(a.data());
  argv.push_back(nullptr);

  int fds[2];
  if (::pipe2(fds, O_CLOEXEC) != 0)
    fail(std::string("pipe: ") + std::strerror(errno));
  const int theirs = input ? 0 : 1, ours = 1 - theirs;
  const pid_t child = ::fork();
  if (child < 0)
    fail(std::string("fork: ") + std::strerror(errno));
  if (child == 0) {
    ::dup2(fds[theirs], theirs);
    ::execv(argv[0], argv.data());
    ::_exit(127);
  }
  ::close(fds[theirs]);
  // A dead encoder must be reported, not kill this process.
  auto *previous = std::signal(SIGPIPE, SIG_IGN);
  const size_t size = input ? input->size() : output->size();
  size_t at = 0;
  while (at < size) {
    const ssize_t n = input ? ::write(fds[ours], input->data() + at, size - at)
                            : ::read(fds[ours], output->data() + at, size - at);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      break;
    at += size_t(n);
  }
  ::close(fds[ours]);
  int status = 0;
  while (::waitpid(child, &status, 0) < 0 && errno == EINTR)
    ;
  std::signal(SIGPIPE, previous);
  if (WIFEXITED(status) && WEXITSTATUS(status) == 127)
    fail("cannot run the encoder " + ffmpeg);
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || at != size)
    fail("the encoder failed (status " + std::to_string(status) + ")");
}

/// Encodes RGB frames as H.264 / yuv420p / constant frame rate.
void encode(const std::string &ffmpeg, const std::vector<uint8_t> &rgb,
            int64_t width, int64_t height, int64_t fps, int64_t crf,
            const std::string &comment, const fs::path &path) {
  const std::string size = std::to_string(width) + "x" + std::to_string(height);
  const std::string rate = std::to_string(fps);
  runFfmpeg(ffmpeg,
            {"-f",
             "rawvideo",
             "-pix_fmt",
             "rgb24",
             "-s",
             size,
             "-r",
             rate,
             "-i",
             "pipe:0",
             "-vf",
             "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
             "-c:v",
             "libx264",
             "-preset",
             "slow",
             "-crf",
             std::to_string(crf),
             "-r",
             rate,
             "-colorspace",
             "bt709",
             "-color_primaries",
             "bt709",
             "-color_trc",
             "bt709",
             "-color_range",
             "tv",
             "-movflags",
             "+faststart",
             "-metadata",
             "comment=" + comment,
             "-f",
             "mp4",
             path.string()},
            &rgb, nullptr);
  std::error_code ec;
  if (fs::file_size(path, ec) == 0 || ec)
    fail("the encoder wrote no data");
}

/// The picture after an H.264 encoder, as the model saw its first frames in
/// training (crf_compressor.py of the official code).
std::vector<uint8_t> compressed(const std::string &ffmpeg,
                                const std::vector<uint8_t> &rgb, int64_t width,
                                int64_t height) {
  // An MP4 file is not written to a pipe: a file in memory, which the child
  // processes inherit.
  const int fd = ::memfd_create("frame", 0);
  if (fd < 0)
    fail(std::string("memfd_create: ") + std::strerror(errno));
  const std::string file = "/proc/self/fd/" + std::to_string(fd);
  const std::string size = std::to_string(width) + "x" + std::to_string(height);
  std::vector<uint8_t> out(rgb.size());
  try {
    // The settings PyAV has by default.
    const std::string filter = "scale=flags=bilinear,format=";
    runFfmpeg(ffmpeg, {"-f",
                       "rawvideo",
                       "-pix_fmt",
                       "rgb24",
                       "-s",
                       size,
                       "-r",
                       "1",
                       "-i",
                       "pipe:0",
                       "-vf",
                       filter + "yuv420p",
                       "-c:v",
                       "libx264",
                       "-preset",
                       "veryfast",
                       "-crf",
                       "29",
                       "-g",
                       "12",
                       "-threads",
                       "4",
                       "-thread_type",
                       "slice",
                       "-f",
                       "mp4",
                       file},
              &rgb, nullptr);
    runFfmpeg(ffmpeg,
              {"-i", file, "-vf", filter + "rgb24", "-f", "rawvideo", "pipe:1"},
              nullptr, &out);
  } catch (...) {
    ::close(fd);
    throw;
  }
  ::close(fd);
  return out;
}

std::string readFile(const std::string &path, const char *what) {
  std::ifstream in(path, std::ios::binary);
  std::string data;
  if (in && fs::is_regular_file(path))
    data.assign((std::istreambuf_iterator<char>(in)),
                std::istreambuf_iterator<char>());
  if (!in || data.empty())
    fail(std::string("cannot read ") + what + " " + path);
  return data;
}

/// The T5 tokens of the prompt, `count` with the end token and the padding.
std::vector<int64_t> tokenize(const std::string &tokenizerPath,
                              const std::string &prompt, size_t count,
                              std::vector<float> &mask) {
  constexpr int64_t pad = 0, unknown = 2;
  const auto tokenizer = BgeM3Tokenizer::loadFromFile(tokenizerPath);
  std::vector<int64_t> ids, ones;
  auto encodeText = [&](const std::string &text) {
    // [start (T5 has none), tokens, end]
    tokenizer.encode(text, tokenizer.tokenCount(text) + 2, ids, ones);
    ids.erase(ids.begin());
  };
  encodeText(prompt);
  if (std::count(ids.begin(), ids.end(), unknown)) {
    // Which characters: T5 would see all of them as the same unknown token.
    const std::vector<int64_t> whole = ids;
    std::string bad;
    for (size_t i = 0, n; i < prompt.size(); i += n) {
      for (n = 1; i + n < prompt.size() && (prompt[i + n] & 0xC0) == 0x80;)
        ++n;
      const std::string c = prompt.substr(i, n);
      encodeText(c);
      if (std::count(ids.begin(), ids.end(), unknown) && bad.size() < 40 &&
          bad.find(c) == std::string::npos)
        bad += " " + c;
    }
    fail("the text encoder does not know these characters of the prompt:" +
         bad + " (write the prompt in English)");
  }
  if (ids.size() > count)
    fail("the prompt has " + std::to_string(ids.size()) + " tokens, at most " +
         std::to_string(count) + " are possible");
  mask.assign(count, 0.0f);
  std::fill(mask.begin(), mask.begin() + ids.size(), 1.0f);
  ids.resize(count, pad);
  return ids;
}

std::string fileDigest(const fs::path &path) {
  std::ifstream in(path, std::ios::binary);
  const std::string data((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
  if (!in || data.empty())
    fail("cannot read back " + path.string());
  return hexDigest(data.data(), data.size());
}

int64_t peakRssMb(int who) {
  rusage u;
  return ::getrusage(who, &u) == 0 ? u.ru_maxrss / 1024 : -1;
}

template <typename Fn> Fn symbol(void *model, const std::string &name) {
  void *p = ::dlsym(model, ("_mlir_ciface_forward_" + name).c_str());
  if (!p)
    fail("the model library lacks forward_" + name);
  return reinterpret_cast<Fn>(p);
}

/// Blends the title over the last frames; it fades in over half a second.
void overlayTitle(std::vector<uint8_t> &rgb, const std::vector<uint8_t> &title,
                  int64_t frames, int64_t first, int64_t fade) {
  const int64_t pixels = int64_t(title.size()) / 4;
  for (int64_t f = first; f < frames; ++f) {
    const int64_t level = std::min<int64_t>(f - first + 1, fade);
    uint8_t *frame = rgb.data() + f * pixels * 3;
    for (int64_t i = 0; i < pixels; ++i) {
      const int64_t alpha = title[i * 4 + 3] * level;
      for (int c = 0; alpha && c < 3; ++c) {
        const int64_t full = 255 * fade;
        frame[i * 3 + c] =
            uint8_t((title[i * 4 + c] * alpha +
                     frame[i * 3 + c] * (full - alpha) + full / 2) /
                    full);
      }
    }
  }
}

/// Runs `work` on a thread of its own: the thread pool of the model pins the
/// thread that uses it to one core, and the encoder would inherit that.
/// `aiCores`: on the AI cores of the SpacemiT K3. A thread that writes to
/// /proc/set_ai_thread moves to them (VLEN 1024) with the threads it creates;
/// the caller stays on the other cores.
void runOnThread(bool aiCores, const std::function<void()> &work) {
  std::exception_ptr error;
  std::thread([&] {
    try {
      if (aiCores) {
        const int fd = ::open("/proc/set_ai_thread", O_WRONLY | O_CLOEXEC);
        const bool moved = fd >= 0 && ::write(fd, "0", 1) == 1;
        if (fd >= 0)
          ::close(fd);
        if (!moved)
          fail("this package needs the A100 cores of a SpacemiT K3, and "
               "/proc/set_ai_thread is not available: " +
               std::string(std::strerror(errno)));
      }
      work();
    } catch (...) {
      error = std::current_exception();
    }
  }).join();
  if (error)
    std::rethrow_exception(error);
}

} // namespace

void LtxVideoRunner::run(const RunConfig &cfg) {
  const Timer wall;
#ifdef __GLIBC__
  // The model allocates buffers of up to hundreds of MB for every layer. Keep
  // them in the process: to map each anew costs a quarter of its run time.
  ::mallopt(M_MMAP_MAX, 0);
  ::mallopt(M_TRIM_THRESHOLD, 1 << 30);
  ::mallopt(M_ARENA_MAX, 1);
#endif
  const auto blank = [](const std::string &text) {
    return text.find_first_not_of(" \t\r\n") == std::string::npos;
  };
  if (!cfg.prompts.empty())
    fail("one prompt at a time");
  // Without --prompt the inputs are those of the package.
  const bool custom = !cfg.prompt.empty(), picture = !cfg.imagePath.empty();
  if (custom && blank(cfg.prompt))
    fail("--prompt is empty");
  if (picture && !custom)
    fail("--image needs --prompt: describe what happens in the video that "
         "starts with this picture");
  if (cfg.raxPath.empty())
    fail("pass --model <.rax>");
  if (cfg.outputPath.empty())
    fail("pass --output <file.mp4>");

  // ---- the package --------------------------------------------------------
  const ModelManifest m = ModelManifest::loadFromRax(cfg.raxPath);
  const int64_t frames = intAttr(m, "frames"), height = intAttr(m, "height"),
                width = intAttr(m, "width"), fps = intAttr(m, "fps");
  const int64_t lf = (frames - 1) / 8 + 1, lh = height / 32, lw = width / 32;
  const int64_t dim = intAttr(m, "dim"), layers = intAttr(m, "layers"),
                textTokens = intAttr(m, "text_tokens");
  const int64_t cond = lh * lw, tokens = lf * cond;
  constexpr int64_t channels = 128;
  std::vector<float> timesteps = floatsAttr(m, "timesteps");
  const int64_t steps = timesteps.size();
  timesteps.push_back(0.0f);
  const float condNoise = floatAttr(m, "image_cond_noise_scale");
  const float decodeT = floatAttr(m, "decode_timestep");
  const std::vector<float> timeFreq = floatsAttr(m, "timestep_frequencies"),
                           rotaryFreq = floatsAttr(m, "rotary_frequencies");
  if (timeFreq.size() != 128 ||
      int64_t(rotaryFreq.size()) != intAttr(m, "dim") / 6)
    fail("bad manifest: wrong number of frequencies");
  const float decodeNoise = floatAttr(m, "decode_noise_scale");
  const int64_t titleFrames = intAttr(m, "title_frames");
  if (lf * 8 - 7 != frames || lh * 32 != height || lw * 32 != width ||
      cond <= 0 || fps <= 0 || titleFrames > frames)
    fail("inconsistent video size in the manifest");

  // ---- what can fail early must not fail after the inference ---------------
  const fs::path output = cfg.outputPath;
  if (output.extension() != ".mp4")
    fail("--output must name an .mp4 file, got " + output.string());
  const fs::path directory =
      output.has_parent_path() ? output.parent_path() : fs::path(".");
  if (!fs::is_directory(directory))
    fail("the output directory " + directory.string() + " does not exist");
  if (fs::is_directory(output))
    fail("--output names a directory: " + output.string());
  auto sibling = [&](const char *suffix) {
    fs::path p = output;
    return p.replace_filename(output.stem().string() + suffix);
  };
  PendingFile titled(output), record(sibling(".json"));
  // The title belongs to the packaged inputs.
  std::unique_ptr<PendingFile> untitled;
  if (!custom)
    untitled = std::make_unique<PendingFile>(sibling("_untitled.mp4"));
  auto encoder = m.resolvedModuleAttrs.find("encoder_uri");
  if (encoder == m.resolvedModuleAttrs.end() ||
      ::access(encoder->second.c_str(), X_OK) != 0)
    fail("the packaged encoder is missing or not executable" +
         (encoder == m.resolvedModuleAttrs.end() ? std::string()
                                                 : ": " + encoder->second));
  Conditions given;
  std::vector<int64_t> promptIds;
  std::unique_ptr<Weights> textWeights;
  std::vector<float> pixelsIn; // of the picture, in [-1, 1]
  std::string pictureDigest;
  if (custom) {
    const std::string path = constantPath(m, "text_params");
    if (!fs::exists(path))
      fail("--prompt needs the text encoder of this model: put "
           "text_encoder.data into " +
           fs::path(path).parent_path().string() + " (see README.md)");
    textWeights =
        std::make_unique<Weights>(path, intAttr(m, "text_params_bytes"));
    const size_t first = cfg.prompt.find_first_not_of(" \t\r\n"),
                 last = cfg.prompt.find_last_not_of(" \t\r\n");
    given.prompt = cfg.prompt.substr(first, last - first + 1);
    promptIds = tokenize(constantPath(m, "tokenizer"), given.prompt, textTokens,
                         given.textMask);
  } else {
    given = loadConditions(constantPath(m, "conditions"), textTokens, cond,
                           height, width);
  }
  if (picture) {
    const std::string file = readFile(cfg.imagePath, "the picture");
    pictureDigest = hexDigest(file.data(), file.size());
    const auto frame = compressed(
        encoder->second,
        ltx::firstFrame(ltx::decodePicture(file, cfg.imagePath), width, height),
        width, height);
    for (uint8_t v : frame)
      pixelsIn.push_back(float(v) / 127.5f - 1.0f);
  }
  Weights weights(constantPath(m, "params"), intAttr(m, "params_bytes"));

  uint64_t seed = cfg.samplerConfig.seed;
  if (seed > 0xFFFFFFFFull)
    fail("--seed must be below 2^32");
  while (seed == 0)
    seed = std::random_device{}();

  const std::string aiCores = attr(m, "ai_cores");
  if (aiCores != "none" && aiCores != "spacemit_k3")
    fail("bad manifest value ai_cores = " + aiCores);

  std::vector<uint8_t> rgb(frames * height * width * 3);
  llvm::json::Array stepRecords;
  std::string latentDigest;
  double setupSeconds = 0, ditSeconds = 0, vaeSeconds = 0, textSeconds = 0,
         pictureSeconds = 0;
  int64_t ditPeak = 0, vaePeak = 0;
  // Loads the model and computes the frames, all on one thread.
  const auto infer = [&] {
    for (const std::string &dep : m.dependentSoPaths)
      if (!::dlopen(dep.c_str(), RTLD_NOW | RTLD_GLOBAL))
        fail("cannot load " + dep + ": " + ::dlerror());
    // The library stays loaded: its thread pool outlives this call.
    void *model = ::dlopen(m.soPath.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!model)
      fail("cannot load the model " + m.soPath + ": " + ::dlerror());
    const auto prepare = symbol<PrepareFn>(model, "dit_prepare");
    const auto block = symbol<BlockFn>(model, "dit_block");
    const auto final = symbol<FinalFn>(model, "dit_final");
    const auto vae = symbol<VaeFn>(model, "vae_decoder");
    auto offsetOf = [&](const std::string &stage, int64_t index = 0) {
      const int64_t stride = index ? intAttr(m, stage + "_stride") : 0;
      return intAttr(m, stage + "_offset") + index * stride;
    };
    auto section = [&](const std::string &stage, int64_t index = 0) {
      return weights.section(offsetOf(stage, index),
                             intAttr(m, stage + "_bytes"));
    };
    D1 prepareParams = section("dit_prepare"),
       finalParams = section("dit_final"), vaeParams = section("vae_decoder");
    std::vector<D1> blockParams;
    for (int64_t i = 0; i < layers; ++i)
      blockParams.push_back(section("dit_block", i));

    std::cerr << "[ltx-video] " << m.modelName << ": " << width << "x" << height
              << ", " << frames << " frames, " << fps << " fps, " << steps
              << " steps, seed " << seed << "\n[ltx-video] model library "
              << m.soPath << (aiCores == "none" ? "" : " on the A100 cores")
              << "\n[ltx-video] "
              << (picture  ? "from the prompt and the picture " + cfg.imagePath
                  : custom ? std::string("from the prompt")
                           : "conditions sha256 " + given.digest)
              << "\n[ltx-video] prompt: " << given.prompt << "\n";

    // ---- text encoder ------------------------------------------------------
    if (custom) {
      const Timer timer;
      const int64_t blocks = intAttr(m, "text_layers"),
                    bytes = intAttr(m, "t5_block_bytes"),
                    vocabulary = intAttr(m, "vocabulary");
      constexpr int64_t textDim = 4096, heads = 64;
      // The rows of the tokens in the embedding, which is bf16.
      const auto *table = static_cast<const uint16_t *>(textWeights->bytes(
          offsetOf("t5_embedding"), vocabulary * textDim * 2));
      given.text.resize(textTokens * textDim);
      for (int64_t i = 0; i < textTokens; ++i) {
        if (promptIds[i] < 0 || promptIds[i] >= vocabulary)
          fail("the tokenizer does not belong to this text encoder");
        for (int64_t j = 0; j < textDim; ++j) {
          const uint32_t bits = uint32_t(table[promptIds[i] * textDim + j])
                                << 16;
          std::memcpy(&given.text[i * textDim + j], &bits, 4);
        }
      }
      const int64_t pairs = heads * textTokens * textTokens;
      const auto *positions = static_cast<const float *>(
          textWeights->bytes(offsetOf("t5_position"), pairs * 4));
      std::vector<float> pairBias(positions, positions + pairs);
      for (int64_t i = 0; i < pairs; ++i)
        if (given.textMask[i % textTokens] == 0.0f)
          pairBias[i] = -1e9f;
      const auto textBlock = symbol<TextBlockFn>(model, "t5_block");
      const auto textFinal = symbol<TextFinalFn>(model, "t5_final");
      D3 biasDesc =
          describe<3>(pairBias.data(), {heads, textTokens, textTokens});
      D2 in = describe<2>(given.text.data(), {textTokens, textDim});
      Result<2> hidden;
      for (int64_t l = 0; l <= blocks; ++l) {
        const bool block = l < blocks;
        const char *stage = block ? "t5_block" : "t5_final";
        const int64_t at = offsetOf(stage, block ? l : 0);
        textWeights->prefetch(at, 3 * bytes);
        D1 params =
            textWeights->section(at, intAttr(m, stage + std::string("_bytes")));
        D2 out, *from = l ? hidden.desc() : &in;
        if (block)
          textBlock(&out, &params, from, &biasDesc);
        else
          textFinal(&out, &params, from);
        hidden.take(out, stage, {textTokens, textDim});
        textWeights->release(at);
      }
      std::copy_n(hidden.data(), given.text.size(), given.text.begin());
      textWeights.reset();
      dump("text_embedding", given.text.data(), given.text.size());
      textSeconds = timer.seconds();
      std::fprintf(stderr, "[ltx-video] text encoder: %lld tokens, %.2f s\n",
                   (long long)std::count(given.textMask.begin(),
                                         given.textMask.end(), 1.0f),
                   textSeconds);
    }

    // ---- the picture -> the latents of the first frame ----------------------
    if (picture) {
      const Timer timer;
      const auto encodeVae = symbol<EncoderFn>(model, "vae_encoder");
      D1 params = section("vae_encoder");
      dump("picture", pixelsIn.data(), pixelsIn.size());
      D3 in = describe<3>(pixelsIn.data(), {height, width, 3});
      D2 out;
      encodeVae(&out, &params, &in);
      Result<2> moments;
      constexpr int64_t columns = 256; // 128 means, a log variance, padding
      moments.take(out, "vae_encoder", {cond, columns});
      const std::vector<float> mean = floatsAttr(m, "latent_mean"),
                               scale = floatsAttr(m, "latent_std");
      if (mean.size() != size_t(channels) || scale.size() != size_t(channels))
        fail("bad manifest: wrong number of latent statistics");
      // A sample of the posterior, always the same one for a picture.
      std::vector<float> draw(cond * channels); // [channel, token]
      TorchRandn{0}.fill(draw);
      given.firstFrame.resize(cond * channels);
      for (int64_t n = 0; n < cond; ++n) {
        const float *row = moments.data() + n * columns;
        const float deviation =
            std::exp(0.5f * std::clamp(row[channels], -30.0f, 20.0f));
        for (int64_t c = 0; c < channels; ++c)
          given.firstFrame[n * channels + c] =
              (row[c] + deviation * draw[c * cond + n] - mean[c]) / scale[c];
      }
      dump("first_frame", given.firstFrame.data(), given.firstFrame.size());
      pictureSeconds = timer.seconds();
      std::fprintf(stderr, "[ltx-video] picture encoder: %.2f s\n",
                   pictureSeconds);
    }

    // ---- inputs of the transformer ------------------------------------------
    std::vector<float> bias(textTokens), cosTable, sinTable;
    for (int64_t i = 0; i < textTokens; ++i)
      bias[i] = (1.0f - given.textMask[i]) * -10000.0f;
    rotaryTable(lf, lh, lw, float(fps), dim, rotaryFreq, cosTable, sinTable);
    D2 text = describe<2>(given.text.data(), {textTokens, 4096});
    D1 textBias = describe<1>(bias.data(), {textTokens});
    D2 cosDesc = describe<2>(cosTable.data(), {tokens, dim});
    D2 sinDesc = describe<2>(sinTable.data(), {tokens, dim});

    TorchRandn randn{uint32_t(seed)};
    // The first frame is given, or generated like the others.
    const bool conditioned = !given.firstFrame.empty();
    const size_t size = tokens * channels,
                 condSize = conditioned ? cond * channels : 0;
    std::vector<float> x(size), noise(size), features(512);
    randn.fill(x);
    dump("noise", x.data(), size);
    std::copy(given.firstFrame.begin(), given.firstFrame.end(), x.begin());

    // ---- denoising ----------------------------------------------------------
    setupSeconds = wall.seconds();
    const Timer ditTimer;
    for (int64_t s = 0; s < steps; ++s) {
      const Timer stepTimer;
      const float t = timesteps[s], next = timesteps[s + 1];
      // The first frame gets a little noise, which helps the motion to start.
      if (conditioned)
        randn.fill(noise);
      for (size_t i = 0; i < condSize; ++i)
        x[i] = given.firstFrame[i] + condNoise * noise[i] * (t * t);
      // Its tokens are at timestep 0, the others at t.
      timestepFeatures(conditioned ? 0.0f : t, 1000.0f, timeFreq,
                       features.data());
      timestepFeatures(t, 1000.0f, timeFreq, features.data() + 256);

      PrepareResult raw{};
      D2 featureDesc = describe<2>(features.data(), {2, 256});
      D2 latentDesc = describe<2>(x.data(), {tokens, channels});
      prepare(&raw, &prepareParams, &featureDesc, &text, &latentDesc);
      Result<2> emb, ctx, hidden, ada, velocity;
      emb.take(raw.emb, "dit_prepare", {2, dim});
      ctx.take(raw.ctx, "dit_prepare", {textTokens, dim});
      hidden.take(raw.hidden, "dit_prepare", {tokens, dim});
      ada.take(raw.ada, "dit_prepare", {2, 6 * dim});
      for (int64_t l = 0; l < layers; ++l) {
        D2 out;
        block(&out, &blockParams[l], ada.desc(), hidden.desc(), &cosDesc,
              &sinDesc, ctx.desc(), &textBias);
        hidden.take(out, "dit_block", {tokens, dim});
      }
      D2 out;
      final(&out, &finalParams, emb.desc(), hidden.desc());
      velocity.take(out, "dit_final", {tokens, channels});
      const float *v = velocity.data();
      dump("velocity_" + std::to_string(s), v, size);

      // Rectified flow, stochastic: predict x0, then noise it to `next`.
      randn.fill(noise);
      for (size_t i = condSize; i < size; ++i) {
        const float x0 = x[i] - t * v[i];
        x[i] = (1.0f - next) * x0 + next * noise[i];
      }
      dump("latents_" + std::to_string(s), x.data(), size);
      const double seconds = stepTimer.seconds();
      const double velocityRms = rms(v, size);
      std::fprintf(stderr,
                   "[ltx-video] step %lld/%lld: t = %.6f -> %.6f, %lld blocks, "
                   "%.2f s, velocity rms %.4f, latent rms %.4f\n",
                   (long long)s + 1, (long long)steps, t, next,
                   (long long)layers, seconds, velocityRms,
                   rms(x.data() + condSize, size - condSize));
      stepRecords.push_back(llvm::json::Object{{"timestep", t},
                                               {"seconds", seconds},
                                               {"velocity_rms", velocityRms}});
    }
    ditSeconds = ditTimer.seconds();
    latentDigest = hexDigest(x.data(), size * sizeof(float));
    ditPeak = peakRssMb(RUSAGE_SELF);
    weights.release(intAttr(m, "vae_decoder_offset"));

    // ---- VAE decoder --------------------------------------------------------
    const Timer vaeTimer;
    randn.fill(noise); // in the order [channel, token]
    for (int64_t n = 0; n < tokens; ++n)
      for (int64_t c = 0; c < channels; ++c) {
        float &value = x[n * channels + c];
        value =
            value * (1.0f - decodeNoise) + noise[c * tokens + n] * decodeNoise;
      }
    dump("vae_input", x.data(), size);
    timestepFeatures(decodeT, floatAttr(m, "decode_timestep_scale"), timeFreq,
                     features.data());
    {
      D4 latentDesc = describe<4>(x.data(), {lf, lh, lw, channels}), out;
      D2 featureDesc = describe<2>(features.data(), {1, 256});
      vae(&out, &vaeParams, &latentDesc, &featureDesc);
      Result<4> pixels;
      pixels.take(out, "vae_decoder", {frames, height, width, 3});
      dump("pixels", pixels.data(), pixels.size());
      for (size_t i = 0; i < rgb.size(); ++i)
        rgb[i] = uint8_t(
            std::clamp((pixels.data()[i] + 1.0f) * 127.5f, 0.0f, 255.0f) +
            0.5f);
    }
    vaeSeconds = vaeTimer.seconds();
    vaePeak = peakRssMb(RUSAGE_SELF);
    std::fprintf(stderr, "[ltx-video] VAE decoder: %lld frames, %.2f s\n",
                 (long long)frames, vaeSeconds);
  };
  runOnThread(aiCores != "none", infer);

  // ---- title and encoding -------------------------------------------------
  const Timer encodeTimer;
  const int64_t crf = intAttr(m, "crf");
  const std::string comment =
      "Machine-generated video (AI): LTX-Video 2B 0.9.6 distilled compiled "
      "with Buddy Compiler; seed " +
      std::to_string(seed);
  if (untitled) {
    encode(encoder->second, rgb, width, height, fps, crf,
           comment + "; no title", untitled->temporary());
    overlayTitle(rgb, given.title, frames, frames - titleFrames,
                 std::max<int64_t>(fps / 2, 1));
  }
  encode(encoder->second, rgb, width, height, fps, crf,
         comment + (untitled ? "; title added after the inference" : ""),
         titled.temporary());
  const double encodeSeconds = encodeTimer.seconds();

  const std::string digest = fileDigest(titled.temporary());
  llvm::json::Object info{
      {"model", m.modelName},
      {"output", output.filename().string()},
      {"output_sha256", digest},
      {"seed", int64_t(seed)},
      {"width", width},
      {"height", height},
      {"frames", frames},
      {"fps", fps},
      {"layers", layers},
      {"steps", std::move(stepRecords)},
      {"prompt", llvm::json::fixUTF8(given.prompt)},
      {"latents_sha256", latentDigest},
      {"setup_seconds", setupSeconds},
      {"text_encoder_seconds", textSeconds},
      {"picture_encoder_seconds", pictureSeconds},
      {"dit_seconds", ditSeconds},
      {"vae_seconds", vaeSeconds},
      {"title_and_encode_seconds", encodeSeconds},
      {"wall_seconds", wall.seconds()},
      {"peak_rss_mb_after_dit", ditPeak},
      {"peak_rss_mb_after_vae", vaePeak},
      {"peak_rss_mb", peakRssMb(RUSAGE_SELF)},
      {"peak_rss_mb_encoder_process", peakRssMb(RUSAGE_CHILDREN)}};
  if (untitled) {
    info["untitled_sha256"] = fileDigest(untitled->temporary());
    info["conditions_sha256"] = given.digest;
    info["title_first_frame"] = frames - titleFrames;
  }
  if (picture)
    info["picture_sha256"] = pictureDigest;
  {
    std::error_code ec;
    llvm::raw_fd_ostream out(record.temporary().string(), ec);
    if (!ec)
      out << llvm::formatv("{0:2}", llvm::json::Value(std::move(info))) << "\n";
    out.close();
    if (ec || out.has_error()) {
      out.clear_error();
      fail("cannot write " + record.target().string());
    }
  }
  if (untitled)
    untitled->commit();
  record.commit();
  titled.commit(); // last: its presence means that everything succeeded

  std::fprintf(stderr,
               "[ltx-video] prompt %.1f s, picture %.1f s, DiT %.1f s, "
               "VAE %.1f s, encoding %.1f s, "
               "total %.1f s, peak RSS %lld MB (encoder process %lld MB)\n",
               textSeconds, pictureSeconds, ditSeconds, vaeSeconds,
               encodeSeconds, wall.seconds(), (long long)peakRssMb(RUSAGE_SELF),
               (long long)peakRssMb(RUSAGE_CHILDREN));
  std::cout << output.string() << "\nsha256 " << digest << std::endl;
}

} // namespace runtime
} // namespace buddy

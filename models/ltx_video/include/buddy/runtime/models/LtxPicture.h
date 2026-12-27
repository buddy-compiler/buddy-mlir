//===- LtxPicture.h - The first frame of LTX-Video from a picture ---------===//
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
// Reads a picture as load_image_to_tensor_with_resize_and_crop of
// Lightricks/LTX-Video does: crop the center to the aspect ratio of the video,
// resize with the bicubic filter of Pillow (the same integer arithmetic), blur
// a little. The caller sends the result through an H.264 encoder, the last
// step there. One difference: a JPEG is turned as its EXIF orientation says.
//
// The including .cpp defines STB_IMAGE_IMPLEMENTATION and includes
// stb_image.h first.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_RUNTIME_MODELS_LTXPICTURE_H
#define BUDDY_RUNTIME_MODELS_LTXPICTURE_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace buddy {
namespace runtime {
namespace ltx {

struct Picture {
  int64_t width = 0, height = 0;
  std::vector<uint8_t> rgb;
};

/// The EXIF orientation (1 to 8) of a JPEG file, 1 if it has none.
inline int exifOrientation(const std::string &file) {
  auto byte = [&](size_t at) -> uint32_t {
    return at < file.size() ? uint8_t(file[at]) : 0;
  };
  if (byte(0) != 0xFF || byte(1) != 0xD8)
    return 1;
  for (size_t at = 2; byte(at) == 0xFF && byte(at + 1) != 0xDA;) {
    const size_t size = byte(at + 2) << 8 | byte(at + 3);
    if (byte(at + 1) == 0xE1 && file.compare(at + 4, 6, "Exif\0\0", 6) == 0) {
      const size_t tiff = at + 10;
      const bool little = byte(tiff) == 'I';
      auto number = [&](size_t p, int bytes) {
        uint32_t v = 0;
        for (int i = 0; i < bytes; ++i)
          v = v << 8 | byte(tiff + p + (little ? bytes - 1 - i : i));
        return v;
      };
      const size_t directory = number(4, 4);
      for (uint32_t i = 0, n = number(directory, 2); i < n; ++i) {
        const size_t entry = directory + 2 + size_t(i) * 12;
        if (tiff + entry >= file.size())
          break;
        if (number(entry, 2) == 0x0112) {
          const uint32_t v = number(entry + 8, 2);
          return v >= 1 && v <= 8 ? int(v) : 1;
        }
      }
      return 1;
    }
    if (size < 2)
      break;
    at += 2 + size;
  }
  return 1;
}

inline Picture turned(const Picture &in, int orientation) {
  if (orientation == 1)
    return in;
  Picture out;
  const bool swap = orientation >= 5;
  const int64_t w = in.width, h = in.height;
  out.width = swap ? h : w;
  out.height = swap ? w : h;
  out.rgb.resize(in.rgb.size());
  for (int64_t y = 0; y < out.height; ++y)
    for (int64_t x = 0; x < out.width; ++x) {
      int64_t sx = swap ? y : x, sy = swap ? x : y;
      if (orientation == 2 || orientation == 3 || orientation == 7 ||
          orientation == 8)
        sx = w - 1 - sx;
      if (orientation == 3 || orientation == 4 || orientation == 6 ||
          orientation == 7)
        sy = h - 1 - sy;
      std::memcpy(&out.rgb[(y * out.width + x) * 3], &in.rgb[(sy * w + sx) * 3],
                  3);
    }
  return out;
}

/// Decodes the bytes of a PNG, JPEG or BMP file; transparency is dropped.
inline Picture decodePicture(const std::string &file, const std::string &name) {
  int w = 0, h = 0, channels = 0;
  std::unique_ptr<uint8_t, void (*)(void *)> data(
      stbi_load_from_memory(reinterpret_cast<const uint8_t *>(file.data()),
                            int(file.size()), &w, &h, &channels, 3),
      stbi_image_free);
  if (!data)
    throw std::runtime_error("cannot read the picture " + name + " (" +
                             stbi_failure_reason() + "); use PNG or JPEG");
  Picture p;
  p.width = w;
  p.height = h;
  p.rgb.assign(data.get(), data.get() + size_t(w) * h * 3);
  return turned(p, exifOrientation(file));
}

/// One pass of the bicubic resize of Pillow (ImagingResample, 8 bits per
/// channel): `lines` lines of `in` pixels, `step` bytes between the pixels of
/// a line and `stride` between lines.
inline std::vector<uint8_t> resampleLines(const std::vector<uint8_t> &src,
                                          int64_t in, int64_t out,
                                          int64_t lines, bool vertical) {
  constexpr int bits = 32 - 8 - 2;
  const double scale = double(in) / double(out), filter = std::max(scale, 1.0);
  const double support = 2.0 * filter;
  auto cubic = [](double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0)
      return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0)
      return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
  };
  std::vector<uint8_t> dst(size_t(out) * lines * 3);
  std::vector<double> weight;
  std::vector<int32_t> k;
  for (int64_t o = 0; o < out; ++o) {
    const double center = (double(o) + 0.5) * scale;
    const int64_t first = std::max<int64_t>(int64_t(center - support + 0.5), 0);
    const int64_t last = std::min<int64_t>(int64_t(center + support + 0.5), in);
    weight.assign(last - first, 0);
    double sum = 0;
    for (int64_t i = first; i < last; ++i)
      sum += weight[i - first] =
          cubic((double(i) - center + 0.5) * (1.0 / filter));
    k.resize(weight.size());
    for (size_t i = 0; i < k.size(); ++i) {
      const double v = weight[i] / sum * double(1 << bits);
      k[i] = int32_t(v < 0 ? v - 0.5 : v + 0.5);
    }
    for (int64_t line = 0; line < lines; ++line)
      for (int c = 0; c < 3; ++c) {
        int64_t s = int64_t(1) << (bits - 1);
        for (size_t i = 0; i < k.size(); ++i) {
          const int64_t at = first + int64_t(i);
          s += int64_t(k[i]) *
               src[(vertical ? at * lines + line : line * in + at) * 3 + c];
        }
        dst[(vertical ? o * lines + line : line * out + o) * 3 + c] =
            uint8_t(std::clamp<int64_t>(s >> bits, 0, 255));
      }
  }
  return dst;
}

/// The center of the picture at the size of the video, blurred.
inline std::vector<uint8_t> firstFrame(const Picture &in, int64_t width,
                                       int64_t height) {
  const double aspect = double(width) / double(height);
  int64_t w = in.width, h = in.height;
  if (double(w) / double(h) > aspect)
    w = int64_t(double(h) * aspect);
  else
    h = int64_t(double(w) / aspect);
  if (w < 1 || h < 1)
    throw std::runtime_error("the picture is too narrow");
  const int64_t x0 = (in.width - w) / 2, y0 = (in.height - h) / 2;
  std::vector<uint8_t> rgb(size_t(w) * h * 3);
  for (int64_t y = 0; y < h; ++y)
    std::memcpy(&rgb[y * w * 3], &in.rgb[((y0 + y) * in.width + x0) * 3],
                w * 3);
  if (w != width)
    rgb = resampleLines(rgb, w, width, h, false);
  if (h != height)
    rgb = resampleLines(rgb, h, height, width, true);

  // gaussian_blur of torchvision: 3 x 3, sigma 1, the border reflected
  const float side = std::exp(-0.5f), sum = 1.0f + 2.0f * side;
  const float k[3] = {side / sum, 1.0f / sum, side / sum};
  auto reflect = [](int64_t i, int64_t n) {
    return i < 0 ? -i : i >= n ? 2 * n - 2 - i : i;
  };
  std::vector<uint8_t> out(rgb.size());
  for (int64_t y = 0; y < height; ++y)
    for (int64_t x = 0; x < width; ++x)
      for (int c = 0; c < 3; ++c) {
        float v = 0;
        for (int dy = 0; dy < 3; ++dy)
          for (int dx = 0; dx < 3; ++dx)
            v += k[dy] * k[dx] *
                 (float(rgb[(reflect(y + dy - 1, height) * width +
                             reflect(x + dx - 1, width)) *
                                3 +
                            c]) /
                  255.0f);
        // to 8 bits for the encoder, rounded down
        out[(y * width + x) * 3 + c] =
            uint8_t(std::clamp(v * 255.0f, 0.0f, 255.0f));
      }
  return out;
}

} // namespace ltx
} // namespace runtime
} // namespace buddy

#endif // BUDDY_RUNTIME_MODELS_LTXPICTURE_H

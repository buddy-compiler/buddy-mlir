//===- ImagePreprocess.h - Pure C++ Qwen3-VL image preprocessing ---------===//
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
// Reproduces, in pure C++, the exact tensor that
// codegen/qwen3_vl_codegen.py's cmd_preprocess() extracts for pixel_values:
//
//   PIL.Image.open(path).convert("RGB").resize((448, 224))
//     -> Qwen2VLImageProcessorFast.preprocess(...)
//
// For the pinned canonical size (448x224 = 14x28 patches, both already
// multiples of patch_size*merge_size=32), the HF processor's internal
// `smart_resize` is a no-op, so the *only* resize that ever actually runs is
// the PIL `.resize()` call above. That makes an exact Pillow-bicubic port
// (not merely a "good enough" resize) the correct target, not just a nice
// to have.
//
// - Image decode: stb_image.h (thirdparty/include), vendored from
//   llama.cpp's tools/mtmd, same as its multimodal image loading path.
// - Bicubic resize: ported from llama.cpp's tools/mtmd/mtmd-image.cpp
//   `resize_bicubic_pillow`, itself adapted from Pillow's
//   src/libImaging/Resample.c (filter a=-0.5, separable two-pass,
//   fixed-point accumulation) to bit-match `Image.resize()`.
// - Normalize: image_mean = image_std = 0.5 for all channels (see
//   preprocessor_config.json), i.e. v = pixel/255*2 - 1.
// - Patchify: mirrors Qwen2VLImageProcessor._preprocess's view/permute/
//   reshape (patch_size=16, temporal_patch_size=2, merge_size=2). A static
//   image has no temporal axis, so the HF preprocessor duplicates the single
//   frame across both temporal slots; this implementation just writes the
//   same pixel twice instead of allocating the duplicate frame.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_MODELS_QWEN3_VL_IMAGE_PREPROCESS_H
#define BUDDY_MODELS_QWEN3_VL_IMAGE_PREPROCESS_H

#include "../common/ImagePreprocess.h"

namespace buddy {
namespace runtime {
namespace qwen3vl_image {

// Decodes `imagePath`, resizes to the pinned Qwen3-VL vision grid
// (448 wide x 224 tall), normalizes with mean=std=0.5, and patchifies into
// the [392, 1536] layout the compiled vision encoder expects. Throws
// std::runtime_error on decode failure.
inline void preprocessImage(const std::string &imagePath,
                            std::vector<float> &pixelValues) {
  constexpr int kCanonW = 448, kCanonH = 224;
  constexpr int kPatchSize = 16, kMergeSize = 2, kTemporalPatchSize = 2;
  constexpr int kGridH = kCanonH / kPatchSize; // 14
  constexpr int kGridW = kCanonW / kPatchSize; // 28
  constexpr int kNumPatches = kGridH * kGridW; // 392
  constexpr int kPatchDim =
      3 * kTemporalPatchSize * kPatchSize * kPatchSize; // 1536

  auto source = image::loadRGB(imagePath);
  if (!source)
    throw std::runtime_error("qwen3_vl: failed to decode image: " + imagePath +
                             " (" + stbi_failure_reason() + ")");
  auto resized = image::resizeBicubicPillow(*source, kCanonW, kCanonH);

  pixelValues.assign(static_cast<size_t>(kNumPatches) * kPatchDim, 0.0f);
  const int hOuterN = kGridH / kMergeSize; // 7
  const int wOuterN = kGridW / kMergeSize; // 14
  for (int hOuter = 0; hOuter < hOuterN; hOuter++) {
    for (int wOuter = 0; wOuter < wOuterN; wOuter++) {
      for (int hMerge = 0; hMerge < kMergeSize; hMerge++) {
        for (int wMerge = 0; wMerge < kMergeSize; wMerge++) {
          int patchIdx =
              ((hOuter * wOuterN + wOuter) * kMergeSize + hMerge) * kMergeSize +
              wMerge;
          float *dst =
              pixelValues.data() + static_cast<size_t>(patchIdx) * kPatchDim;
          int rowBase = hOuter * kMergeSize * kPatchSize + hMerge * kPatchSize;
          int colBase = wOuter * kMergeSize * kPatchSize + wMerge * kPatchSize;
          for (int c = 0; c < 3; c++) {
            for (int t = 0; t < kTemporalPatchSize; t++) {
              float *plane =
                  dst + (static_cast<size_t>(c) * kTemporalPatchSize + t) *
                            kPatchSize * kPatchSize;
              for (int hp = 0; hp < kPatchSize; hp++) {
                const uint8_t *row = resized.pixel(colBase, rowBase + hp);
                for (int wp = 0; wp < kPatchSize; wp++) {
                  uint8_t v = row[wp * 3 + c];
                  plane[hp * kPatchSize + wp] =
                      static_cast<float>(v) / 127.5f - 1.0f;
                }
              }
            }
          }
        }
      }
    }
  }
}

} // namespace qwen3vl_image
} // namespace runtime
} // namespace buddy

#endif // BUDDY_MODELS_QWEN3_VL_IMAGE_PREPROCESS_H

//===- LtxVideoRunner.h - LTX-Video text/image-to-video runner ------------===//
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

#ifndef BUDDY_RUNTIME_MODELS_LTXVIDEORUNNER_H
#define BUDDY_RUNTIME_MODELS_LTXVIDEORUNNER_H

#include "buddy/runtime/core/InferenceRunner.h"

namespace buddy {
namespace runtime {

/// Generates a video with LTX-Video (2B, distilled) from a prompt and, if one
/// is given, its first frame.
///
/// The compiled model provides the text encoder (t5_block called once per
/// layer, t5_final), the VAE (vae_encoder, vae_decoder) and the transformer
/// (dit_prepare, dit_block called once per layer, dit_final). The runner owns
/// the tokenizer, the preparation of the picture, the noise, the scheduler
/// and the MP4 encoding (the packaged ffmpeg).
///
/// Made for a process of its own, as buddy-cli is. run() changes the process:
/// it sets malloc options (M_MMAP_MAX, M_TRIM_THRESHOLD, M_ARENA_MAX), which
/// glibc cannot read back to restore them, so that freed memory stays in the
/// process; and the model library with its thread pool stays loaded.
class LtxVideoRunner : public InferenceRunner {
public:
  void run(const RunConfig &cfg) override;
};

} // namespace runtime
} // namespace buddy

#endif // BUDDY_RUNTIME_MODELS_LTXVIDEORUNNER_H

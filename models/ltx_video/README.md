# LTX-Video on RISC-V (`models/ltx_video`)

Text and image to video with [LTX-Video 2B 0.9.6 distilled](https://huggingface.co/Lightricks/LTX-Video),
compiled by Buddy-MLIR for RISC-V Vector and the matrix engine (IME) of the
SpacemiT K3, and run by `buddy-cli`:

```bash
CLI="./bin/buddy-cli --model ./models/ltx_video/ltx_video.rax --seed 2027"
# text to video
$CLI --output fox.mp4 --prompt "A red fox walks through a snowy forest ..."
# image to video: the picture is the first frame
$CLI --output rover.mp4 --image rover.jpg --prompt "A lunar rover drives ..."
# the prompt, the first frame and the title of the package
$CLI --output new_year_2027.mp4
```

- `--prompt`: up to 255 tokens (about 180 words), in English: the text encoder
  (T5) knows few other languages, and characters it does not know are an
  error. Describe the subject, what moves, the light and the camera in a few
  full sentences. It needs `text_encoder.data` (9.5 GB), an optional part of a
  package.
- `--image`: PNG, JPEG or BMP, only together with `--prompt`. The video starts
  with this picture; it is not a reference for a style or a person. The center
  is cropped to 16:9 and scaled to 512 x 288.
- `--seed`: another seed gives another video (0: a random one, printed). The
  same inputs give the same file on the same machine.

Next to `--output NAME.mp4`, in a directory that must exist, a run writes
`NAME.json`: prompt, seed, time of every step, peak memory, SHA-256. With the
inputs of the package the video has a title over its last 18 frames, and
`NAME_untitled.mp4` has the same frames without it.

512 x 288, 49 frames, 12 fps (4.08 s), H.264 yuv420p, 8 denoising steps,
guidance 1. The output is written to a temporary file and renamed when it is
complete, so a failed run leaves no video.

## What runs where

| Step | By |
| --- | --- |
| prompt -> tokens -> embedding | tokenizer in the runner, T5 v1.1 XXL encoder compiled by Buddy-MLIR |
| picture -> latents of the first frame | runner, the packaged `ffmpeg` (the model expects a picture that went through H.264), VAE encoder compiled by Buddy-MLIR |
| noise, conditioning, scheduler | runner |
| 28 DiT blocks at each of the 8 steps, VAE decoder | compiled by Buddy-MLIR |
| title (inputs of the package only), H.264 / MP4 | runner, the packaged `ffmpeg` |

All of it runs on the board. For a run without `--prompt`, `conditions.bin`
holds the T5 embedding of a prompt, the latents of a first frame and the
picture of a title, prepared on a development machine: encodings of inputs, no
result of the model.

## Two builds

| Spec | Runs on | Matrix products |
| --- | --- | --- |
| `specs/k3_ime_512x288.json` | the A100 cores of the SpacemiT K3 | matrix engine, `codegen/ltx_ime.py` |
| `specs/bf16_512x288.json` | any RVV 1.0 CPU, VLEN 128 to 1024 | RVV, `codegen/ltx_kernels.py` |

Everything else (norms, activations, softmax, ...) is RVV code in both. In
the K3 build the runner moves the inference to the A100 cores by itself
(`/proc/set_ai_thread`); reading the package, the title and the encoder stay
on the other cores.

Precision: sums are f32 in both builds. The RVV build multiplies the bf16
weights of the checkpoint with f32 activations. The matrix engine multiplies
fp16: the weights fit in it, and an activation of the transformer is split in
two fp16 values that hold 22 bits of it together (one fp16 value is not
enough: the final latents are off by 10 %). The convolutions of the VAE
decoder take their input as one fp16 value. The weights of T5 are bf16 values
and are kept exactly.

## Running a package

Target: a SpacemiT K3 with SpacemiT's Linux and glibc 2.38 or later (the
other build: riscv64 Linux with RVV 1.0, Zfh and Zvfh). `libstdc++`, the MLIR
runtime libraries and a static `ffmpeg` are in the package; nothing is
installed or downloaded. It takes 5.1 GB of disk, 14.6 GB with the text
encoder, and up to 5.2 GB of memory.

```bash
tar --zstd -xf ruyiai-k3-ltx-video-2027.tar.zst
# for --prompt: unpacks into the same directory
tar --zstd -xf ruyiai-k3-ltx-video-2027-text-encoder.tar.zst
cd ruyiai-k3-ltx-video-2027
sha256sum --quiet -c SHA256SUMS TEXT_ENCODER.SHA256
./bin/buddy-cli --model ./models/ltx_video/ltx_video.rax --seed 2027 \
  --output ./output/new_year_2027.mp4
```

Model files are found relative to the `.rax`, `--output` relative to the
current directory; the directory can be moved.

Measured on a SpacemiT K3 with 32 GB (seed 2027, 8 threads, files on a RAM
disk, December 2026):

| | K3 build, A100 cores | RVV build, X100 cores |
| --- | --- | --- |
| Text encoder (`--prompt`) | 3.6 s | not measured |
| Picture encoder (`--image`) | 1.0 s | not measured |
| DiT, 8 steps of 28 blocks | 35 s | 241 s |
| VAE decoder | 13 s | 101 s |
| Encoding (X100 cores), without / with a title | 2 / 4 s | - / 5 s |
| Total: text / text and image / inputs of the package | 54 / 56 / 53 s | - / - / 347 s |

From a disk the first run also reads 9.5 GB for `--prompt` and 5 GB for the
rest.

Relative L2 error against the official pipeline in f32, K3 build, on the same
inputs (limits: 2e-2 for the latents, 5e-2 for the frames):

| | text | text and image | inputs of the package |
| --- | --- | --- | --- |
| T5 embedding | 8.8e-6 | 9.4e-6 | - |
| Latents of the first frame | - | 1.8e-4 | - |
| Final latents | 4.9e-4 | 1.2e-2 | 5.7e-4 |
| Decoded frames | 4.8e-4 | 2.3e-3 | 3.6e-4 |

For the column "text and image" the official pipeline got the picture as the
packaged `ffmpeg` compressed it. Another build of x264 compresses it a little
differently (by 1.3 of 255 on average), and the model is sensitive to that:
such a video shows the same scene and motion, but not the same pixels.

The matrix kernels use the TCM of the A100 cores when they get it. Without it
(another process holds it, or fewer than 8 threads) the results are the same
and a DiT block takes 3 to 4 times as long.

## Building

1. Weights, at revision `8984fa25007f376c1a299016d0957a37a2f797bb` of
   `Lightricks/LTX-Video`: `ltxv-2b-0.9.6-distilled-04-25.safetensors`
   (SHA-256 `94891bd4bd08de30d484befbfc54fdcffe6d1596a131baad700b9baa5e1de86b`,
   checked by the importer), `text_encoder/` and `tokenizer/`.
2. The encoder: `package/build_ffmpeg.sh <riscv gnu toolchain> <source dir>`.
3. The conditions, see "Other inputs in the package".
4. The model, with the cross-compilation set up as in
   [CrossCompilingRaxFile.md](../../docs/CrossCompilingRaxFile.md):

   ```bash
   python3 tools/buddy-codegen/build_model.py \
     --spec models/ltx_video/specs/k3_ime_512x288.json --build-dir build \
     --target ltx_video_rax --is-rvv-crosscompile \
     --riscv-gnu-toolchain ${BUILD_RISCV_GNU_TOOLCHAIN_DIR} \
     --riscv-mlir-c-runner-utils ${RISCV_MLIR_C_RUNNER_UTILS} \
     --riscv-llvm-build-dir ${RISCV_LLVM_BUILD_DIR} \
     --buddy-mlir-build-dir ${BUDDY_MLIR_BUILD_DIR} \
     --cmake-args=-GNinja --cmake-args=-DCMAKE_BUILD_TYPE=Release \
     --cmake-args=-DBUDDY_RISCV_VLEN=1024 \
     --cmake-args=-DBUDDY_RISCV_ENABLE_ZFH_ZVFH=ON \
     --cmake-args=-DBUDDY_RAX_EMBED_PAYLOAD=OFF \
     --cmake-args=-DBUDDY_LTX_VIDEO_CHECKPOINT=<...>.safetensors \
     --cmake-args=-DBUDDY_LTX_VIDEO_TEXT_ENCODER=<directory of both> \
     --cmake-args=-DBUDDY_LTX_VIDEO_CONDITIONS=<...>/conditions.bin \
     --cmake-args=-DBUDDY_LTX_VIDEO_FFMPEG=<...>/prefix/ffmpeg
   make riscv-cli
   ```

   The RVV build takes its spec instead, without the two `BUDDY_RISCV`
   options. A default build of Buddy-MLIR does not build this model nor download
   anything.
5. The package: `package/make_package.sh` (usage in the script).

`specs/bf16_256x256_debug.json` (17 frames) is a small size for development.

## Other inputs in the package

`conditions.bin` is what a run without `--prompt` uses. It also has a title.

`codegen/prepare_conditions.py` needs a clone of
[LTX-Video](https://github.com/Lightricks/LTX-Video) at
`50f0aef1297574a4b29acbdb874e3a363a6d5f2e` and its Python environment
(torch 2.6.0, diffusers 0.33.1, transformers 4.51.3, av, pycairo); a GPU
helps. The commands run in this directory, or in `tools/` of a package.

```bash
python assets/make_first_frame.py --font Montserrat-Bold.ttf -o first_frame.png
python codegen/prepare_conditions.py --ltx-repo LTX-Video \
  --checkpoint ltxv-2b-0.9.6-distilled-04-25.safetensors \
  --text-encoder <dir with text_encoder/ and tokenizer/> \
  --spec specs/k3_ime_512x288.json --image first_frame.png \
  --prompt "$(cat prompt.txt)" --title "Happy New Year 2027" \
  --subtitle "RuyiAI × Buddy Compiler" --font Montserrat-Bold.ttf \
  -o conditions.bin
```

Then replace `models/ltx_video/conditions.bin` of the package; the model is
not rebuilt. Without `--image` it is text to video. Size, frame count and
frame rate are compiled in.

## Tests

- `tests/Python/test_ltx_video.py` (in `check-buddy`): options of `buddy-cli`,
  manifest, lowering of the kernels.
- `tests/run_kernel_test.sh`: the kernels against numpy under qemu, VLEN 128
  to 1024 (the RVV build).
- `tests/build_stage_test.sh` and `tests/stage_test.py`: one stage against
  PyTorch, on a board; `--ime` for the K3 build.
- `tests/reference_run.py`: the official pipeline on `conditions.bin` with the
  same noise; `reference_run.py compare` checks the tensors that the runner
  writes to `$BUDDY_LTX_DUMP_DIR`.

## Licences

The weights are under the LTXV Open Weights License 0.X (use restrictions in
its Attachment A; companies with annual revenue of 10 million USD or more need
a commercial licence from Lightricks). `arg0.data` is a modified form of the
checkpoint: the same values in another layout. T5 v1.1 (`text_encoder.data`,
`tokenizer.json`) is under Apache-2.0. Videos are machine-generated
and should be disclosed as such. `ffmpeg` is built with x264 and is
GPL-2.0-or-later. Montserrat is under the SIL Open Font License 1.1.

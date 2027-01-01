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
```

- `--prompt`: up to 255 tokens (about 180 words), in English: the text encoder
  (T5) knows few other languages, and characters it does not know are an
  error. Describe the subject, what moves, the light and the camera in a few
  full sentences. Without `--prompt`, `buddy-cli` asks for it.
- `--image`: PNG, JPEG or BMP, only together with `--prompt`. The video starts
  with this picture; it is not a reference for a style or a person. The center
  is cropped to 16:9 and scaled to 512 x 288.
- `--seed`: another seed gives another video (0: a random one, printed). The
  same inputs give the same file on the same machine.

Next to `--output NAME.mp4`, in a directory that must exist, a run writes
`NAME.json`: prompt, seed, time of every step, peak memory, SHA-256.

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
| H.264 / MP4 | runner, the packaged `ffmpeg` |

All of it runs on the board.

## Two builds

| Spec | Runs on | Matrix products |
| --- | --- | --- |
| `specs/k3_ime_512x288.json` | the A100 cores of the SpacemiT K3 | matrix engine, `codegen/ltx_ime.py` |
| `specs/bf16_512x288.json` | any RVV 1.0 CPU, VLEN 128 to 1024 | RVV, `codegen/ltx_kernels.py` |

Only these products and the attention are kernels; `ltx_kernels.py` says what
the compiler lacks for each of them. Everything else (norms, activations,
rotary embedding, ...) is compiled from PyTorch to RVV by Linalg -> VIR. In the
K3 build the runner moves the inference to the A100 cores by itself
(`/proc/set_ai_thread`); reading the package and the encoder stay on the
other cores.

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
installed or downloaded. It takes 14.6 GB of disk and up to 5.2 GB of
memory.

```bash
tar --zstd -xf ruyiai-k3-ltx-video.tar.zst
cd ruyiai-k3-ltx-video
sha256sum --quiet -c SHA256SUMS
./bin/buddy-cli --model ./models/ltx_video/ltx_video.rax --seed 2027 \
  --prompt "A red fox walks through a snowy forest at sunrise." \
  --output ./output/fox.mp4
```

Model files are found relative to the `.rax`, `--output` relative to the
current directory; the directory can be moved.

Measured on a SpacemiT K3 with 32 GB (seed 2027, 8 threads, files on a RAM
disk, December 2026):

| | K3 build, A100 cores | RVV build, X100 cores |
| --- | --- | --- |
| Text encoder | 3.1 s | not measured |
| Picture encoder (`--image`) | 0.9 s | not measured |
| DiT, 8 steps of 28 blocks | 34 s | 241 s |
| VAE decoder | 5.5 s | 101 s |
| H.264 (X100 cores) | 2 s | not measured |
| Total: text / text and image | 46 / 47 s | not measured |

From a disk the first run also reads the 14.6 GB of weights.

The runner moves the inference to the A100 cores by itself. Do not write to
`/proc/set_ai_thread` in the shell before: the encoder would run on those
cores too, and take 5 s instead of 2 s.

The `.rax`, the libraries and the `.data` files belong together: with those of
another build (other weights, video size or cores) the run stops with an error
before it computes anything. The check reads 1024 pages of each weight file;
`sha256sum -c SHA256SUMS` in the package finds damaged files.

Relative L2 error against the official pipeline in f32, K3 build, on the same
inputs. `tests/reference_run.py compare` prints it for every tensor of every
step, each with a limit:

| | text | text and image |
| --- | --- | --- |
| T5 embedding | 1.2e-5 | 1.3e-5 |
| Latents of the first frame | - | 1.8e-4 |
| Final latents | 4.2e-4 | 1.2e-2 |
| Decoded frames | 4.3e-4 | 2.3e-3 |

For the column "text and image" the official pipeline got the picture as the
packaged `ffmpeg` compressed it: this measures the compiled model. From the
same JPEG file, each side with its own preparation, the compressed pictures
differ by 1.3 of 255 on average, as the builds of x264 differ. The model is
sensitive to that: the final latents differ by 0.39 and the frames by 0.15.
Such a video shows the same scene and motion, but not the same pixels.

The matrix kernels use the TCM of the A100 cores when they get it. Without it
(another process holds it, or fewer than 8 threads) the results are the same,
a DiT block takes 3 to 4 times as long, and the VAE decoder twice as long.

## Building

1. Weights, at revision `8984fa25007f376c1a299016d0957a37a2f797bb` of
   `Lightricks/LTX-Video`: `ltxv-2b-0.9.6-distilled-04-25.safetensors`
   (SHA-256 `94891bd4bd08de30d484befbfc54fdcffe6d1596a131baad700b9baa5e1de86b`,
   checked by the importer), `text_encoder/` and `tokenizer/`.
2. The encoder: `package/build_ffmpeg.sh <riscv gnu toolchain> <source dir>`.
3. The model, with the cross-compilation set up as in
   [CrossCompilingRaxFile.md](../../docs/CrossCompilingRaxFile.md):

   ```bash
   CMAKE_GENERATOR=Ninja python3 tools/buddy-codegen/build_model.py \
     --spec models/ltx_video/specs/k3_ime_512x288.json --build-dir build \
     --target ltx_video_rax --is-rvv-crosscompile \
     --riscv-gnu-toolchain ${BUILD_RISCV_GNU_TOOLCHAIN_DIR} \
     --riscv-mlir-c-runner-utils ${RISCV_MLIR_C_RUNNER_UTILS} \
     --riscv-llvm-build-dir ${RISCV_LLVM_BUILD_DIR} \
     --buddy-mlir-build-dir ${BUDDY_MLIR_BUILD_DIR} \
     --cmake-args=-DCMAKE_BUILD_TYPE=Release \
     --cmake-args=-DBUDDY_RISCV_VLEN=1024 \
     --cmake-args=-DBUDDY_RISCV_ENABLE_ZFH_ZVFH=ON \
     --cmake-args=-DBUDDY_RAX_EMBED_PAYLOAD=OFF \
     --cmake-args=-DBUDDY_LTX_VIDEO_CHECKPOINT=<...>.safetensors \
     --cmake-args=-DBUDDY_LTX_VIDEO_TEXT_ENCODER=<directory of both> \
     --cmake-args=-DBUDDY_LTX_VIDEO_FFMPEG=<...>/prefix/ffmpeg
   make riscv-cli
   ```

   The RVV build takes its spec instead, without the two `BUDDY_RISCV`
   options. A default build of Buddy-MLIR does not build this model nor download
   anything.
4. The package: `package/make_package.sh` (usage in the script). It refuses
   files that contain paths of your home directory. The libraries of the
   cross-compiled LLVM have them in their assertion messages, unless LLVM is
   configured with `-ffile-prefix-map=<buddy-mlir directory>=/build` in
   `CMAKE_C_FLAGS` and `CMAKE_CXX_FLAGS`.

`specs/bf16_256x256_debug.json` (17 frames) is a small size for development.

## Tests

- `tests/Python/test_ltx_video.py` and `test_ltx_video_kernels.py` (in
  `check-buddy`): the manifest, the lowering of the kernels.
- `tests/Runtime/ltx/LtxPackageTest.cpp` (in `check-buddy`): a model library
  of another build is refused, the output files are written together.
- `tests/run_kernel_test.sh`: the kernels against scalar C++ code under qemu:
  the RVV kernels at VLEN 128 to 1024, those for the matrix engine with a
  function in place of its instruction, with and without a TCM.
- `tests/build_stage_test.sh` and `tests/stage_test.py`: one stage against
  PyTorch, on a board; `--ime` for the K3 build.
- `tests/reference_inputs.py` and `tests/reference_run.py`: the official
  pipeline on a prompt and an image with the same noise; `reference_run.py
  compare` checks the tensors that the runner writes to `$BUDDY_LTX_DUMP_DIR`.
  They need a clone of [LTX-Video](https://github.com/Lightricks/LTX-Video) at
  `50f0aef1297574a4b29acbdb874e3a363a6d5f2e` and its Python environment
  (torch 2.6.0, diffusers 0.33.1, transformers 4.51.3, av); a GPU helps.

## Licences

The weights are under the LTXV Open Weights License 0.X (use restrictions in
its Attachment A; companies with annual revenue of 10 million USD or more need
a commercial licence from Lightricks). `arg0.data` is a modified form of the
checkpoint: the same values in another layout. T5 v1.1 (`text_encoder.data`,
`tokenizer.json`) is under Apache-2.0. Videos are machine-generated
and should be disclosed as such. `ffmpeg` is built with x264 and is
GPL-2.0-or-later.

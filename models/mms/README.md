# MMS-TTS for English

`facebook/mms-tts-eng` synthesizes mono, 16 kHz float32 audio directly from
English text. The `.rax` file carries the vocabulary, weights, compiled
kernels, CLI runner and server plugin. Neither executable needs Python,
PyTorch or a separate model directory at inference time.

## Build on x86-64

Build LLVM/MLIR and Buddy with Python bindings and tests enabled as described
in the [root README](../../README.md). Use the repository's Python dependencies
and the same Python environment for the import and reference checks.
The [spec](specs/f32.json) pins revision
`c71de0fe7204c83f1c10820a7d696d0b450048ba`. From the repository root, set
`MMS` to a Hugging Face snapshot containing the weights, config and tokenizer.

```sh
export MMS=/path/to/mms-tts-eng
python tools/buddy-codegen/build_model.py \
  --spec models/mms/specs/f32.json --local-model "$MMS" --build-dir build \
  --target 'mms_rax;buddy-cli;buddy-server;mms-synthesis-test;mms-server-abi-test' -j 8
```

Omit `--local-model` to clear the previous override and use the pinned
revision, even when the shell exports `MMS_MODEL_PATH`. Changing the path
triggers an import even for older files. Unchanged inputs reuse the import.
`num_threads` sets the OpenMP thread count during lowering for all five
stages. To change it, edit the spec and rebuild. Use matching FlatBuffers
headers and `flatc` (24.3.25 was used with Clang 24).

## Synthesize speech

```sh
export PKG=build/models/mms/mms.rax
export TEXT='CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS'
build/bin/buddy-cli --model "$PKG" --prompt "$TEXT" --seed 1 --no-stats > speech.json
build/bin/buddy-server --model "$PKG" --host 127.0.0.1 --port 8080
```

In a second terminal, send the same transcript and seed.

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS","seed":1}' \
  -o response.json
```

Both responses contain `sample_rate` and the complete `audio` array.
The CLI includes `n_samples`. HTTP also returns `model`, `channels` and
`inference_ms`. The optional HTTP `model` must match the loaded model.
A positive seed repeats the two Gaussian draws with the same C++ runtime.
Omitting the seed or passing zero selects fresh randomness. To listen to
either response, convert its samples to a WAV file, for example with Python.

```sh
python - <<'PY'
import json, soundfile as sf
with open("speech.json") as f:
    speech = json.load(f)
sf.write("speech.wav", speech["audio"], speech["sample_rate"], subtype="FLOAT")
PY
```

The runner lowercases English letters, filters against the checkpoint
vocabulary and inserts blank IDs. The default 512-token limit allows up to
255 normalized characters. Empty normalized text, embedded NULs and inputs
over 16 KiB are rejected. Synthesis stops with an error if the predicted
length exceeds 4,096 frames. It never truncates an utterance to a window.

The encoder produces Gaussian statistics and duration conditioning. As in
VITS inference, the reverse duration path skips the first spline coupling
and applies the other three in reverse order, followed by the inverse affine
transform. The three couplings share a compiled graph with distinct weights.
The runner aligns tokens to frames, samples the prior and invokes the
reverse flow and HiFi-GAN. The flow and waveform
windows retain 32 and 13 frames of context on each interior edge respectively.
Masks prevent padded frames from affecting the final samples. The two weight
files are written in graph order and mapped read-only for the model lifetime.
They contain 13,945,627 parameters for the text, duration and flow stages and
14,327,424 for the shared vocoder. The training-only posterior networks are
excluded.

### Direct vocoder input

The original latent interface remains available. The default input is a
flat little-endian float32 tensor in `[1, 192, 30]` order (5,760 values).
`POST /v1/audio/vocoder` takes `{"latents":[...]}` with optional `model`
and returns the complete 7,680-sample waveform. Wrong sizes, non-finite
values and unknown fields return HTTP 400. The CLI accepts latent files via
`--audio` or a `--prompt` ending in `.f32` and prints waveform statistics.
Other nonempty prompts are text even if a matching file exists. An empty
prompt retains the zero-latent diagnostic.

```sh
build/bin/buddy-cli --model "$PKG" --prompt build/mms-validation/text0_frame0.f32 --no-stats
```

## Validate on x86-64

Use the same snapshot and spec for the package and reference model. The
[validation transcripts](../../tests/Models/MMS/validation_texts.json)
come from LibriSpeech test-clean. The first three are complete transcripts.
The fourth uses the first 255 characters of 6930-75918-0003 to exercise the
default token limit. Run the following from the repository root.

```sh
export OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
tests=tests/Models/MMS
out=build/mms-validation
python "$tests/validate_accuracy.py" --local-model "$MMS" --model-dir build/models/mms \
  --buddy-cli build/bin/buddy-cli --output-dir "$out"
python "$tests/validate_server.py" --buddy-server build/bin/buddy-server \
  --package "$PKG" --validation-dir "$out" --output-dir build/mms-http \
  --request-timeout 900
build/bin/mms-server-abi-test "$PKG" "$out/text0_frame0.f32" \
  "$out/text0_frame0.reference.f32" "$out/invalid_mismatched_tokens.rax"
```

`mms-synthesis-test` records intermediate tensors and the two nonzero noise
draws. The reference replays only those draws in the original PyTorch
`VitsModel`, starting from the same text. Token IDs, actual frame-to-token
alignment and sample counts must match exactly. The CLI and HTTP samples
must equal the traced float32 output. `accuracy.json` records the specified
revision, hashes of exported weights and vocabulary, and per-stage errors.
Paired WAV files are under `speech0` through `speech3`.

The isolated decoder comparison feeds the same full spectrogram to both
decoders. It checks overlap boundaries separately from rounding accumulated
in earlier stages. Twelve additional checks use the beginning, middle and end
of each PyTorch spectrogram. Both decoder checks use `atol=1e-4` and
`rtol=1e-3`. Full text synthesis uses absolute tolerances of `1e-4` for
intermediates and `5e-4` for the waveform with RMSE at most `2e-5`.

The validators also exercise relocation, malformed manifests, truncated
weights, invalid requests, repeated and concurrent requests, cancellation,
deadlines and recovery. On Linux the ABI test checks the read-only mappings
on load, reload, failure and destruction. To exercise a different static
latent length, pass a spec with `max_seq_len=32` to the build and to
`validate_accuracy.py --spec`, then repeat the HTTP and ABI checks.

## Build and run on RV64 Linux

Use the [RVV toolchain](../../docs/RVVEnvironment.md) and the same snapshot.
The Makefile invokes the [cross-compilation pipeline](../../docs/CrossCompilingRaxFile.md)
in a separate build directory. For emulated runs, put `qemu-riscv64` on the
host's `PATH` and stop any host server using port 8080 before starting the
RV64 server.

```sh
make riscv-cli riscv-server riscv-model-mms-f32 RISCV_MODEL_LOCAL="$MMS" PARALLEL=8
rv=build-riscv/mms-f32
rvmodel="$rv/models/mms"
rvbin=build-cross-rv/bin
export QEMU_LD_PREFIX="$PWD/thirdparty/riscv/sysroot"
export QEMU_CPU=rv64,v=true,vlen=256,elen=64,vext_spec=v1.0
qemu-riscv64 "$rvbin/buddy-cli" --model "$rvmodel/mms.rax" --prompt "$TEXT" \
  --seed 1 --no-stats > rv.json
qemu-riscv64 "$rvbin/buddy-server" --model "$rvmodel/mms.rax" \
  --host 127.0.0.1 --port 8080
```

Repeat the HTTP request above. On an RV64GCV Linux board, copy the two
binaries and package and run the same commands without the QEMU prefix.

For the full comparison, stop the server and link the trace program with
the same RV64 runner object used by the package. The host runs PyTorch
and `rax-pack`. QEMU runs the trace program, CLI and server. Use compatible
libstdc++ builds for identical normal draws across architectures.

```sh
libs=llvm/build-cross-mlir-rv/lib
thirdparty/riscv/bin/riscv64-unknown-linux-gnu-g++ -O2 -std=c++17 -march=rv64gcv \
  -I runtime/include -I models/mms/include -I "$rv/runtime/include" \
  -I "$rvmodel/rv64/flatbuffers-include" \
  tests/Models/MMS/validate_synthesis.cpp "$rvmodel/rv64/MMSRunner.o" \
  build-cross-rv/lib/libbuddy_runtime_rax_dependencies.a \
  "$libs/libLLVMSupport.a" "$libs/libLLVMDemangle.a" \
  -latomic -ldl -lpthread -lm -o "$rvbin/mms-synthesis-test"

tests=tests/Models/MMS
out=build/mms-validation
rvout="$rv/validation"
export OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 OMP_THREAD_LIMIT=16
python "$tests/validate_accuracy.py" --local-model "$MMS" --model-dir "$rvmodel" \
  --buddy-cli "$rvbin/buddy-cli" --emulator qemu-riscv64 \
  --rax-pack build/bin/rax-pack --output-dir "$rvout"
python "$tests/validate_server.py" --package "$rvmodel/mms.rax" \
  --buddy-server "$rvbin/buddy-server" --emulator qemu-riscv64 \
  --validation-dir "$rvout" --output-dir "$rv/http" --request-timeout 10800
for i in 0 1 2 3; do
  for f in ids alignment duration_noise prior_noise; do
    cmp "$out/speech$i/$f" "$rvout/speech$i/$f" || exit 1
  done
done
```

## Correctness results

The reference used PyTorch 2.16.0 CPU and Transformers 5.26.0. The x86-64
host was an Intel Xeon Gold 5218R. RV64GCV ran under QEMU 9.2.0 user mode
with VLEN 256. These are correctness checks. K3 performance was not measured.

| LibriSpeech ID | Seed | Samples | x86 peak | x86 RMSE | RV64 peak | RV64 RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6930-75918-0000 | 1 | 59392 | 2.272e-4 | 5.567e-6 | 2.164e-4 | 5.674e-6 |
| 6930-75918-0001 | 2 | 205056 | 2.411e-4 | 5.227e-6 | 2.384e-4 | 5.204e-6 |
| 6930-75918-0002 | 3 | 75264 | 1.035e-4 | 5.269e-6 | 1.037e-4 | 5.281e-6 |
| 6930-75918-0003 | 4 | 246272 | 3.132e-4 | 5.808e-6 | 3.254e-4 | 6.032e-6 |

Both targets matched the reference token IDs and rounded durations. The
441,932 float32 noise values matched across the two tested builds. Each
CLI and HTTP response matched the corresponding traced waveform exactly.
The largest difference between architectures was 2.089e-5.

| Stage | x86 peak absolute error | RV64 peak absolute error |
| --- | ---: | ---: |
| Encoder and duration conditioning | 7.361e-6 | 7.361e-6 |
| Log duration | 2.829e-5 | 3.580e-5 |
| Aligned prior | 6.795e-6 | 6.676e-6 |
| Reverse flow | 1.717e-5 | 1.717e-5 |
| Full decoder, identical spectrogram | 4.564e-5 | 3.562e-5 |
| Twelve isolated vocoder windows | 8.106e-6 | 8.106e-6 |

The x86-64 32-frame build with eight threads produced the same four
text waveforms as the default 30-frame build with 48 threads.

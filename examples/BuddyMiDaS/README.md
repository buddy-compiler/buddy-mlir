# MiDaS v2.1 Small

This example compiles the FP32 EfficientNet-Lite3 encoder, four fusion
blocks and output head for a single 256 × 256 image. The result is
**relative inverse depth**. Larger values indicate nearer surfaces.
The model supplies no conversion to metres.

## Prepare the host

Start with a [Buddy build](../../README.md) with Python packages enabled.
Use a Python 3.12 environment with Buddy's requirements. The reference
configuration uses CPU PyTorch 2.10.0, torchvision 0.25.0 and NumPy 2.1.2.
Install the additional dependencies into the same environment or another
one with the same Python and PyTorch versions.

```sh
python -m pip install timm==0.6.13 opencv-python-headless==4.12.0.88
```

Run the commands below from the Buddy source root. Set `MODEL` to a
directory outside the source tree. Use the pinned
[MiDaS](https://github.com/isl-org/MiDaS) and
[EfficientNet](https://github.com/rwightman/gen-efficientnet-pytorch)
sources and the official MiDaS checkpoint. Review their respective
licenses before use. No additional backbone weights are needed.

```sh
MODEL="$PWD/../midas-small"
mkdir -p "$MODEL"
git clone https://github.com/isl-org/MiDaS.git "$MODEL/MiDaS"
git -C "$MODEL/MiDaS" checkout 454597711a62eabcbf7d1e89f3fb9f569051ac9b
git clone https://github.com/rwightman/gen-efficientnet-pytorch.git "$MODEL/gen-efficientnet-pytorch"
git -C "$MODEL/gen-efficientnet-pytorch" checkout 771ce082b2ce6d033f55b3d47c1f77389ad3c180
curl -fL https://github.com/isl-org/MiDaS/releases/download/v2_1/midas_v21_small_256.pt \
  -o "$MODEL/midas_v21_small_256.pt"
echo "70d6b9c891758c67f974a6097fb0c608c7ee67fb81ac3e5588847d5596d56fca  $MODEL/midas_v21_small_256.pt" | sha256sum -c -
```

The importer verifies the checkpoint before loading it. It redirects the
official model's Torch Hub request to the local EfficientNet checkout and
loads the checkpoint in evaluation mode with square preprocessing.

## Build and test

```sh
BUILD=build
EXAMPLE=examples/BuddyMiDaS
OUT="$BUILD/$EXAMPLE"
cmake -S . -B "$BUILD" -DBUDDY_MIDAS_EXAMPLES=ON \
  -DBUDDY_MIDAS_DIR="$MODEL" -DBUDDY_MIDAS_PYTHON="$(command -v python)"
cmake --build "$BUILD" --target buddy-midas-run
ctest --test-dir "$BUILD" -R '^example\.buddy-midas-run$' -V
```

The test checks parameter offsets and hashes, runs a fixed ramp through
the executable and the original PyTorch model, compares all nine results
and checks rejection of truncated inputs and weights. The standalone lit
test `tests/Python/test_midas.py` exercises the projections, evaluation
BatchNorm and both bilinear coordinate conventions without model files.

## Tensor interface

All binary tensors contain contiguous little-endian FP32 values without a
header. The input is an RGB image scaled to [0, 1], resized to 256 × 256
by cubic interpolation and normalized with ImageNet mean
`(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`.
The layout is NCHW with shape `[1, 3, 256, 256]`.

| Output in graph order | Shape |
| --- | --- |
| `layer1` | 1 × 32 × 64 × 64 |
| `layer2` | 1 × 48 × 32 × 32 |
| `layer3` | 1 × 136 × 16 × 16 |
| `layer4` | 1 × 384 × 8 × 8 |
| `refinenet4` | 1 × 256 × 16 × 16 |
| `refinenet3` | 1 × 128 × 32 × 32 |
| `refinenet2` | 1 × 64 × 64 × 64 |
| `refinenet1` | 1 × 64 × 128 × 128 |
| `inverse_depth` | 1 × 256 × 256 |

Use the runner, `params.bin` and `manifest.json` from the same build.
Keep the generated `midas-config.h` in the host artifact directory so
the verifier can check the captured graph's parameter order and shapes.
The manifest records input and output layouts and the ordered parameter
names, shapes, byte ranges and SHA-256 digests. The host verifier checks
the row-major layout and compares each named tensor with the checkpoint
after applying the importer's evaluation transforms. It computes the
reference outputs before applying these transforms. The build tracks the
Buddy Python frontend and the MiDaS and EfficientNet Python sources so
that changing them regenerates the graph and parameter pack.

The runner checks file lengths and result descriptors. It writes
`inverse_depth.bin` and saves the eight other buffers with `--features`.
The optional `--repeat N` measures N more forward calls after the first
call. Only the last call writes tensors.

```sh
python -c 'import sys, numpy as np; np.linspace(-2, 2, 3*256*256, dtype="<f4").tofile(sys.argv[1])' "$OUT/input.bin"
"$BUILD/bin/buddy-midas-run" "$OUT/params.bin" "$OUT/input.bin" "$OUT/results" --features --repeat 3
python "$EXAMPLE/verify.py" --model-dir "$MODEL" --artifacts "$OUT" --outputs "$OUT/results"
```

For an existing normalized NCHW input, pass `--input input.npy` to
`verify.py` and provide the matching raw data to the runner. The verifier
checks finite values against the original model element by element with
`abs(actual - reference) <= 1e-4 + 1e-3 * abs(reference)` and reports the
largest error, its index and the mean absolute error.

## RISC-V Linux

Provide a cross compiler with static LP64D libraries. The default target
is RV64GCV with a scalable vector length. Set `-DBUDDY_RISCV_VLEN=1024`
for an executable restricted to 1024-bit vector cores. Such builds include
the Buddy VLEN check and exit on a mismatch.

```sh
cmake -S . -B "$BUILD" -DBUDDY_MIDAS_RISCV_CXX="$(command -v riscv64-linux-gnu-g++)"
cmake --build "$BUILD" --target buddy-midas-rv64
riscv64-linux-gnu-readelf -hA "$OUT/buddy-midas-run-rv64"
```

Copy `buddy-midas-run-rv64`, `params.bin` and the raw input to the target.
Run `./buddy-midas-run-rv64 params.bin input.bin results --features`.
On the SpacemiT K3, select the A100 cores before starting the program
as described in [the K3 guide](../../docs/K3DeepSeekR1.md). Copy the
results directory back and run the same host verifier. The standalone
executable requires neither PyTorch nor an MLIR runtime on the target.

## Compilation and numerics

`DynamoCompiler` captures one graph with the Inductor decomposition
table. The fusion blocks use bilinear interpolation with
`align_corners=True` and the output head uses `False`. `GraphDriver`
emits the packed wrapper and network subgraph. Buddy lowers TOSA to
Linalg, fuses elementwise operations, bufferizes and inserts deallocations,
then applies the convolution schedule and lowers through loops and the
LLVM dialect to LLVM IR. LLVM generates the two objects linked with the
C++ runner. The runner owns and frees the returned allocations.

FP32 rounding can affect depths near zero after the fusion blocks.
The importer precomputes the scale and shift of evaluation BatchNorm.
For wide pointwise convolutions it splits dot products into panels and
adds the bias to the first partial sum. A single-output convolution
starts its accumulation with the bias. Bias-free projections ending
in two channels accumulate the even and odd lanes separately.

The bilinear lowering uses the four products of axis weights on small
maps and two successive one-dimensional interpolations on larger maps.
Both use the source coordinates of the original model. The convolution
schedule tiles input channels and permits fused multiply-adds.

The reference configuration uses one CPU thread with PyTorch's AVX2
kernels and MKL. Other CPU kernels can round differently, especially
in the fusion tensors. For comparisons across targets, run the original
model and the verifier on the same reference host.

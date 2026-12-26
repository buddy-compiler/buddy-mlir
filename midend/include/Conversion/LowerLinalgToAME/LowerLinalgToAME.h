//===------ LowerLinalgToAME.h - Linalg to AME lowering -------------------===//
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

#ifndef BUDDY_CONVERSION_LOWERLINALGTOAME_H
#define BUDDY_CONVERSION_LOWERLINALGTOAME_H

#include <memory>

namespace mlir {
class Pass;
namespace buddy {

/// Lower bufferized matmuls (named or standard generic contraction) and
/// rank-1/2 all-parallel generic regions to ZTT v0.6 AME operations. Matmul
/// supports i32, f32, f16, bf16 and f16/bf16 inputs promoted to f32.
/// Floating-point matmul preserves reduction order and the required rounding
/// points. FP16 inputs with FP32 accumulation have exact FP32 products;
/// complete K tiles use mmulacc.2d, as do FP32 accumulation regions permitting
/// contraction. Pointwise regions support projected-permutation inputs,
/// permuted outputs, wrapping
/// integer arithmetic, shifts, bitwise operations, signed/unsigned min/max,
/// constants and captured scalars. These maps also cover copy, transpose and
/// row/column/scalar broadcast. Floating-point pointwise regions support f32,
/// f16 and bf16 add/sub/mul and NaN-propagating minimum/maximum, and explicit
/// f16/bf16 to f32 widening and f32 to f16/bf16 narrowing with RNE. Both
/// squares of a packed 16-bit matrix are processed. FP32 row/column reductions
/// support NaN-propagating minimum/maximum and sums with reassoc and nsz
/// fast-math flags. Unsupported Linalg remains for later passes.
/// The generated code manages ownership; no caller-owned AME state may be live
/// across a converted operation. target=gem5 must be paired with +xame-gem5 in
/// llc; target=generic (the default) uses the default 8x8 XAME profile.
std::unique_ptr<Pass> createLowerLinalgToAMEPass();
void registerLowerLinalgToAMEPass();

} // namespace buddy
} // namespace mlir

#endif // BUDDY_CONVERSION_LOWERLINALGTOAME_H

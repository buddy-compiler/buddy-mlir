//===- FloatingGemm.td - Floating-point GEMM operation --------------------===//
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
// Defines the floating-point GEMM operation and its operands.
//
//===----------------------------------------------------------------------===//

class RVUK_GemmShaped<list<Type> elements, int rank> : AnyTypeOf<[
    MemRefRankOf<elements, [rank]>, TensorRankOf<elements, [rank]>]> {
  let cppType = "::mlir::ShapedType";
}
def RVUK_FloatGemmMatrix : RVUK_GemmShaped<[F16, BF16, F32, F64], 2>;
def RVUK_FloatGemmVector : RVUK_GemmShaped<[F16, BF16, F32, F64], 1>;
def RVUK_FloatGemmScalar : AnyTypeOf<[F16, BF16, F32, F64]>;
// Backends may register additional storage types exposing a logical matrix.
def RVUK_FloatGemmInput : AnyTypeOf<!listconcat([RVUK_FloatGemmMatrix],
                                                RVUK_AdditionalGemmInputs)>;

def RVUKGemmOp : RVUK_FloatingGemmBase<[
    AttrSizedOperandSegments,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
    DeclareOpInterfaceMethods<DestinationStyleOpInterface>,
    DeclareOpInterfaceMethods<BufferizableOpInterface, [
      "bufferizesToMemoryRead", "bufferizesToMemoryWrite",
      "bufferizesToElementwiseAccess", "getAliasingValues", "resolveConflicts",
      "bufferize"]>,
    OptionalTypesMatchWith<"clamp_min matches D's element type", "d", "clamp_min",
                           "::mlir::getElementTypeOrSelf($_self)">,
    OptionalTypesMatchWith<"clamp_max matches D's element type", "d", "clamp_max",
                           "::mlir::getElementTypeOrSelf($_self)">]> {
  let arguments = (ins RVUK_FloatGemmInput:$a, RVUK_FloatGemmInput:$b,
    RVUK_FloatGemmMatrix:$d, Optional<RVUK_FloatGemmMatrix>:$c,
    Optional<RVUK_FloatGemmVector>:$bias,
    Optional<RVUK_FloatGemmScalar>:$clamp_min,
    Optional<RVUK_FloatGemmScalar>:$clamp_max,
    Optional<RVUK_FloatGemmScalar>:$alpha,
    Optional<RVUK_FloatGemmScalar>:$beta,
    OptionalAttr<StrAttr>:$variant,
    DefaultValuedAttr<BoolAttr, "false">:$transpose_a,
    DefaultValuedAttr<BoolAttr, "false">:$transpose_b,
    OptionalAttr<RVUK_GemmNumericsAttr>:$numerics,
    OptionalAttr<RVUK_GemmBiasAxisAttr>:$bias_axis,
    DefaultValuedAttr<RVUK_GemmModeAttr, "::buddy::rvuk::GemmMode::InitialC">:$mode
  );
  let results = (outs Optional<AnyRankedTensor>:$result);
  let hasVerifier = 1;
  let summary = "Whole-block floating GEMM with explicit numerical precision";
  let description = [{
    mode=post_add_c reduces AB from positive zero using the declared numerics,
    converts the product to epilogue_type, then adds C in that precision.
    Bias, clamp and conversion to D follow the C addition. Absent C omits
    that addition (including any observable signed-zero effect). This mode
    forbids alpha/beta and never uses C to initialize the K reduction.

    mode=initial_c (the default) seeds the reduction with C, or positive zero
    when C is absent. This mode forbids alpha/beta. mode=scaled_product requires explicit alpha and beta,
    both matching the accumulator/epilogue/output type (F32 or F64):
      acc = +0; for k in increasing order: acc = fma(A[m,k], B[k,n], acc)
      x = acc if alpha == 1 else multiply(alpha, acc)
      x = fma(beta, C[m,n], x) only if C exists and beta != 0
    All operations use RNE and gradual underflow. beta=+/-0 does not read C;
    absent C suppresses the C term even for runtime beta. alpha=0 does not
    suppress the A/B reduction. Comparisons use floating equality, including
    signed zeros; NaN coefficients follow the multiply/FMA operations.
    Bias and clamp run in epilogue precision before the final conversion to D.
    Bias broadcasts over M, N (default), or both (a length-one vector).
    Clamp bounds use number min/max and must be ordered and non-NaN.
    Transpose flags define the logical A/B coordinates before multiplication.
    Tensor form returns the updated D. Buffer form writes D and reads C only
    when supplied. D must be disjoint from A, B and bias. C may be D or
    disjoint. Hidden aliasing and runtime dimensions are caller preconditions.
    Target selection checks layout and the availability of a callable variant.
  }];
  let assemblyFormat = [{
    $a `,` $b `,` $d
    (`residual` `(` $c^ `:` type($c) `)`)?
    (`bias` `(` $bias^ `:` type($bias) `)`)?
    (`clamp_min` `(` $clamp_min^ `)`)?
    (`clamp_max` `(` $clamp_max^ `)`)?
    (`alpha` `(` $alpha^ `:` type($alpha) `)`)?
    (`beta` `(` $beta^ `:` type($beta) `)`)?
    attr-dict `:` type($a) `,` type($b) `,` type($d)
    (`->` type($result)^)?
  }];
}

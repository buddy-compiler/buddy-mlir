//===- FloatingGemmAttrs.td - Floating-point GEMM attributes --------------===//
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
// Defines the attributes for GEMM arithmetic, accumulation, and epilogues.
//
//===----------------------------------------------------------------------===//

def RVUK_GemmArithmetic : I32EnumAttr<"GemmArithmetic", "GEMM arithmetic", [
    I32EnumAttrCase<"OrderedFma", 0, "ordered_fma">,
    I32EnumAttrCase<"OrderedWideningFma", 1, "ordered_widening_fma">,
    I32EnumAttrCase<"SignedI32", 2, "signed_i32">,
    I32EnumAttrCase<"UnsignedI32", 3, "unsigned_i32">,
    I32EnumAttrCase<"ReassociatedWideningFma", 4, "reassociated_widening_fma">,
    I32EnumAttrCase<"ReassociatedFma", 5, "reassociated_fma">]> {
  let cppNamespace = "::buddy::rvuk";
  let genSpecializedAttr = 0;
}
// C initialization, post-product addition and scaling are distinct algorithms.
def RVUK_GemmMode : I32EnumAttr<"GemmMode", "floating GEMM accumulation mode", [
    I32EnumAttrCase<"InitialC", 0, "initial_c">,
    I32EnumAttrCase<"ScaledProduct", 1, "scaled_product">,
    I32EnumAttrCase<"PostAddC", 2, "post_add_c">]> {
  let cppNamespace = "::buddy::rvuk";
  let genSpecializedAttr = 0;
}
def RVUK_GemmModeAttr : EnumAttr<RVUK_Dialect, RVUK_GemmMode, "gemm_mode"> {
  let assemblyFormat = "`<` $value `>`";
}
def RVUK_GemmNumericsAttr : AttrDef<RVUK_Dialect, "GemmNumerics"> {
  let mnemonic = "gemm_numerics";
  let summary = "GEMM arithmetic and accumulator/epilogue precision";
  let description = [{
    Describes a numerical algorithm, independently of storage and packing.
    In initial_c mode the ordered algorithms initialize from C (or positive
    zero), reduce K in increasing order, and convert the accumulator and bias/clamp inputs to epilogue_type,
    add bias and apply number min/max clamp in that precision, then convert
    to D's type. Conversions and floating operations use RNE and gradual
    underflow. Quantization descriptors separately define code decoding and
    dequantization precision; output quantization is a separate contract.

    ordered_fma converts inputs to accumulator_type before each fused
    multiply-add. ordered_widening_fma multiplies the decoded floating input
    values with a widening fused multiply-add into accumulator_type, without
    an intermediate narrow product rounding. It requires narrow input types
    and a wider accumulator when compute support is implemented. Neither
    algorithm permits K reassociation or split-K.

    reassociated_fma permits regrouping native FMA while preserving its
    accumulator and epilogue precision.
    reassociated_widening_fma preserves narrow inputs and f32 accumulator/
    epilogue precision, but explicitly permits regrouping the K reduction.
    It does not promise bitwise equality with increasing-K ordered FMA.
    It does not authorize narrower accumulation or moving the final conversion.

    Omission on FP32 gemm means ordered_fma with f32 accumulator and epilogue.
    F64 requires explicit ordered_fma with f64 accumulator and epilogue.
    F16 inputs require an explicit descriptor: ordered_fma with f16 accumulator
    and epilogue/output, or ordered_widening_fma with f32 accumulator and
    epilogue and an F16 or F32 output. The explicitly permitted reassociated
    widening variant uses the same f32 precision with F16 or BF16 inputs.
    BF16 inputs require ordered_widening_fma or explicitly permitted
    reassociated_widening_fma with f32 accumulator and epilogue; the output may
    be BF16, F16 or F32. Native BF16 accumulation is not admitted.
    signed_i32 and unsigned_i32 interpret signless i8 inputs as signed/unsigned
    bytes, multiply exactly, and accumulate modulo 2^32 in i32. C is i32.
    For unsigned_i32, add bias_n[N] then bias_m[M] modulo 2^32 (missing means
    zero; GemmNormalize supplies the required zero vectors). I32 output has
    no floating epilogue. F32 output converts the signed i32 accumulator with
    RNE, multiplies by output_scale (default 1), adds optional F32 N bias,
    then applies clamp. These are separate floating operations, not FMA.
    signed_i32 supports signed I32 clamp and no bias. Unsigned I32 output
    supports dual I32 bias and no clamp. No affine quantization is implied.
    Admission by the dialect does not guarantee a registered library call.
    Other descriptors can be parsed independently but are rejected on gemm.
    This attribute never authorizes lowering an FP32
    source calculation into a reduced-precision algorithm.
  }];
  let parameters = (ins EnumParameter<RVUK_GemmArithmetic>:$arithmetic,
    "::mlir::Type":$accumulator_type, "::mlir::Type":$epilogue_type);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}
def RVUK_GemmBiasAxis : I32EnumAttr<"GemmBiasAxis", "logical bias index axis", [
    I32EnumAttrCase<"M", 0, "m">, I32EnumAttrCase<"N", 1, "n">,
    I32EnumAttrCase<"Scalar", 2, "scalar">]> {
  let cppNamespace = "::buddy::rvuk";
  let genSpecializedAttr = 0;
}
def RVUK_GemmBiasAxisAttr : EnumAttr<RVUK_Dialect, RVUK_GemmBiasAxis, "bias_axis"> {
  let assemblyFormat = "`<` $value `>`";
}

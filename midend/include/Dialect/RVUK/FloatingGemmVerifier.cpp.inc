//===- FloatingGemmVerifier.cpp.inc - Floating-point GEMM verification ----===//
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
// Verifies GEMM operand shapes, element types, and numerical attributes.
// Included by the dialect implementation after its storage-type adapter.
//
//===----------------------------------------------------------------------===//

LogicalResult
GemmNumericsAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                         GemmArithmetic arithmetic, Type accumulatorType,
                         Type epilogueType) {
  if (!symbolizeGemmArithmetic(static_cast<uint32_t>(arithmetic)))
    return emitError() << "invalid GEMM arithmetic";
  auto floating = [](Type type) {
    return type.isF16() || type.isBF16() || type.isF32() || type.isF64();
  };
  if (arithmetic == GemmArithmetic::SignedI32 ||
      arithmetic == GemmArithmetic::UnsignedI32) {
    if (!accumulatorType.isSignlessInteger(32) ||
        (!epilogueType.isSignlessInteger(32) && !epilogueType.isF32()))
      return emitError()
             << "integer GEMM requires i32 accumulator and i32/f32 epilogue";
    return success();
  }
  if (!floating(accumulatorType) || !floating(epilogueType))
    return emitError() << "accumulator_type and epilogue_type must be f16, "
                          "bf16, f32 or f64";
  return success();
}

LogicalResult RVUKGemmOp::verify() {
  for (NamedAttribute attr : (*this)->getAttrs()) {
    StringRef name = attr.getName().getValue();
    if (!name.contains('.') && !llvm::is_contained(getAttributeNames(), name))
      return emitOpError("unsupported GEMM attribute: ") << name;
  }
  auto d = getD().getType();
  bool tensor = isa<RankedTensorType>(d);
  if (bool(getResult()) != tensor || (tensor && getResult().getType() != d))
    return emitOpError("tensor GEMM requires one result matching D; buffer "
                       "GEMM has no results");
  if (tensor && getVariant())
    return emitOpError("select a variant after bufferization");
  for (Value v : getOperands())
    if (isa<ShapedType>(v.getType()) &&
        isa<RankedTensorType>(v.getType()) != tensor)
      return emitOpError("GEMM cannot mix tensor and memref operands");

  auto a = logicalFloatingGemmInput(*this, getA().getType(), true, tensor,
                                    getTransposeA());
  if (!a)
    return failure();
  auto b = logicalFloatingGemmInput(*this, getB().getType(), false, tensor,
                                    getTransposeB());
  if (!b)
    return failure();
  auto compatible = [](int64_t x, int64_t y) {
    return x == y || ShapedType::isDynamic(x) || ShapedType::isDynamic(y);
  };
  if (!compatible(a.getDimSize(!getTransposeA()),
                  b.getDimSize(getTransposeB())) ||
      !compatible(a.getDimSize(getTransposeA()), d.getDimSize(0)) ||
      !compatible(b.getDimSize(!getTransposeB()), d.getDimSize(1)))
    return emitOpError("incompatible M, N or K dimensions");
  Type inputType = a.getElementType(), rhsType = b.getElementType();
  Type storageType = d.getElementType();
  if (!tensor && (getA() == getD() || getB() == getD()))
    return emitOpError("D must not alias A or B");
  if (auto c = getC()) {
    auto ct = c.getType();
    if (ct.getElementType() != storageType ||
        !compatible(ct.getDimSize(0), d.getDimSize(0)) ||
        !compatible(ct.getDimSize(1), d.getDimSize(1)))
      return emitOpError("residual C must have D's shape and element type");
  }
  if (getBiasAxisAttr() && !getBias())
    return emitOpError("bias_axis requires a bias operand");
  if (auto bias = getBias()) {
    auto axis = getBiasAxis().value_or(GemmBiasAxis::N);
    int64_t length = axis == GemmBiasAxis::Scalar
                         ? 1
                         : d.getDimSize(axis == GemmBiasAxis::M ? 0 : 1);
    if (bias.getType().getElementType() != storageType ||
        !compatible(bias.getType().getDimSize(0), length))
      return emitOpError("bias must match D's element type and length M/N/1");
  }
  FloatAttr low, high;
  bool lowConstant =
      getClampMin() && matchPattern(getClampMin(), m_Constant(&low));
  bool highConstant =
      getClampMax() && matchPattern(getClampMax(), m_Constant(&high));
  if ((lowConstant && low.getValue().isNaN()) ||
      (highConstant && high.getValue().isNaN()) ||
      (lowConstant && highConstant &&
       low.getValue().compare(high.getValue()) ==
           llvm::APFloat::cmpGreaterThan))
    return emitOpError(
        "clamp bounds must not be NaN and must satisfy min <= max");
  if (!isa<FloatType>(inputType) || !isa<FloatType>(rhsType))
    return emitOpError(
        "floating gemm cannot use integer packed inputs; use igemm");
  bool mixed = inputType.isF32() && (rhsType.isF16() || rhsType.isBF16());
  if ((!mixed && inputType != rhsType) ||
      !(inputType == storageType ||
        (inputType.isF16() && storageType.isF32()) ||
        (inputType.isBF16() && (storageType.isF16() || storageType.isF32()))))
    return emitOpError("incompatible GEMM input and destination element types");
  auto mode = getMode();
  if (mode != GemmMode::ScaledProduct && (getAlpha() || getBeta()))
    return emitOpError("alpha/beta require mode=scaled_product");
  if (mode == GemmMode::ScaledProduct) {
    if (!getAlpha() || !getBeta())
      return emitOpError("scaled_product requires explicit alpha and beta");
    if ((!storageType.isF32() && !storageType.isF64()) ||
        inputType != storageType || rhsType != storageType ||
        getAlpha().getType() != storageType ||
        getBeta().getType() != storageType)
      return emitOpError("scaled_product requires homogeneous F32/F64 matrices "
                         "and matching alpha/beta scalar types");
  }
  auto numerics = getNumericsAttr();
  if ((inputType.isF16() || inputType.isBF16() || inputType.isF64()) &&
      !numerics)
    return emitOpError()
           << (inputType.isF64()    ? "F64"
               : inputType.isBF16() ? "BF16"
                                    : "F16")
           << " GEMM requires an explicit numerics attribute; "
              "storage type does not determine accumulation precision";
  if (numerics) {
    Type accumulator = numerics.getAccumulatorType();
    Type epilogue = numerics.getEpilogueType();
    bool native =
        !inputType.isBF16() && inputType == storageType &&
        (numerics.getArithmetic() == GemmArithmetic::OrderedFma ||
         numerics.getArithmetic() == GemmArithmetic::ReassociatedFma) &&
        accumulator == storageType && epilogue == storageType;
    bool widening =
        (inputType.isF16() || inputType.isBF16()) &&
        (numerics.getArithmetic() == GemmArithmetic::OrderedWideningFma ||
         numerics.getArithmetic() == GemmArithmetic::ReassociatedWideningFma) &&
        accumulator.isF32() && epilogue.isF32();
    if (!native && !widening)
      return emitOpError(
          "GEMM numerical contract is not implemented for these storage types; "
          "requires matching native FMA precision or F16/BF16 inputs with "
          "widening FMA and f32 accumulator/epilogue");
  }
  return success();
}

//===- XSAIAMETileRules.h - Matrix tile rules of XSAIAME passes -*- C++ -*-===//
//
// Part of the Buddy Compiler project, under the Apache License v2.0.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// One table of the element combinations mma supports and of its tile shape.
// The hardware does not support matmul on incomplete tiles, so every mma must
// be a complete tile.
//
//===----------------------------------------------------------------------===//

#ifndef XSAIAME_XSAIAMETILERULES_H
#define XSAIAME_XSAIAMETILERULES_H

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"

#include <cstdint>

namespace buddy::xsaiame {

inline constexpr int64_t kTileM = 128;
inline constexpr int64_t kTileN = 128;
// One A/B operand row: K * element bits.
inline constexpr int64_t kTileKBits = 512;

/// Bits of an A/B element token mma accepts, or 0.
inline unsigned getInputElementBits(llvm::StringRef token) {
  return llvm::StringSwitch<unsigned>(token)
      .Cases({"i8", "fp8e4m3", "fp8e5m2"}, 8)
      .Cases({"fp16", "bf16"}, 16)
      .Default(0);
}

/// Whether mma accepts A/B tokens `input` accumulating into `accumulator`.
inline bool isSupportedMma(llvm::StringRef input, llvm::StringRef accumulator) {
  if (input == "i8")
    return accumulator == "i32";
  return getInputElementBits(input) && accumulator == "fp32";
}

/// K extent of a complete tile, or 0 for an unsupported input token.
inline int64_t getTileK(llvm::StringRef input) {
  unsigned bits = getInputElementBits(input);
  return bits ? kTileKBits / bits : 0;
}

inline bool isFullTile(int64_t m, int64_t n, int64_t k, llvm::StringRef input) {
  return m == kTileM && n == kTileN && k == getTileK(input);
}

/// Token of an A/B element type, or "" if mma does not accept it.
inline llvm::StringRef getInputElementToken(mlir::Type type) {
  if (auto integer = llvm::dyn_cast<mlir::IntegerType>(type))
    return integer.isSignless() && integer.getWidth() == 8 ? "i8" : "";
  if (llvm::isa<mlir::Float8E4M3FNType>(type))
    return "fp8e4m3";
  if (llvm::isa<mlir::Float8E5M2Type>(type))
    return "fp8e5m2";
  if (type.isF16())
    return "fp16";
  if (type.isBF16())
    return "bf16";
  return "";
}

/// Token of a C element type, or "" if mma does not accumulate into it.
inline llvm::StringRef getAccumulatorToken(mlir::Type type) {
  if (auto integer = llvm::dyn_cast<mlir::IntegerType>(type))
    return integer.isSignless() && integer.getWidth() == 32 ? "i32" : "";
  return type.isF32() ? "fp32" : "";
}

/// Whether a matmul A x B -> C with these element types maps to mma.
inline bool isSupportedMmaTypes(mlir::Type a, mlir::Type b, mlir::Type c) {
  return a == b &&
         isSupportedMma(getInputElementToken(a), getAccumulatorToken(c));
}

/// Whether mma loads `type` as a matrix: rank 2, and for a memref a unit
/// inner stride in the default memory space.
inline bool hasXSAIAMEOperandLayout(mlir::Type type) {
  if (auto tensor = llvm::dyn_cast<mlir::RankedTensorType>(type))
    return tensor.getRank() == 2 && !tensor.getEncoding();
  auto memref = llvm::dyn_cast<mlir::MemRefType>(type);
  if (!memref || memref.getRank() != 2)
    return false;
  llvm::SmallVector<int64_t, 2> strides;
  int64_t offset;
  if (failed(memref.getStridesAndOffset(strides, offset)) || strides[1] != 1)
    return false;
  mlir::Attribute space = memref.getMemorySpace();
  if (!space)
    return true;
  auto integerSpace = llvm::dyn_cast<mlir::IntegerAttr>(space);
  return integerSpace && integerSpace.getValue().isZero();
}

/// Whether an XSAIAME Linalg pass may take `matmul` once C accumulates in
/// `accumulator`: C += A x B with default indexing maps, signed casts (mma
/// multiplies signed integers), element types mma computes and rank-2
/// operands mma loads, with tensor or buffer semantics.
inline bool isXSAIAMEMatmul(mlir::linalg::MatmulOp matmul,
                            mlir::Type accumulator) {
  if (matmul.getInputs().size() != 2 || matmul.getOutputs().size() != 1 ||
      matmul.hasUserDefinedMaps() ||
      matmul.getCast() != mlir::linalg::TypeFn::cast_signed ||
      !(matmul.hasPureTensorSemantics() || matmul.hasPureBufferSemantics()) ||
      !llvm::all_of(matmul->getOperandTypes(), hasXSAIAMEOperandLayout))
    return false;
  auto elementType = [&](unsigned index) {
    return llvm::cast<mlir::ShapedType>(matmul->getOperand(index).getType())
        .getElementType();
  };
  return isSupportedMmaTypes(elementType(0), elementType(1), accumulator);
}

/// Whether an XSAIAME Linalg pass may take `matmul` as it is. Every XSAIAME
/// Linalg pass that tiles or lowers uses exactly this predicate.
inline bool isXSAIAMEMatmul(mlir::linalg::MatmulOp matmul) {
  return isXSAIAMEMatmul(
      matmul, llvm::cast<mlir::ShapedType>(matmul.getOutputs()[0].getType())
                  .getElementType());
}

} // namespace buddy::xsaiame

#endif // XSAIAME_XSAIAMETILERULES_H

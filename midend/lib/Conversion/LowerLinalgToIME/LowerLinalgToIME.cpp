//====- LowerLinalgToIME.cpp - Linalg to IME Dialect Lowering Pass --------===//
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
// This file defines Linalg dialect lowering pass to IME dialect.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "Dialect/IME/IMEDialect.h"
#include "Dialect/IME/IMEOps.h"
#include "llvm/ADT/STLExtras.h"
#include <numeric>

using namespace mlir;
using namespace buddy::ime;

static void getTileSizes(Type elemType, int64_t &tileM, int64_t &tileK,
                         int64_t &tileN, bool k3 = false) {
  if (k3) {
    tileM = tileN = 8;
    tileK = elemType.isF16() ? 8 : 16;
    return;
  }
  if (elemType.isInteger(8)) {
    tileM = 4;
    tileK = 8;
    tileN = 4;
  } else if (elemType.isInteger(16)) {
    tileM = 4;
    tileK = 4;
    tileN = 4;
  } else if (elemType.isF16()) {
    // FP16: MAC unit 4x4x4
    tileM = 4;
    tileK = 4;
    tileN = 4;
  } else {
    // Default to int8 tile sizes
    tileM = 4;
    tileK = 8;
    tileN = 4;
  }
}

static bool isSupportedElementType(Type elemType) {
  return elemType.isInteger(8) || elemType.isInteger(16) || elemType.isF16();
}

namespace {

// Unsupported floating-point IME encodings can behave as a no-op on some
// hardware. Check a known nonzero product before enabling a model's IME path.
static void insertFP16IMECheck(PatternRewriter &rewriter, Location loc,
                               ModuleOp module, bool a100,
                               func::FuncOp caller) {
  // C-wrapper export makes helper symbols external. Scope each helper to its
  // graph so separately compiled Prefill and Decode partitions can be linked.
  std::string name =
      (a100 ? "__buddy_check_a100_fp16_ime_" : "__buddy_check_fp16_ime_") +
      caller.getSymName().str();
  if (!module.lookupSymbol<func::FuncOp>(name)) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(module.getBody());
    auto function = func::FuncOp::create(rewriter, loc, name,
                                         rewriter.getFunctionType({}, {}));
    function.setPrivate();
    rewriter.setInsertionPointToStart(function.addEntryBlock());
    int64_t size = a100 ? 8 : 4;
    Type accumulatorType = a100 ? rewriter.getF32Type() : rewriter.getF16Type();
    auto tileType = MemRefType::get({size, size}, rewriter.getF16Type());
    Value a = memref::AllocaOp::create(rewriter, loc, tileType);
    Value b = memref::AllocaOp::create(rewriter, loc, tileType);
    Value c = memref::AllocaOp::create(
        rewriter, loc, MemRefType::get({size, size}, accumulatorType));
    Value zero =
        arith::ConstantOp::create(rewriter, loc, accumulatorType,
                                  rewriter.getFloatAttr(accumulatorType, 0.0));
    Value one = arith::ConstantOp::create(
        rewriter, loc, rewriter.getF16Type(),
        rewriter.getFloatAttr(rewriter.getF16Type(), 1.0));
    Value expected = arith::ConstantOp::create(
        rewriter, loc, accumulatorType,
        rewriter.getFloatAttr(accumulatorType, static_cast<double>(size)));
    for (int64_t i = 0; i < size; ++i)
      for (int64_t j = 0; j < size; ++j) {
        Value row = arith::ConstantIndexOp::create(rewriter, loc, i);
        Value col = arith::ConstantIndexOp::create(rewriter, loc, j);
        memref::StoreOp::create(rewriter, loc, one, a, ValueRange{row, col});
        memref::StoreOp::create(rewriter, loc, one, b, ValueRange{row, col});
        memref::StoreOp::create(rewriter, loc, zero, c, ValueRange{row, col});
      }
    if (a100)
      VfwmadotOp::create(rewriter, loc, c, a, b);
    else
      VfmadotOp::create(rewriter, loc, c, a, b);
    Value indexZero = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value actual = memref::LoadOp::create(rewriter, loc, c,
                                          ValueRange{indexZero, indexZero});
    Value valid = arith::CmpFOp::create(
        rewriter, loc, arith::CmpFPredicate::OEQ, actual, expected);
    cf::AssertOp::create(
        rewriter, loc, valid,
        "FP16 IME numerical self-test failed; this hardware does not execute "
        "the selected matrix instruction correctly");
    func::ReturnOp::create(rewriter, loc);
    rewriter.setInsertionPointToStart(&caller.front());
    func::CallOp::create(rewriter, loc, name, TypeRange{}, ValueRange{});
  }
}

// Establish dynamic strides once, before the output-tile loop. Static
// incompatibilities are diagnosed by the GEMV op verifier. Preserve offsets.
static Value checkGemvStrides(PatternRewriter &rewriter, Location loc,
                              Value value) {
  auto type = cast<MemRefType>(value.getType());
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(type.getStridesAndOffset(strides, offset)))
    return value;
  ValueRange actual;
  for (int dim = 0; dim < 2; ++dim) {
    if (type.getDimSize(dim) == 1 || !ShapedType::isDynamic(strides[dim]))
      continue;
    if (actual.empty())
      actual = memref::ExtractStridedMetadataOp::create(rewriter, loc, value)
                   .getStrides();
    strides[dim] = dim == 0 ? type.getDimSize(1) : 1;
    Value expected =
        arith::ConstantIndexOp::create(rewriter, loc, strides[dim]);
    Value matches = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::eq, actual[dim], expected);
    cf::AssertOp::create(rewriter, loc, matches,
                         "A100 GEMV requires contiguous operands");
  }
  if (actual.empty())
    return value;
  auto layout = StridedLayoutAttr::get(rewriter.getContext(), offset, strides);
  auto checked = MemRefType::get(type.getShape(), type.getElementType(), layout,
                                 type.getMemorySpace());
  return memref::CastOp::create(rewriter, loc, checked, value);
}

static Value fp16Scale(OpBuilder &builder, Location loc, Value shift) {
  Value bias = arith::ConstantIntOp::create(builder, loc, 15, 16);
  Value shiftAmount = arith::ConstantIntOp::create(builder, loc, 10, 16);
  Value exponent = arith::AddIOp::create(builder, loc, bias, shift);
  Value bits = arith::ShLIOp::create(builder, loc, exponent, shiftAmount);
  return arith::BitcastOp::create(builder, loc, builder.getF16Type(), bits);
}

static Value fp32InverseScale(OpBuilder &builder, Location loc, Value shift) {
  Value wideShift =
      arith::ExtUIOp::create(builder, loc, builder.getI32Type(), shift);
  Value bias = arith::ConstantIntOp::create(builder, loc, 127, 32);
  Value shiftAmount = arith::ConstantIntOp::create(builder, loc, 23, 32);
  Value exponent = arith::SubIOp::create(builder, loc, bias, wideShift);
  Value bits = arith::ShLIOp::create(builder, loc, exponent, shiftAmount);
  return arith::BitcastOp::create(builder, loc, builder.getF32Type(), bits);
}

// Normalize one freshly packed panel. The returned inverse scale is zero if
// an exact FP16 scaling is impossible, in which case the panel is untouched.
static Value normalizeFP16Panel(OpBuilder &builder, Location loc, Value panel,
                                Value start, int64_t elements) {
  // At VLEN 1024, up to four RVV registers let us scan and scale 256 halves
  // per iteration. All packed panels are an integral number of registers.
  int64_t lanes = std::gcd(elements, int64_t{256});
  auto halves = VectorType::get({lanes}, builder.getF16Type());
  auto bits = VectorType::get({lanes}, builder.getI16Type());
  auto i16 = [&](int64_t value) {
    return arith::ConstantIntOp::create(builder, loc, value, 16).getResult();
  };
  auto splat = [&](int64_t value) {
    return arith::ConstantOp::create(
               builder, loc, bits,
               DenseElementsAttr::get(bits, builder.getI16IntegerAttr(value)))
        .getResult();
  };
  Value zeroBits = splat(0), minLimit = splat(0x03ff), signMask = splat(0x7fff),
        one = splat(1);
  Value end = arith::AddIOp::create(
      builder, loc, start,
      arith::ConstantIndexOp::create(builder, loc, elements));
  Value step = arith::ConstantIndexOp::create(builder, loc, lanes);
  auto scan = scf::ForOp::create(
      builder, loc, start, end, step, ValueRange{minLimit, zeroBits},
      [&](OpBuilder &b, Location loc, Value i, ValueRange range) {
        Value input = vector::LoadOp::create(b, loc, halves, panel, i);
        Value raw = arith::BitcastOp::create(b, loc, bits, input);
        Value magnitude = arith::AndIOp::create(b, loc, raw, signMask);
        // Subtracting one makes zero wrap above every nonzero magnitude.
        Value minCandidate = arith::SubIOp::create(b, loc, magnitude, one);
        Value low = arith::MinUIOp::create(b, loc, range[0], minCandidate);
        Value high = arith::MaxUIOp::create(b, loc, range[1], magnitude);
        scf::YieldOp::create(b, loc, ValueRange{low, high});
      });
  Value low = vector::ReductionOp::create(
      builder, loc, vector::CombiningKind::MINUI, scan.getResult(0));
  low = arith::AddIOp::create(builder, loc, low, i16(1));
  Value high = vector::ReductionOp::create(
      builder, loc, vector::CombiningKind::MAXUI, scan.getResult(1));
  // The minimum is in [1, 0x0400]. The leading zeros in 0x0400 are five.
  Value zeros = math::CountLeadingZerosOp::create(builder, loc, low);
  Value shift = arith::SubIOp::create(builder, loc, zeros, i16(5));
  Value exponent = arith::ShRUIOp::create(builder, loc, high, i16(10));
  exponent = arith::AddIOp::create(builder, loc, exponent, shift);
  Value safe = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ult,
                                     exponent, i16(31));
  Value needScale = arith::CmpIOp::create(
      builder, loc, arith::CmpIPredicate::ne, shift, i16(0));
  Value scalePanel = arith::AndIOp::create(builder, loc, safe, needScale);
  Value inverse = fp32InverseScale(builder, loc, shift);
  Value factor = fp16Scale(builder, loc, shift);
  scf::IfOp::create(builder, loc, scalePanel, [&](OpBuilder &b, Location loc) {
    // The exponent check proves the products are representable exactly in
    // FP16. RVV multiplication supports these FP16 subnormal inputs.
    Value scale = vector::BroadcastOp::create(b, loc, halves, factor);
    scf::ForOp::create(b, loc, start, end, step, ValueRange{},
                       [&](OpBuilder &b, Location loc, Value i, ValueRange) {
                         Value tile =
                             vector::LoadOp::create(b, loc, halves, panel, i);
                         Value scaled =
                             arith::MulFOp::create(b, loc, tile, scale);
                         vector::StoreOp::create(b, loc, scaled, panel, i);
                         scf::YieldOp::create(b, loc);
                       });
    scf::YieldOp::create(b, loc);
  });
  Value zero = arith::ConstantFloatOp::create(
      builder, loc, builder.getF32Type(), APFloat(0.f));
  return arith::SelectOp::create(builder, loc, safe, inverse, zero);
}

// Widen before multiplying. The zero inverse sentinel denotes an unmodified
// panel. Reconstruct any other panel exactly in FP32 from its packed copy.
static void emitWidenedGemmTile(OpBuilder &builder, Location loc, Value c,
                                Value a, Value b, Value row, Value column,
                                Value aScale, Value bScale, Value boundK) {
  auto index = [&](int64_t value) {
    return arith::ConstantIndexOp::create(builder, loc, value).getResult();
  };
  auto f32 = builder.getF32Type();
  auto halfVector = VectorType::get({32}, builder.getF16Type());
  auto floatVector = VectorType::get({32}, f32);
  auto indicesType = VectorType::get({32}, builder.getI32Type());
  SmallVector<int32_t> offsets;
  for (int32_t i = 0; i < 32; ++i)
    offsets.push_back(i * 8);
  Value offsetsVec = arith::ConstantOp::create(
      builder, loc, indicesType,
      DenseIntElementsAttr::get(indicesType, offsets));
  auto maskType = VectorType::get({32}, builder.getI1Type());
  Value mask = arith::ConstantOp::create(
      builder, loc, maskType,
      DenseElementsAttr::get(maskType, builder.getBoolAttr(true)));
  Value pad = arith::ConstantOp::create(builder, loc, halfVector,
                                        builder.getZeroAttr(halfVector));
  Value zeroF = arith::ConstantFloatOp::create(builder, loc, f32, APFloat(0.f));
  Value oneF = arith::ConstantFloatOp::create(builder, loc, f32, APFloat(1.f));
  auto scaleOrOne = [&](Value scale) -> Value {
    Value noScale = arith::CmpFOp::create(
        builder, loc, arith::CmpFPredicate::OEQ, scale, zeroF);
    return arith::SelectOp::create(builder, loc, noScale, oneF, scale);
  };
  // Both inverses are powers of two. Applying their product to the widened
  // B operand is exact in FP32 and lets the eight rows share the work.
  Value inverse = arith::MulFOp::create(builder, loc, scaleOrOne(aScale),
                                        scaleOrOne(bScale));
  Value scaleB =
      vector::BroadcastOp::create(builder, loc, floatVector, inverse);
  Value zero = index(0), one = index(1), eight = index(8);
  Value aBase = arith::MulIOp::create(builder, loc, row, boundK);
  Value stepA = index(64), stepB = index(256);
  SmallVector<Value, 8> initial, outputRows, aRowOffsets;
  for (int64_t r = 0; r < 8; ++r) {
    Value outputRow = arith::AddIOp::create(builder, loc, row, index(r));
    outputRows.push_back(outputRow);
    aRowOffsets.push_back(index(r * 8));
    Value cTile = vector::LoadOp::create(builder, loc, halfVector, c,
                                         ValueRange{outputRow, column});
    initial.push_back(arith::ExtFOp::create(builder, loc, floatVector, cTile,
                                            arith::FastMathFlagsAttr{}));
  }
  auto reduction = scf::ForOp::create(
      builder, loc, zero, boundK, one, initial,
      [&](OpBuilder &bld, Location loc, Value k, ValueRange acc) {
        Value block = arith::DivUIOp::create(bld, loc, k, eight);
        Value inner = arith::RemUIOp::create(bld, loc, k, eight);
        Value bIndex = arith::MulIOp::create(bld, loc, block, stepB);
        bIndex = arith::AddIOp::create(bld, loc, bIndex, inner);
        Value bVal = vector::GatherOp::create(
            bld, loc, halfVector, b, ValueRange{bIndex}, offsetsVec, mask, pad);
        bVal = arith::ExtFOp::create(bld, loc, floatVector, bVal,
                                     arith::FastMathFlagsAttr{});
        bVal = arith::MulFOp::create(bld, loc, bVal, scaleB);
        Value aStep = arith::MulIOp::create(bld, loc, block, stepA);
        aStep = arith::AddIOp::create(bld, loc, aStep, aBase);
        aStep = arith::AddIOp::create(bld, loc, aStep, inner);
        SmallVector<Value, 8> updated;
        for (int64_t r = 0; r < 8; ++r) {
          Value aIndex = arith::AddIOp::create(bld, loc, aStep, aRowOffsets[r]);
          Value aVal = memref::LoadOp::create(bld, loc, a, aIndex);
          aVal = arith::ExtFOp::create(bld, loc, f32, aVal,
                                       arith::FastMathFlagsAttr{});
          aVal = vector::BroadcastOp::create(bld, loc, floatVector, aVal);
          updated.push_back(
              vector::FMAOp::create(bld, loc, aVal, bVal, acc[r]));
        }
        scf::YieldOp::create(bld, loc, updated);
      });
  for (auto [outRow, acc] : llvm::zip(outputRows, reduction.getResults())) {
    Value result = arith::TruncFOp::create(builder, loc, halfVector, acc);
    vector::StoreOp::create(builder, loc, result, c,
                            ValueRange{outRow, column});
  }
}

class MatmulToIMELowering : public OpRewritePattern<linalg::MatmulOp> {
public:
  MatmulToIMELowering(MLIRContext *context, bool k3, StringRef shapes = "",
                      int64_t packedWidth = 0, bool parallelTiles = false,
                      bool verifyFP16 = false, bool a100 = false,
                      bool fastGemv = false, bool fastGemm = false,
                      int64_t gemmPanelWidth = 32,
                      bool preserveSubnormals = false)
      : OpRewritePattern(context), k3(k3), shapes(shapes.str()),
        packedWidth(packedWidth), parallelTiles(parallelTiles),
        verifyFP16(verifyFP16), a100(a100), fastGemv(fastGemv),
        fastGemm(fastGemm), gemmPanelWidth(gemmPanelWidth),
        preserveSubnormals(preserveSubnormals) {}

  LogicalResult matchAndRewrite(linalg::MatmulOp matmulOp,
                                PatternRewriter &rewriter) const override {
    Location loc = matmulOp.getLoc();

    if (k3) {
      auto maps = matmulOp.getIndexingMapsArray();
      auto m = rewriter.getAffineDimExpr(0);
      auto n = rewriter.getAffineDimExpr(1);
      auto k = rewriter.getAffineDimExpr(2);
      auto ctx = rewriter.getContext();
      if (maps != SmallVector<AffineMap>{AffineMap::get(3, 0, {m, k}, ctx),
                                         AffineMap::get(3, 0, {k, n}, ctx),
                                         AffineMap::get(3, 0, {m, n}, ctx)})
        return rewriter.notifyMatchFailure(
            matmulOp, "requires standard matmul indexing maps");
    }

    Value A = matmulOp.getInputs()[0];  // M x K
    Value B = matmulOp.getInputs()[1];  // K x N
    Value C = matmulOp.getOutputs()[0]; // M x N

    auto AType = dyn_cast<MemRefType>(A.getType());
    auto BType = dyn_cast<MemRefType>(B.getType());
    auto CType = dyn_cast<MemRefType>(C.getType());

    if (!AType || !BType || !CType) {
      return rewriter.notifyMatchFailure(matmulOp,
                                         "operands must be memref types");
    }

    Type AElemType = AType.getElementType();
    Type BElemType = BType.getElementType();
    Type CElemType = CType.getElementType();

    if (!isSupportedElementType(AElemType) ||
        !isSupportedElementType(BElemType) ||
        (k3 && (AElemType.isInteger(16) || BElemType.isInteger(16)))) {
      return rewriter.notifyMatchFailure(
          matmulOp, "only int8, int16, and f16 element types are supported");
    }

    if (AElemType != BElemType) {
      return rewriter.notifyMatchFailure(
          matmulOp, "A and B must have the same element type");
    }

    bool isFloatMatmul = AElemType.isF16();
    if (isFloatMatmul) {
      if (!CElemType.isF16() && !(a100 && CElemType.isF32())) {
        return rewriter.notifyMatchFailure(
            matmulOp, "output C must be f16 for fp16 accumulation");
      }
    } else {
      if (!CElemType.isInteger(32)) {
        return rewriter.notifyMatchFailure(
            matmulOp, "output C must be int32 for integer accumulation");
      }
    }

    ArrayRef<int64_t> AShape = AType.getShape();
    ArrayRef<int64_t> BShape = BType.getShape();

    if (AShape.size() != 2 || BShape.size() != 2) {
      return rewriter.notifyMatchFailure(matmulOp,
                                         "only 2D matrices are supported");
    }

    int64_t M = AShape[0];
    int64_t K = AShape[1];
    int64_t N = BShape[1];

    // Get tile sizes for the element type
    int64_t tileM, tileK, tileN;
    getTileSizes(AElemType, tileM, tileK, tileN, k3);
    bool wideningFP16 = a100 && isFloatMatmul;
    if (wideningFP16)
      tileM = tileK = tileN = 8;
    Type accumulatorType = wideningFP16 ? rewriter.getF32Type() : CElemType;

    // This pattern only handles static dimensions
    bool hasStaticDims = !ShapedType::isDynamic(M) &&
                         !ShapedType::isDynamic(K) && !ShapedType::isDynamic(N);

    if (!hasStaticDims) {
      return rewriter.notifyMatchFailure(
          matmulOp, "dynamic dimensions not supported in boundary pattern");
    }

    if (!shapes.empty()) {
      SmallVector<StringRef> selected;
      StringRef(shapes).split(selected, ',', -1, false);
      std::string shape = std::to_string(K) + "x" + std::to_string(N);
      if (!llvm::is_contained(selected, StringRef(shape)))
        return failure();
    }
    if (packedWidth && (M != 1 || N % packedWidth != 0))
      return rewriter.notifyMatchFailure(
          matmulOp, "packed IME requires M=1 and N divisible by packed width");
    if (fastGemm &&
        (!a100 || !isFloatMatmul || !CElemType.isF16() || M < 8 || M % 8 ||
         K % 8 || N % 32 || !AType.getLayout().isIdentity() ||
         !CType.getLayout().isIdentity() || packedWidth))
      return rewriter.notifyMatchFailure(
          matmulOp, "A100 GEMM requires contiguous FP16 A/C, M%8=K%8=N%32=0");
    if (verifyFP16 && isFloatMatmul)
      insertFP16IMECheck(rewriter, loc, matmulOp->getParentOfType<ModuleOp>(),
                         a100, matmulOp->getParentOfType<func::FuncOp>());

    if (fastGemm) {
      // Set by model export for a verified immutable FP16 RHS. A value of -1
      // requests widening RVV. Other exponents describe exact powers of two.
      ArrayRef<int8_t> bExponents;
      if (preserveSubnormals) {
        auto attr = matmulOp->getAttrOfType<DenseI8ArrayAttr>(
            "ime.prefill_b_exponents");
        if (attr && attr.size() == N / gemmPanelWidth &&
            llvm::all_of(attr.asArrayRef(),
                         [](int8_t exp) { return exp >= -1 && exp <= 10; }))
          bExponents = attr.asArrayRef();
      }
      auto index = [&](int64_t value) -> Value {
        return arith::ConstantIndexOp::create(rewriter, loc, value);
      };
      Value zero = index(0), eight = index(8), one = index(1);
      Value boundM = index(M), boundK = index(K), boundN = index(N);
      Value packedA = memref::AllocOp::create(
          rewriter, loc, MemRefType::get({M * K}, AElemType));
      Value aScales;
      if (preserveSubnormals)
        aScales = memref::AllocOp::create(
            rewriter, loc, MemRefType::get({M / 8}, rewriter.getF32Type()));
      auto packRows =
          scf::ParallelOp::create(rewriter, loc, ValueRange{zero},
                                  ValueRange{boundM}, ValueRange{eight});
      rewriter.setInsertionPointToStart(packRows.getBody());
      Value row = packRows.getInductionVars()[0];
      Value rowBase = arith::MulIOp::create(rewriter, loc, row, boundK);
      auto packK = scf::ForOp::create(rewriter, loc, zero, boundK, eight);
      rewriter.setInsertionPointToStart(packK.getBody());
      Value kb = packK.getInductionVar();
      Value block = arith::MulIOp::create(rewriter, loc, kb, eight);
      block = arith::AddIOp::create(rewriter, loc, block, rowBase);
      auto packRow = scf::ForOp::create(rewriter, loc, zero, eight, one);
      rewriter.setInsertionPointToStart(packRow.getBody());
      Value r = packRow.getInductionVar();
      Value sourceRow = arith::AddIOp::create(rewriter, loc, row, r);
      Value offset = arith::MulIOp::create(rewriter, loc, r, eight);
      offset = arith::AddIOp::create(rewriter, loc, offset, block);
      Value vector =
          vector::LoadOp::create(rewriter, loc, VectorType::get({8}, AElemType),
                                 A, ValueRange{sourceRow, kb});
      vector::StoreOp::create(rewriter, loc, vector, packedA,
                              ValueRange{offset});
      if (preserveSubnormals) {
        rewriter.setInsertionPointAfter(packK);
        Value scale =
            normalizeFP16Panel(rewriter, loc, packedA, rowBase, 8 * K);
        Value panel = arith::DivUIOp::create(rewriter, loc, row, eight);
        memref::StoreOp::create(rewriter, loc, scale, aScales, panel);
      }
      rewriter.setInsertionPointAfter(packRows);

      Value bExponentTable;
      if (!bExponents.empty() && !llvm::all_of(bExponents, [&](int8_t e) {
            return e == bExponents.front();
          })) {
        auto module = matmulOp->getParentOfType<ModuleOp>();
        SymbolTable symbols(module);
        auto tableType =
            MemRefType::get({N / gemmPanelWidth}, rewriter.getI8Type());
        memref::GlobalOp global;
        {
          OpBuilder::InsertionGuard guard(rewriter);
          rewriter.setInsertionPointToStart(module.getBody());
          auto tensorType = RankedTensorType::get(tableType.getShape(),
                                                  tableType.getElementType());
          global = memref::GlobalOp::create(
              rewriter, loc, "__buddy_ime_b_exponents",
              rewriter.getStringAttr("private"), tableType,
              DenseIntElementsAttr::get(tensorType, bExponents),
              /*constant=*/true, /*alignment=*/nullptr);
          symbols.insert(global);
        }
        bExponentTable = memref::GetGlobalOp::create(rewriter, loc, tableType,
                                                     global.getSymName());
      }
      auto columns = scf::ParallelOp::create(rewriter, loc, ValueRange{zero},
                                             ValueRange{boundN},
                                             ValueRange{index(gemmPanelWidth)});
      rewriter.setInsertionPointToStart(columns.getBody());
      Value column = columns.getInductionVars()[0];
      Value packedB = memref::AllocOp::create(
          rewriter, loc, MemRefType::get({K * gemmPanelWidth}, BElemType));
      auto pack = [&](OpBuilder &b, Value factor = {}) {
        PackBF16Op::create(b, loc, packedB, B, column, b.getI64IntegerAttr(K),
                           factor);
      };
      Value bScale;
      if (bExponents.empty()) {
        pack(rewriter);
        if (preserveSubnormals)
          bScale = normalizeFP16Panel(rewriter, loc, packedB, zero,
                                      K * gemmPanelWidth);
      } else {
        Value exponent;
        if (bExponentTable) {
          Value panel = arith::DivUIOp::create(rewriter, loc, column,
                                               index(gemmPanelWidth));
          exponent =
              memref::LoadOp::create(rewriter, loc, bExponentTable, panel);
        } else {
          exponent = arith::ConstantIntOp::create(rewriter, loc,
                                                  bExponents.front(), 8);
        }
        Value exponentZero = arith::ConstantIntOp::create(rewriter, loc, 0, 8);
        Value shift = arith::ExtUIOp::create(rewriter, loc,
                                             rewriter.getI16Type(), exponent);
        auto needsShift = [](int8_t e) { return e > 0; };
        if (llvm::all_of(bExponents, needsShift)) {
          pack(rewriter, fp16Scale(rewriter, loc, shift));
        } else if (llvm::any_of(bExponents, needsShift)) {
          Value positive = arith::CmpIOp::create(
              rewriter, loc, arith::CmpIPredicate::sgt, exponent, exponentZero);
          scf::IfOp::create(
              rewriter, loc, positive,
              [&](OpBuilder &b, Location loc) {
                pack(b, fp16Scale(b, loc, shift));
                scf::YieldOp::create(b, loc);
              },
              [&](OpBuilder &b, Location loc) {
                pack(b);
                scf::YieldOp::create(b, loc);
              });
        } else {
          pack(rewriter);
        }
        bScale = fp32InverseScale(rewriter, loc, shift);
        if (llvm::any_of(bExponents, [](int8_t e) { return e < 0; })) {
          Value safe = arith::CmpIOp::create(
              rewriter, loc, arith::CmpIPredicate::sge, exponent, exponentZero);
          Value unset = arith::ConstantFloatOp::create(
              rewriter, loc, rewriter.getF32Type(), APFloat(0.f));
          bScale = arith::SelectOp::create(rewriter, loc, safe, bScale, unset);
        }
      }
      auto rows = scf::ForOp::create(rewriter, loc, zero, boundM, eight);
      rewriter.setInsertionPointToStart(rows.getBody());
      Value outputRow = rows.getInductionVar();
      auto emitGemm = [&](OpBuilder &b, Value inverse = {}) {
        GemmF16Op::create(b, loc, C, packedA, packedB, outputRow, column,
                          b.getI64IntegerAttr(K), b.getI64IntegerAttr(N),
                          inverse);
      };
      if (preserveSubnormals) {
        Value panel = arith::DivUIOp::create(rewriter, loc, outputRow, eight);
        Value aScale = memref::LoadOp::create(rewriter, loc, aScales, panel);
        Value inverse = arith::MulFOp::create(rewriter, loc, aScale, bScale);
        auto f32 = rewriter.getF32Type();
        Value zeroF =
            arith::ConstantFloatOp::create(rewriter, loc, f32, APFloat(0.f));
        Value oneF =
            arith::ConstantFloatOp::create(rewriter, loc, f32, APFloat(1.f));
        Value unsafe = arith::CmpFOp::create(
            rewriter, loc, arith::CmpFPredicate::OEQ, inverse, zeroF);
        scf::IfOp::create(
            rewriter, loc, unsafe,
            [&](OpBuilder &b, Location loc) {
              emitWidenedGemmTile(b, loc, C, packedA, packedB, outputRow,
                                  column, aScale, bScale, boundK);
              scf::YieldOp::create(b, loc);
            },
            [&](OpBuilder &b, Location loc) {
              Value neutral = arith::CmpFOp::create(
                  b, loc, arith::CmpFPredicate::OEQ, inverse, oneF);
              scf::IfOp::create(
                  b, loc, neutral,
                  [&](OpBuilder &b, Location loc) {
                    emitGemm(b);
                    scf::YieldOp::create(b, loc);
                  },
                  [&](OpBuilder &b, Location loc) {
                    emitGemm(b, inverse);
                    scf::YieldOp::create(b, loc);
                  });
              scf::YieldOp::create(b, loc);
            });
      } else {
        emitGemm(rewriter);
      }
      rewriter.setInsertionPointAfter(rows);
      memref::DeallocOp::create(rewriter, loc, packedB);
      rewriter.setInsertionPointAfter(columns);
      if (preserveSubnormals)
        memref::DeallocOp::create(rewriter, loc, aScales);
      memref::DeallocOp::create(rewriter, loc, packedA);
      rewriter.eraseOp(matmulOp);
      return success();
    }

    if (fastGemv) {
      if (!a100 || !isFloatMatmul || !CElemType.isF16() || M != 1 ||
          packedWidth < 8 || packedWidth > 32 || packedWidth % 8 || K % 8 ||
          N % packedWidth)
        return matmulOp.emitError("A100 fast GEMV requires FP16 M=1, K%8=0, "
                                  "and aligned 8/16/24/32-column panels");
      Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
      Value bound = arith::ConstantIndexOp::create(rewriter, loc, N);
      Value step = arith::ConstantIndexOp::create(rewriter, loc, packedWidth);
      A = checkGemvStrides(rewriter, loc, A);
      B = checkGemvStrides(rewriter, loc, B);
      C = checkGemvStrides(rewriter, loc, C);
      bool unroll = K % 16 == 0 && (N <= 256 || K == N);
      int64_t prefetch = N <= 256 ? 0 : (unroll ? 1024 : 512);
      auto loop = scf::ParallelOp::create(rewriter, loc, ValueRange{zero},
                                          ValueRange{bound}, ValueRange{step});
      rewriter.setInsertionPointToStart(loop.getBody());
      GemvF16Op::create(rewriter, loc, C, A, B, loop.getInductionVars()[0],
                        rewriter.getI64IntegerAttr(K),
                        rewriter.getI64IntegerAttr(prefetch),
                        rewriter.getBoolAttr(unroll),
                        rewriter.getI64IntegerAttr(packedWidth));
      rewriter.eraseOp(matmulOp);
      return success();
    }

    // Calculate number of tiles (ceiling division)
    int64_t numTilesM = (M + tileM - 1) / tileM;
    int64_t numTilesK = (K + tileK - 1) / tileK;
    int64_t numTilesN = (N + tileN - 1) / tileN;

    // Create constants
    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
    Value tileMVal = arith::ConstantIndexOp::create(rewriter, loc, tileM);
    Value tileKVal = arith::ConstantIndexOp::create(rewriter, loc, tileK);
    Value tileNVal = arith::ConstantIndexOp::create(rewriter, loc, tileN);
    Value boundM = arith::ConstantIndexOp::create(rewriter, loc, M);
    Value boundK = arith::ConstantIndexOp::create(rewriter, loc, K);
    Value boundN = arith::ConstantIndexOp::create(rewriter, loc, N);
    Value numTilesMVal =
        arith::ConstantIndexOp::create(rewriter, loc, numTilesM);
    Value numTilesKVal =
        arith::ConstantIndexOp::create(rewriter, loc, numTilesK);
    Value numTilesNVal =
        arith::ConstantIndexOp::create(rewriter, loc, numTilesN);

    Value flatB;
    Value packedWidthVal;
    if (packedWidth) {
      auto metadata =
          memref::ExtractStridedMetadataOp::create(rewriter, loc, B);
      auto layout = StridedLayoutAttr::get(
          rewriter.getContext(), ShapedType::kDynamic, ArrayRef<int64_t>{1});
      auto flatType = MemRefType::get({K * N}, BElemType, layout);
      flatB = memref::ReinterpretCastOp::create(
          rewriter, loc, flatType, metadata.getBaseBuffer(),
          metadata.getOffset(),
          ArrayRef<OpFoldResult>{rewriter.getIndexAttr(K * N)},
          ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1)});
      packedWidthVal =
          arith::ConstantIndexOp::create(rewriter, loc, packedWidth);
    }

    // Create zero constants for padding
    Value zeroElem = arith::ConstantOp::create(rewriter, loc, AElemType,
                                               rewriter.getZeroAttr(AElemType));
    // Zero constant for C tile (type depends on element type: f16 or i32)
    Value zeroC = arith::ConstantOp::create(
        rewriter, loc, accumulatorType, rewriter.getZeroAttr(accumulatorType));

    auto ATileType = MemRefType::get({tileM, tileK}, AElemType);
    auto BTileType = MemRefType::get({tileN, tileK},
                                     AElemType); // [N, K] for column-major pack
    auto CTileType = MemRefType::get({tileM, tileN}, accumulatorType);

    Value ATile, BTile, CTile;
    if (!parallelTiles) {
      ATile = memref::AllocaOp::create(rewriter, loc, ATileType);
      BTile = memref::AllocaOp::create(rewriter, loc, BTileType);
      CTile = memref::AllocaOp::create(rewriter, loc, CTileType);
    }

    // Loop over M tiles
    auto loopTileM = scf::ForOp::create(rewriter, loc, c0, numTilesMVal, c1);
    rewriter.setInsertionPointToStart(loopTileM.getBody());
    Value tileIdxM = loopTileM.getInductionVar();
    Value baseM = arith::MulIOp::create(rewriter, loc, tileIdxM, tileMVal);

    // Loop over N tiles
    Value tileIdxN;
    if (parallelTiles) {
      auto loopTileN =
          scf::ParallelOp::create(rewriter, loc, ValueRange{c0},
                                  ValueRange{numTilesNVal}, ValueRange{c1});
      rewriter.setInsertionPointToStart(loopTileN.getBody());
      tileIdxN = loopTileN.getInductionVars()[0];
    } else {
      auto loopTileN = scf::ForOp::create(rewriter, loc, c0, numTilesNVal, c1);
      rewriter.setInsertionPointToStart(loopTileN.getBody());
      tileIdxN = loopTileN.getInductionVar();
    }
    Value baseN = arith::MulIOp::create(rewriter, loc, tileIdxN, tileNVal);

    // Each parallel N tile needs its own scratch matrices.
    if (parallelTiles) {
      ATile = memref::AllocaOp::create(rewriter, loc, ATileType);
      BTile = memref::AllocaOp::create(rewriter, loc, BTileType);
      CTile = memref::AllocaOp::create(rewriter, loc, CTileType);
    }

    // Initialize CTile to zeros (or copy from C for initial values)
    auto initCLoop1 = scf::ForOp::create(rewriter, loc, c0, tileMVal, c1);
    rewriter.setInsertionPointToStart(initCLoop1.getBody());
    Value initCi = initCLoop1.getInductionVar();
    auto initCLoop2 = scf::ForOp::create(rewriter, loc, c0, tileNVal, c1);
    rewriter.setInsertionPointToStart(initCLoop2.getBody());
    Value initCj = initCLoop2.getInductionVar();

    // Calculate global indices
    Value globalCi = arith::AddIOp::create(rewriter, loc, baseM, initCi);
    Value globalCj = arith::AddIOp::create(rewriter, loc, baseN, initCj);

    // Check if within bounds
    Value inBoundM = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, globalCi, boundM);
    Value inBoundN = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, globalCj, boundN);
    Value inBound = arith::AndIOp::create(rewriter, loc, inBoundM, inBoundN);

    // Load from C if in bounds, else use zero
    auto selectC = scf::IfOp::create(rewriter, loc, accumulatorType, inBound,
                                     /*withElseRegion=*/true);
    rewriter.setInsertionPointToStart(&selectC.getThenRegion().front());
    Value cLoadVal = memref::LoadOp::create(rewriter, loc, C,
                                            ValueRange{globalCi, globalCj});
    if (wideningFP16 && CElemType.isF16())
      cLoadVal =
          arith::ExtFOp::create(rewriter, loc, accumulatorType, cLoadVal);
    scf::YieldOp::create(rewriter, loc, cLoadVal);
    rewriter.setInsertionPointToStart(&selectC.getElseRegion().front());
    scf::YieldOp::create(rewriter, loc, zeroC);
    rewriter.setInsertionPointAfter(selectC);

    memref::StoreOp::create(rewriter, loc, selectC.getResult(0), CTile,
                            ValueRange{initCi, initCj});
    rewriter.setInsertionPointAfter(initCLoop1);

    // Loop over K tiles
    auto loopTileK = scf::ForOp::create(rewriter, loc, c0, numTilesKVal, c1);
    rewriter.setInsertionPointToStart(loopTileK.getBody());
    Value tileIdxK = loopTileK.getInductionVar();
    Value baseK = arith::MulIOp::create(rewriter, loc, tileIdxK, tileKVal);

    // Copy A tile with boundary handling
    auto copyALoop1 = scf::ForOp::create(rewriter, loc, c0, tileMVal, c1);
    rewriter.setInsertionPointToStart(copyALoop1.getBody());
    Value copyAi = copyALoop1.getInductionVar();
    auto copyALoop2 = scf::ForOp::create(rewriter, loc, c0, tileKVal, c1);
    rewriter.setInsertionPointToStart(copyALoop2.getBody());
    Value copyAk = copyALoop2.getInductionVar();

    Value globalAi = arith::AddIOp::create(rewriter, loc, baseM, copyAi);
    Value globalAk = arith::AddIOp::create(rewriter, loc, baseK, copyAk);
    Value inBoundAM = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, globalAi, boundM);
    Value inBoundAK = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, globalAk, boundK);
    Value inBoundA = arith::AndIOp::create(rewriter, loc, inBoundAM, inBoundAK);

    auto selectA = scf::IfOp::create(rewriter, loc, AElemType, inBoundA,
                                     /*withElseRegion=*/true);
    rewriter.setInsertionPointToStart(&selectA.getThenRegion().front());
    Value aLoadVal = memref::LoadOp::create(rewriter, loc, A,
                                            ValueRange{globalAi, globalAk});
    scf::YieldOp::create(rewriter, loc, aLoadVal);
    rewriter.setInsertionPointToStart(&selectA.getElseRegion().front());
    scf::YieldOp::create(rewriter, loc, zeroElem);
    rewriter.setInsertionPointAfter(selectA);

    memref::StoreOp::create(rewriter, loc, selectA.getResult(0), ATile,
                            ValueRange{copyAi, copyAk});
    rewriter.setInsertionPointAfter(copyALoop1);

    // Copy B tile with boundary handling
    // Note: B is stored in column-major pack format for IME
    // B[k][n] in original matrix -> BTile[n][k] in packed format
    auto copyBLoop1 = scf::ForOp::create(rewriter, loc, c0, tileNVal, c1);
    rewriter.setInsertionPointToStart(copyBLoop1.getBody());
    Value copyBn = copyBLoop1.getInductionVar();
    auto copyBLoop2 = scf::ForOp::create(rewriter, loc, c0, tileKVal, c1);
    rewriter.setInsertionPointToStart(copyBLoop2.getBody());
    Value copyBk = copyBLoop2.getInductionVar();

    Value globalBk = arith::AddIOp::create(rewriter, loc, baseK, copyBk);
    Value globalBn = arith::AddIOp::create(rewriter, loc, baseN, copyBn);
    Value inBoundBK = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, globalBk, boundK);
    Value inBoundBN = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, globalBn, boundN);
    Value inBoundB = arith::AndIOp::create(rewriter, loc, inBoundBK, inBoundBN);

    auto selectB = scf::IfOp::create(rewriter, loc, AElemType, inBoundB,
                                     /*withElseRegion=*/true);
    rewriter.setInsertionPointToStart(&selectB.getThenRegion().front());
    Value bLoadVal;
    if (packedWidth) {
      Value panel =
          arith::DivUIOp::create(rewriter, loc, globalBn, packedWidthVal);
      Value lane =
          arith::RemUIOp::create(rewriter, loc, globalBn, packedWidthVal);
      Value panelBase = arith::MulIOp::create(rewriter, loc, panel, boundK);
      Value row = arith::AddIOp::create(rewriter, loc, panelBase, globalBk);
      Value offset = arith::MulIOp::create(rewriter, loc, row, packedWidthVal);
      offset = arith::AddIOp::create(rewriter, loc, offset, lane);
      bLoadVal =
          memref::LoadOp::create(rewriter, loc, flatB, ValueRange{offset});
    } else {
      bLoadVal = memref::LoadOp::create(rewriter, loc, B,
                                        ValueRange{globalBk, globalBn});
    }
    scf::YieldOp::create(rewriter, loc, bLoadVal);
    rewriter.setInsertionPointToStart(&selectB.getElseRegion().front());
    scf::YieldOp::create(rewriter, loc, zeroElem);
    rewriter.setInsertionPointAfter(selectB);

    // Store to BTile[n][k] in column-major pack format
    memref::StoreOp::create(rewriter, loc, selectB.getResult(0), BTile,
                            ValueRange{copyBn, copyBk});
    rewriter.setInsertionPointAfter(copyBLoop1);

    // IME vmadot/vfmadot on contiguous tile buffers
    if (wideningFP16) {
      VfwmadotOp::create(rewriter, loc, CTile, ATile, BTile);
    } else if (AElemType.isF16()) {
      VfmadotOp::create(rewriter, loc, CTile, ATile, BTile);
    } else {
      VmadotOp::create(rewriter, loc, CTile, ATile, BTile);
    }

    // End of K tile loop
    rewriter.setInsertionPointAfter(loopTileK);

    // Copy CTile back to C (only valid elements)
    auto storeCLoop1 = scf::ForOp::create(rewriter, loc, c0, tileMVal, c1);
    rewriter.setInsertionPointToStart(storeCLoop1.getBody());
    Value storeCi = storeCLoop1.getInductionVar();
    auto storeCLoop2 = scf::ForOp::create(rewriter, loc, c0, tileNVal, c1);
    rewriter.setInsertionPointToStart(storeCLoop2.getBody());
    Value storeCj = storeCLoop2.getInductionVar();

    Value globalStoreCi = arith::AddIOp::create(rewriter, loc, baseM, storeCi);
    Value globalStoreCj = arith::AddIOp::create(rewriter, loc, baseN, storeCj);
    Value inBoundStoreM = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, globalStoreCi, boundM);
    Value inBoundStoreN = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, globalStoreCj, boundN);
    Value inBoundStore =
        arith::AndIOp::create(rewriter, loc, inBoundStoreM, inBoundStoreN);

    auto storeIf = scf::IfOp::create(rewriter, loc, inBoundStore,
                                     /*withElseRegion=*/false);
    rewriter.setInsertionPointToStart(&storeIf.getThenRegion().front());
    Value cResult = memref::LoadOp::create(rewriter, loc, CTile,
                                           ValueRange{storeCi, storeCj});
    if (wideningFP16 && CElemType.isF16())
      cResult = arith::TruncFOp::create(rewriter, loc, CElemType, cResult);
    memref::StoreOp::create(rewriter, loc, cResult, C,
                            ValueRange{globalStoreCi, globalStoreCj});

    rewriter.setInsertionPointAfter(storeCLoop1);

    // End of N and M tile loops
    rewriter.setInsertionPointAfter(loopTileM);

    // Erase the original operation
    rewriter.eraseOp(matmulOp);

    return success();
  }

private:
  bool k3;
  std::string shapes;
  int64_t packedWidth;
  bool parallelTiles;
  bool verifyFP16;
  bool a100;
  bool fastGemv;
  bool fastGemm;
  int64_t gemmPanelWidth;
  bool preserveSubnormals;
};

class GenericMatmulToIMELowering : public OpRewritePattern<linalg::GenericOp> {
public:
  GenericMatmulToIMELowering(MLIRContext *context, bool k3)
      : OpRewritePattern<linalg::GenericOp>(context), k3(k3) {}

private:
  bool k3;

public:
  LogicalResult matchAndRewrite(linalg::GenericOp genericOp,
                                PatternRewriter &rewriter) const override {

    if (genericOp.getInputs().size() != 2 || genericOp.getOutputs().size() != 1)
      return failure();

    auto iteratorTypes = genericOp.getIteratorTypesArray();
    if (iteratorTypes.size() != 3)
      return failure();

    if (iteratorTypes[0] != utils::IteratorType::parallel ||
        iteratorTypes[1] != utils::IteratorType::parallel ||
        iteratorTypes[2] != utils::IteratorType::reduction)
      return failure();

    auto indexingMaps = genericOp.getIndexingMapsArray();
    if (indexingMaps.size() != 3)
      return failure();

    AffineMap mapA = indexingMaps[0];
    AffineMap mapB = indexingMaps[1];
    AffineMap mapC = indexingMaps[2];

    auto d0 = rewriter.getAffineDimExpr(0);
    auto d1 = rewriter.getAffineDimExpr(1);
    auto d2 = rewriter.getAffineDimExpr(2);

    auto expectedMapA = AffineMap::get(3, 0, {d0, d2}, rewriter.getContext());
    auto expectedMapB = AffineMap::get(3, 0, {d2, d1}, rewriter.getContext());
    auto expectedMapC = AffineMap::get(3, 0, {d0, d1}, rewriter.getContext());

    if (mapA != expectedMapA || mapB != expectedMapB || mapC != expectedMapC)
      return failure();

    Block &body = genericOp.getRegion().front();
    if (body.getOperations().size() != 3)
      return failure();

    auto ops = body.getOperations().begin();
    auto *firstOp = &*ops++;
    auto *secondOp = &*ops++;
    auto *yieldOp = &*ops;

    if (!isa<arith::MulIOp, arith::MulFOp>(firstOp))
      return failure();
    if (!isa<arith::AddIOp, arith::AddFOp>(secondOp))
      return failure();
    if (!isa<linalg::YieldOp>(yieldOp))
      return failure();

    Location loc = genericOp.getLoc();
    Value A = genericOp.getInputs()[0];
    Value B = genericOp.getInputs()[1];
    Value C = genericOp.getOutputs()[0];

    auto AType = dyn_cast<MemRefType>(A.getType());
    auto BType = dyn_cast<MemRefType>(B.getType());
    auto CType = dyn_cast<MemRefType>(C.getType());

    if (!AType || !BType || !CType)
      return failure();

    Type AElemType = AType.getElementType();
    if (!isSupportedElementType(AElemType))
      return failure();

    if (k3) {
      // Use the boundary-aware named matmul path, including B transposition.
      // A generic with the same op names but a different scalar computation
      // must not be mistaken for a dot product.
      auto args = body.getArguments();
      auto samePair = [](Value a, Value b, Value x, Value y) {
        return (a == x && b == y) || (a == y && b == x);
      };
      if (AElemType.isInteger(16) ||
          !samePair(firstOp->getOperand(0), firstOp->getOperand(1), args[0],
                    args[1]) ||
          !samePair(secondOp->getOperand(0), secondOp->getOperand(1),
                    firstOp->getResult(0), args[2]) ||
          yieldOp->getOperand(0) != secondOp->getResult(0))
        return failure();
      linalg::MatmulOp::create(rewriter, loc, ValueRange{A, B}, ValueRange{C});
      rewriter.eraseOp(genericOp);
      return success();
    }

    bool isFloatGeneric = AElemType.isF16();
    int64_t tileM, tileK, tileN;
    getTileSizes(AElemType, tileM, tileK, tileN, k3);

    ArrayRef<int64_t> AShape = AType.getShape();
    ArrayRef<int64_t> BShape = BType.getShape();
    int64_t M = AShape[0];
    int64_t K = AShape[1];
    int64_t N = BShape[1];

    bool isDynamic = ShapedType::isDynamic(M) || ShapedType::isDynamic(K) ||
                     ShapedType::isDynamic(N);

    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value stepM = arith::ConstantIndexOp::create(rewriter, loc, tileM);
    Value stepK = arith::ConstantIndexOp::create(rewriter, loc, tileK);
    Value stepN = arith::ConstantIndexOp::create(rewriter, loc, tileN);

    Value boundM, boundK, boundN;
    if (isDynamic) {
      boundM = memref::DimOp::create(rewriter, loc, A, 0);
      boundK = memref::DimOp::create(rewriter, loc, A, 1);
      boundN = memref::DimOp::create(rewriter, loc, B, 1);
    } else {
      boundM = arith::ConstantIndexOp::create(rewriter, loc, M);
      boundK = arith::ConstantIndexOp::create(rewriter, loc, K);
      boundN = arith::ConstantIndexOp::create(rewriter, loc, N);
    }

    auto loopI = scf::ForOp::create(rewriter, loc, c0, boundM, stepM);
    rewriter.setInsertionPointToStart(loopI.getBody());
    Value ivI = loopI.getInductionVar();

    auto loopJ = scf::ForOp::create(rewriter, loc, c0, boundN, stepN);
    rewriter.setInsertionPointToStart(loopJ.getBody());
    Value ivJ = loopJ.getInductionVar();

    auto loopK = scf::ForOp::create(rewriter, loc, c0, boundK, stepK);
    rewriter.setInsertionPointToStart(loopK.getBody());
    Value ivK = loopK.getInductionVar();

    SmallVector<OpFoldResult> aOffsets = {ivI, ivK};
    SmallVector<OpFoldResult> aSizes = {rewriter.getIndexAttr(tileM),
                                        rewriter.getIndexAttr(tileK)};
    SmallVector<OpFoldResult> strides = {rewriter.getIndexAttr(1),
                                         rewriter.getIndexAttr(1)};

    Value ATile =
        memref::SubViewOp::create(rewriter, loc, A, aOffsets, aSizes, strides);

    SmallVector<OpFoldResult> bOffsets = {ivK, ivJ};
    SmallVector<OpFoldResult> bSizes = {rewriter.getIndexAttr(tileK),
                                        rewriter.getIndexAttr(tileN)};
    Value BTile =
        memref::SubViewOp::create(rewriter, loc, B, bOffsets, bSizes, strides);

    SmallVector<OpFoldResult> cOffsets = {ivI, ivJ};
    SmallVector<OpFoldResult> cSizes = {rewriter.getIndexAttr(tileM),
                                        rewriter.getIndexAttr(tileN)};
    Value CTile =
        memref::SubViewOp::create(rewriter, loc, C, cOffsets, cSizes, strides);

    if (isFloatGeneric) {
      VfmadotOp::create(rewriter, loc, CTile, ATile, BTile);
    } else {
      VmadotOp::create(rewriter, loc, CTile, ATile, BTile);
    }

    rewriter.setInsertionPointAfter(loopI);
    rewriter.eraseOp(genericOp);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// Conv2D to IME Lowering Pattern (with Sliding-Window Instructions)
//===----------------------------------------------------------------------===//

/// Pattern to lower linalg.batch_matmul_transpose_b to IME operations.
/// Handles batched matmul where B is transposed: C[b,m,n] += A[b,m,k] *
/// B[b,n,k] B is already in [N,K] layout per batch, which is IME's expected
/// column-major pack format — no repack needed.

class BatchMatmulTransposeBToIMELowering
    : public OpRewritePattern<linalg::BatchMatmulOp> {
public:
  BatchMatmulTransposeBToIMELowering(MLIRContext *context, bool k3)
      : OpRewritePattern<linalg::BatchMatmulOp>(context), k3(k3) {}

private:
  bool k3;

public:
  LogicalResult matchAndRewrite(linalg::BatchMatmulOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    if (!isa<linalg::BatchMatmulTransposeBOp>(op.getOperation()))
      return rewriter.notifyMatchFailure(op,
                                         "requires transposed B indexing maps");

    Value A = op.getInputs()[0];  // [Batch, M, K]
    Value B = op.getInputs()[1];  // [Batch, N, K] (transposed)
    Value C = op.getOutputs()[0]; // [Batch, M, N]

    auto AType = dyn_cast<MemRefType>(A.getType());
    auto BType = dyn_cast<MemRefType>(B.getType());
    auto CType = dyn_cast<MemRefType>(C.getType());

    if (!AType || !BType || !CType)
      return rewriter.notifyMatchFailure(op, "operands must be memref types");

    Type AElemType = AType.getElementType();
    Type BElemType = BType.getElementType();
    Type CElemType = CType.getElementType();

    if (!isSupportedElementType(AElemType) ||
        !isSupportedElementType(BElemType) ||
        (k3 && (AElemType.isInteger(16) || BElemType.isInteger(16))))
      return rewriter.notifyMatchFailure(
          op, "only int8, int16, and f16 element types are supported");

    if (AElemType != BElemType)
      return rewriter.notifyMatchFailure(
          op, "A and B must have the same element type");

    bool isFloat = AElemType.isF16();
    if (isFloat) {
      if (!CElemType.isF16())
        return rewriter.notifyMatchFailure(
            op, "output C must be f16 for fp16 accumulation");
    } else {
      if (!CElemType.isInteger(32))
        return rewriter.notifyMatchFailure(
            op, "output C must be int32 for integer accumulation");
    }

    ArrayRef<int64_t> AShape = AType.getShape(); // [Batch, M, K]
    ArrayRef<int64_t> BShape = BType.getShape(); // [Batch, N, K]

    if (AShape.size() != 3 || BShape.size() != 3)
      return rewriter.notifyMatchFailure(op, "only 3D tensors are supported");

    int64_t Batch = AShape[0];
    int64_t M = AShape[1];
    int64_t K = AShape[2];
    int64_t N = BShape[1];

    if (ShapedType::isDynamic(Batch) || ShapedType::isDynamic(M) ||
        ShapedType::isDynamic(K) || ShapedType::isDynamic(N))
      return rewriter.notifyMatchFailure(op,
                                         "dynamic dimensions not supported");

    int64_t tileM, tileK, tileN;
    getTileSizes(AElemType, tileM, tileK, tileN, k3);

    int64_t numTilesM = (M + tileM - 1) / tileM;
    int64_t numTilesK = (K + tileK - 1) / tileK;
    int64_t numTilesN = (N + tileN - 1) / tileN;

    // Constants
    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
    Value tileMVal = arith::ConstantIndexOp::create(rewriter, loc, tileM);
    Value tileKVal = arith::ConstantIndexOp::create(rewriter, loc, tileK);
    Value tileNVal = arith::ConstantIndexOp::create(rewriter, loc, tileN);
    Value boundM = arith::ConstantIndexOp::create(rewriter, loc, M);
    Value boundK = arith::ConstantIndexOp::create(rewriter, loc, K);
    Value boundN = arith::ConstantIndexOp::create(rewriter, loc, N);
    Value numTilesMVal =
        arith::ConstantIndexOp::create(rewriter, loc, numTilesM);
    Value numTilesKVal =
        arith::ConstantIndexOp::create(rewriter, loc, numTilesK);
    Value numTilesNVal =
        arith::ConstantIndexOp::create(rewriter, loc, numTilesN);
    Value batchBound = arith::ConstantIndexOp::create(rewriter, loc, Batch);

    Value zeroElem = arith::ConstantOp::create(rewriter, loc, AElemType,
                                               rewriter.getZeroAttr(AElemType));
    Value zeroC = arith::ConstantOp::create(rewriter, loc, CElemType,
                                            rewriter.getZeroAttr(CElemType));

    auto ATileType = MemRefType::get({tileM, tileK}, AElemType);
    // B is [N,K] per batch — already column-major pack for IME
    auto BTileType = MemRefType::get({tileN, tileK}, AElemType);
    auto CTileType = MemRefType::get({tileM, tileN}, CElemType);

    Value ATile = memref::AllocaOp::create(rewriter, loc, ATileType);
    Value BTile = memref::AllocaOp::create(rewriter, loc, BTileType);
    Value CTile = memref::AllocaOp::create(rewriter, loc, CTileType);

    // Batch loop
    auto loopBatch = scf::ForOp::create(rewriter, loc, c0, batchBound, c1);
    rewriter.setInsertionPointToStart(loopBatch.getBody());
    Value batchIdx = loopBatch.getInductionVar();

    // Loop over M tiles
    auto loopTileM = scf::ForOp::create(rewriter, loc, c0, numTilesMVal, c1);
    rewriter.setInsertionPointToStart(loopTileM.getBody());
    Value tileIdxM = loopTileM.getInductionVar();
    Value baseM = arith::MulIOp::create(rewriter, loc, tileIdxM, tileMVal);

    // Loop over N tiles
    auto loopTileN = scf::ForOp::create(rewriter, loc, c0, numTilesNVal, c1);
    rewriter.setInsertionPointToStart(loopTileN.getBody());
    Value tileIdxN = loopTileN.getInductionVar();
    Value baseN = arith::MulIOp::create(rewriter, loc, tileIdxN, tileNVal);

    // Initialize CTile from C[batch, m, n]
    auto initCLoop1 = scf::ForOp::create(rewriter, loc, c0, tileMVal, c1);
    rewriter.setInsertionPointToStart(initCLoop1.getBody());
    Value initCi = initCLoop1.getInductionVar();
    auto initCLoop2 = scf::ForOp::create(rewriter, loc, c0, tileNVal, c1);
    rewriter.setInsertionPointToStart(initCLoop2.getBody());
    Value initCj = initCLoop2.getInductionVar();

    Value globalCi = arith::AddIOp::create(rewriter, loc, baseM, initCi);
    Value globalCj = arith::AddIOp::create(rewriter, loc, baseN, initCj);

    Value inBoundM = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, globalCi, boundM);
    Value inBoundN = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, globalCj, boundN);
    Value inBound = arith::AndIOp::create(rewriter, loc, inBoundM, inBoundN);

    auto selectC = scf::IfOp::create(rewriter, loc, CElemType, inBound,
                                     /*withElseRegion=*/true);
    rewriter.setInsertionPointToStart(&selectC.getThenRegion().front());
    Value cLoadVal = memref::LoadOp::create(
        rewriter, loc, C, ValueRange{batchIdx, globalCi, globalCj});
    scf::YieldOp::create(rewriter, loc, cLoadVal);
    rewriter.setInsertionPointToStart(&selectC.getElseRegion().front());
    scf::YieldOp::create(rewriter, loc, zeroC);
    rewriter.setInsertionPointAfter(selectC);

    memref::StoreOp::create(rewriter, loc, selectC.getResult(0), CTile,
                            ValueRange{initCi, initCj});
    rewriter.setInsertionPointAfter(initCLoop1);

    // K tile loop
    auto loopTileK = scf::ForOp::create(rewriter, loc, c0, numTilesKVal, c1);
    rewriter.setInsertionPointToStart(loopTileK.getBody());
    Value tileIdxK = loopTileK.getInductionVar();
    Value baseK = arith::MulIOp::create(rewriter, loc, tileIdxK, tileKVal);

    // Copy A tile: A[batch, m, k] → ATile[tileM, tileK]
    auto copyALoop1 = scf::ForOp::create(rewriter, loc, c0, tileMVal, c1);
    rewriter.setInsertionPointToStart(copyALoop1.getBody());
    Value copyAi = copyALoop1.getInductionVar();
    auto copyALoop2 = scf::ForOp::create(rewriter, loc, c0, tileKVal, c1);
    rewriter.setInsertionPointToStart(copyALoop2.getBody());
    Value copyAk = copyALoop2.getInductionVar();

    Value globalAi = arith::AddIOp::create(rewriter, loc, baseM, copyAi);
    Value globalAk = arith::AddIOp::create(rewriter, loc, baseK, copyAk);
    Value inBoundAM = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, globalAi, boundM);
    Value inBoundAK = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, globalAk, boundK);
    Value inBoundA = arith::AndIOp::create(rewriter, loc, inBoundAM, inBoundAK);

    auto selectA = scf::IfOp::create(rewriter, loc, AElemType, inBoundA,
                                     /*withElseRegion=*/true);
    rewriter.setInsertionPointToStart(&selectA.getThenRegion().front());
    Value aLoadVal = memref::LoadOp::create(
        rewriter, loc, A, ValueRange{batchIdx, globalAi, globalAk});
    scf::YieldOp::create(rewriter, loc, aLoadVal);
    rewriter.setInsertionPointToStart(&selectA.getElseRegion().front());
    scf::YieldOp::create(rewriter, loc, zeroElem);
    rewriter.setInsertionPointAfter(selectA);

    memref::StoreOp::create(rewriter, loc, selectA.getResult(0), ATile,
                            ValueRange{copyAi, copyAk});
    rewriter.setInsertionPointAfter(copyALoop1);

    // Copy B tile: B[batch, n, k] → BTile[tileN, tileK]
    // B is already [N,K] per batch — same as IME's expected format!
    // No transpose/repack needed.
    auto copyBLoop1 = scf::ForOp::create(rewriter, loc, c0, tileNVal, c1);
    rewriter.setInsertionPointToStart(copyBLoop1.getBody());
    Value copyBn = copyBLoop1.getInductionVar();
    auto copyBLoop2 = scf::ForOp::create(rewriter, loc, c0, tileKVal, c1);
    rewriter.setInsertionPointToStart(copyBLoop2.getBody());
    Value copyBk = copyBLoop2.getInductionVar();

    Value globalBn = arith::AddIOp::create(rewriter, loc, baseN, copyBn);
    Value globalBk = arith::AddIOp::create(rewriter, loc, baseK, copyBk);
    Value inBoundBN = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, globalBn, boundN);
    Value inBoundBK = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, globalBk, boundK);
    Value inBoundB = arith::AndIOp::create(rewriter, loc, inBoundBN, inBoundBK);

    auto selectB = scf::IfOp::create(rewriter, loc, AElemType, inBoundB,
                                     /*withElseRegion=*/true);
    rewriter.setInsertionPointToStart(&selectB.getThenRegion().front());
    // B[batch, n, k] — already column-major
    Value bLoadVal = memref::LoadOp::create(
        rewriter, loc, B, ValueRange{batchIdx, globalBn, globalBk});
    scf::YieldOp::create(rewriter, loc, bLoadVal);
    rewriter.setInsertionPointToStart(&selectB.getElseRegion().front());
    scf::YieldOp::create(rewriter, loc, zeroElem);
    rewriter.setInsertionPointAfter(selectB);

    // BTile[n,k] — direct copy, no repack
    memref::StoreOp::create(rewriter, loc, selectB.getResult(0), BTile,
                            ValueRange{copyBn, copyBk});
    rewriter.setInsertionPointAfter(copyBLoop1);

    // IME compute
    if (isFloat) {
      VfmadotOp::create(rewriter, loc, CTile, ATile, BTile);
    } else {
      VmadotOp::create(rewriter, loc, CTile, ATile, BTile);
    }

    // End K tile loop
    rewriter.setInsertionPointAfter(loopTileK);

    // Store CTile back to C[batch, m, n]
    auto storeCLoop1 = scf::ForOp::create(rewriter, loc, c0, tileMVal, c1);
    rewriter.setInsertionPointToStart(storeCLoop1.getBody());
    Value storeCi = storeCLoop1.getInductionVar();
    auto storeCLoop2 = scf::ForOp::create(rewriter, loc, c0, tileNVal, c1);
    rewriter.setInsertionPointToStart(storeCLoop2.getBody());
    Value storeCj = storeCLoop2.getInductionVar();

    Value globalStoreCi = arith::AddIOp::create(rewriter, loc, baseM, storeCi);
    Value globalStoreCj = arith::AddIOp::create(rewriter, loc, baseN, storeCj);
    Value inBoundStoreM = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, globalStoreCi, boundM);
    Value inBoundStoreN = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, globalStoreCj, boundN);
    Value inBoundStore =
        arith::AndIOp::create(rewriter, loc, inBoundStoreM, inBoundStoreN);

    auto storeIf = scf::IfOp::create(rewriter, loc, inBoundStore,
                                     /*withElseRegion=*/false);
    rewriter.setInsertionPointToStart(&storeIf.getThenRegion().front());
    Value cResult = memref::LoadOp::create(rewriter, loc, CTile,
                                           ValueRange{storeCi, storeCj});
    memref::StoreOp::create(rewriter, loc, cResult, C,
                            ValueRange{batchIdx, globalStoreCi, globalStoreCj});

    rewriter.setInsertionPointAfter(storeCLoop1);

    // End N, M, Batch loops
    rewriter.setInsertionPointAfter(loopBatch);

    rewriter.eraseOp(op);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Conv2D to IME Lowering Patterns (with Sliding-Window Instructions)
//===----------------------------------------------------------------------===//

/// Pattern to lower linalg.conv_2d_nhwc_hwcf to IME sliding-window operations.

class Conv2DNhwcHwcfToIMELowering
    : public OpRewritePattern<linalg::Conv2DNhwcHwcfOp> {
public:
  using OpRewritePattern<linalg::Conv2DNhwcHwcfOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::Conv2DNhwcHwcfOp convOp,
                                PatternRewriter &rewriter) const override {
    Location loc = convOp.getLoc();

    Value input = convOp.getInputs()[0];
    Value filter = convOp.getInputs()[1];
    Value output = convOp.getOutputs()[0];

    auto inputType = dyn_cast<MemRefType>(input.getType());
    auto filterType = dyn_cast<MemRefType>(filter.getType());
    auto outputType = dyn_cast<MemRefType>(output.getType());

    if (!inputType || !filterType || !outputType)
      return rewriter.notifyMatchFailure(convOp,
                                         "operands must be memref types");

    Type inputElemType = inputType.getElementType();
    if (!inputElemType.isInteger(8))
      return rewriter.notifyMatchFailure(convOp, "only int8 is supported");

    ArrayRef<int64_t> inputShape = inputType.getShape();
    ArrayRef<int64_t> filterShape = filterType.getShape();
    ArrayRef<int64_t> outputShape = outputType.getShape();

    if (inputShape.size() != 4 || filterShape.size() != 4 ||
        outputShape.size() != 4)
      return rewriter.notifyMatchFailure(convOp,
                                         "only 4D tensors are supported");

    int64_t N = inputShape[0];
    int64_t IC = inputShape[3];
    int64_t FH = filterShape[0];
    int64_t FW = filterShape[1];
    int64_t OC = filterShape[3];
    int64_t OH = outputShape[1];
    int64_t OW = outputShape[2];

    int64_t strideH = 1, strideW = 1;

    if (auto stridesAttr = convOp.getStrides()) {
      auto strides = stridesAttr.getValues<int64_t>();
      strideH = strides[0];
      strideW = strides[1];
    }

    const int64_t TILE_M = 4;
    const int64_t TILE_2M = 8;
    const int64_t TILE_K = 8;
    const int64_t TILE_N = 4;

    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);

    Value boundN = arith::ConstantIndexOp::create(rewriter, loc, N);
    Value boundOH = arith::ConstantIndexOp::create(rewriter, loc, OH);
    Value boundOW = arith::ConstantIndexOp::create(rewriter, loc, OW);
    Value boundOC = arith::ConstantIndexOp::create(rewriter, loc, OC);
    Value boundFH = arith::ConstantIndexOp::create(rewriter, loc, FH);
    Value boundFW = arith::ConstantIndexOp::create(rewriter, loc, FW);
    Value boundIC = arith::ConstantIndexOp::create(rewriter, loc, IC);

    Value stepM = arith::ConstantIndexOp::create(rewriter, loc, TILE_M);
    Value stepK = arith::ConstantIndexOp::create(rewriter, loc, TILE_K);
    Value stepN = arith::ConstantIndexOp::create(rewriter, loc, TILE_N);

    Value strideHVal = arith::ConstantIndexOp::create(rewriter, loc, strideH);
    Value strideWVal = arith::ConstantIndexOp::create(rewriter, loc, strideW);

    auto inputTileType = MemRefType::get({TILE_2M, TILE_K}, inputElemType);
    auto filterTileType = MemRefType::get({TILE_K, TILE_N}, inputElemType);
    auto outputTileType =
        MemRefType::get({TILE_M, TILE_N}, rewriter.getI32Type());

    auto loopN = scf::ForOp::create(rewriter, loc, c0, boundN, c1);
    rewriter.setInsertionPointToStart(loopN.getBody());
    Value ivN = loopN.getInductionVar();

    auto loopOH = scf::ForOp::create(rewriter, loc, c0, boundOH, stepM);
    rewriter.setInsertionPointToStart(loopOH.getBody());
    Value ivOH = loopOH.getInductionVar();

    auto loopOC = scf::ForOp::create(rewriter, loc, c0, boundOC, stepN);
    rewriter.setInsertionPointToStart(loopOC.getBody());
    Value ivOC = loopOC.getInductionVar();

    auto loopOW = scf::ForOp::create(rewriter, loc, c0, boundOW, c1);
    rewriter.setInsertionPointToStart(loopOW.getBody());
    Value ivOW = loopOW.getInductionVar();

    auto loopFH = scf::ForOp::create(rewriter, loc, c0, boundFH, c1);
    rewriter.setInsertionPointToStart(loopFH.getBody());
    Value ivFH = loopFH.getInductionVar();

    auto loopFW = scf::ForOp::create(rewriter, loc, c0, boundFW, c1);
    rewriter.setInsertionPointToStart(loopFW.getBody());
    Value ivFW = loopFW.getInductionVar();

    auto loopIC = scf::ForOp::create(rewriter, loc, c0, boundIC, stepK);
    rewriter.setInsertionPointToStart(loopIC.getBody());
    Value ivIC = loopIC.getInductionVar();

    Value inputTile = memref::AllocaOp::create(rewriter, loc, inputTileType);
    Value filterTile = memref::AllocaOp::create(rewriter, loc, filterTileType);
    Value outputTile = memref::AllocaOp::create(rewriter, loc, outputTileType);

    Value ihBase = arith::MulIOp::create(rewriter, loc, ivOH, strideHVal);
    ihBase = arith::AddIOp::create(rewriter, loc, ihBase, ivFH);
    Value iw = arith::MulIOp::create(rewriter, loc, ivOW, strideWVal);
    iw = arith::AddIOp::create(rewriter, loc, iw, ivFW);

    Value tileMBound = arith::ConstantIndexOp::create(rewriter, loc, TILE_M);
    Value tile2MBound = arith::ConstantIndexOp::create(rewriter, loc, TILE_2M);
    Value tileKBound = arith::ConstantIndexOp::create(rewriter, loc, TILE_K);
    Value tileNBound = arith::ConstantIndexOp::create(rewriter, loc, TILE_N);

    auto fillInputLoop = scf::ForOp::create(rewriter, loc, c0, tile2MBound, c1);
    rewriter.setInsertionPointToStart(fillInputLoop.getBody());
    Value fillM = fillInputLoop.getInductionVar();

    auto fillInputInnerLoop =
        scf::ForOp::create(rewriter, loc, c0, tileKBound, c1);
    rewriter.setInsertionPointToStart(fillInputInnerLoop.getBody());
    Value fillK = fillInputInnerLoop.getInductionVar();

    Value mTimesStride =
        arith::MulIOp::create(rewriter, loc, fillM, strideHVal);
    Value inputIH = arith::AddIOp::create(rewriter, loc, ihBase, mTimesStride);
    Value inputIC = arith::AddIOp::create(rewriter, loc, ivIC, fillK);
    Value inputVal = memref::LoadOp::create(
        rewriter, loc, input, ValueRange{ivN, inputIH, iw, inputIC});
    memref::StoreOp::create(rewriter, loc, inputVal, inputTile,
                            ValueRange{fillM, fillK});

    rewriter.setInsertionPointAfter(fillInputLoop);

    auto fillFilterLoop = scf::ForOp::create(rewriter, loc, c0, tileKBound, c1);
    rewriter.setInsertionPointToStart(fillFilterLoop.getBody());
    Value fillFK = fillFilterLoop.getInductionVar();

    auto fillFilterInnerLoop =
        scf::ForOp::create(rewriter, loc, c0, tileNBound, c1);
    rewriter.setInsertionPointToStart(fillFilterInnerLoop.getBody());
    Value fillFN = fillFilterInnerLoop.getInductionVar();

    Value filterIC = arith::AddIOp::create(rewriter, loc, ivIC, fillFK);
    Value filterOC = arith::AddIOp::create(rewriter, loc, ivOC, fillFN);
    Value filterVal = memref::LoadOp::create(
        rewriter, loc, filter, ValueRange{ivFH, ivFW, filterIC, filterOC});
    memref::StoreOp::create(rewriter, loc, filterVal, filterTile,
                            ValueRange{fillFK, fillFN});

    rewriter.setInsertionPointAfter(fillFilterLoop);

    auto loadOutputLoop = scf::ForOp::create(rewriter, loc, c0, tileMBound, c1);
    rewriter.setInsertionPointToStart(loadOutputLoop.getBody());
    Value loadM = loadOutputLoop.getInductionVar();

    auto loadOutputInnerLoop =
        scf::ForOp::create(rewriter, loc, c0, tileNBound, c1);
    rewriter.setInsertionPointToStart(loadOutputInnerLoop.getBody());
    Value loadN = loadOutputInnerLoop.getInductionVar();

    Value outOH = arith::AddIOp::create(rewriter, loc, ivOH, loadM);
    Value outOC = arith::AddIOp::create(rewriter, loc, ivOC, loadN);
    Value outVal = memref::LoadOp::create(rewriter, loc, output,
                                          ValueRange{ivN, outOH, ivOW, outOC});
    memref::StoreOp::create(rewriter, loc, outVal, outputTile,
                            ValueRange{loadM, loadN});

    rewriter.setInsertionPointAfter(loadOutputLoop);

    if (strideH == 1) {
      Vmadot1Op::create(rewriter, loc, outputTile, inputTile, filterTile);
    } else if (strideH == 2) {
      Vmadot2Op::create(rewriter, loc, outputTile, inputTile, filterTile);
    } else if (strideH == 3) {
      Vmadot3Op::create(rewriter, loc, outputTile, inputTile, filterTile);
    } else {
      Value slide = arith::ConstantIntOp::create(rewriter, loc, 0, 64);
      VmadotnOp::create(rewriter, loc, outputTile, inputTile, filterTile,
                        slide);
    }

    auto storeOutputLoop =
        scf::ForOp::create(rewriter, loc, c0, tileMBound, c1);
    rewriter.setInsertionPointToStart(storeOutputLoop.getBody());
    Value storeM = storeOutputLoop.getInductionVar();

    auto storeOutputInnerLoop =
        scf::ForOp::create(rewriter, loc, c0, tileNBound, c1);
    rewriter.setInsertionPointToStart(storeOutputInnerLoop.getBody());
    Value storeN = storeOutputInnerLoop.getInductionVar();

    Value storeOH = arith::AddIOp::create(rewriter, loc, ivOH, storeM);
    Value storeOC = arith::AddIOp::create(rewriter, loc, ivOC, storeN);
    Value storeVal = memref::LoadOp::create(rewriter, loc, outputTile,
                                            ValueRange{storeM, storeN});
    memref::StoreOp::create(rewriter, loc, storeVal, output,
                            ValueRange{ivN, storeOH, ivOW, storeOC});

    rewriter.setInsertionPointAfter(storeOutputLoop);

    rewriter.setInsertionPointAfter(loopN);

    rewriter.eraseOp(convOp);

    return success();
  }
};

/// Pattern to lower linalg.conv_2d_nchw_fchw to IME sliding-window operations.

class Conv2DNchwFchwToIMELowering
    : public OpRewritePattern<linalg::Conv2DNchwFchwOp> {
public:
  using OpRewritePattern<linalg::Conv2DNchwFchwOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::Conv2DNchwFchwOp convOp,
                                PatternRewriter &rewriter) const override {
    Location loc = convOp.getLoc();

    Value input = convOp.getInputs()[0];
    Value filter = convOp.getInputs()[1];
    Value output = convOp.getOutputs()[0];

    auto inputType = dyn_cast<MemRefType>(input.getType());
    auto filterType = dyn_cast<MemRefType>(filter.getType());
    auto outputType = dyn_cast<MemRefType>(output.getType());

    if (!inputType || !filterType || !outputType)
      return rewriter.notifyMatchFailure(convOp,
                                         "operands must be memref types");

    Type inputElemType = inputType.getElementType();
    if (!inputElemType.isInteger(8))
      return rewriter.notifyMatchFailure(convOp, "only int8 is supported");

    ArrayRef<int64_t> inputShape = inputType.getShape();
    ArrayRef<int64_t> filterShape = filterType.getShape();
    ArrayRef<int64_t> outputShape = outputType.getShape();

    if (inputShape.size() != 4 || filterShape.size() != 4 ||
        outputShape.size() != 4)
      return rewriter.notifyMatchFailure(convOp,
                                         "only 4D tensors are supported");

    int64_t N = inputShape[0];
    int64_t IC = inputShape[1];
    int64_t OC = filterShape[0];
    int64_t FH = filterShape[2];
    int64_t FW = filterShape[3];
    int64_t OH = outputShape[2];
    int64_t OW = outputShape[3];

    int64_t strideH = 1, strideW = 1;

    if (auto stridesAttr = convOp.getStrides()) {
      auto strides = stridesAttr.getValues<int64_t>();
      strideH = strides[0];
      strideW = strides[1];
    }

    const int64_t TILE_M = 4;
    const int64_t TILE_2M = 8;
    const int64_t TILE_K = 8;
    const int64_t TILE_N = 4;

    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);

    Value boundN = arith::ConstantIndexOp::create(rewriter, loc, N);
    Value boundOC = arith::ConstantIndexOp::create(rewriter, loc, OC);
    Value boundOH = arith::ConstantIndexOp::create(rewriter, loc, OH);
    Value boundOW = arith::ConstantIndexOp::create(rewriter, loc, OW);
    Value boundIC = arith::ConstantIndexOp::create(rewriter, loc, IC);
    Value boundFH = arith::ConstantIndexOp::create(rewriter, loc, FH);
    Value boundFW = arith::ConstantIndexOp::create(rewriter, loc, FW);

    Value stepM = arith::ConstantIndexOp::create(rewriter, loc, TILE_M);
    Value stepK = arith::ConstantIndexOp::create(rewriter, loc, TILE_K);
    Value stepN = arith::ConstantIndexOp::create(rewriter, loc, TILE_N);

    Value strideHVal = arith::ConstantIndexOp::create(rewriter, loc, strideH);
    Value strideWVal = arith::ConstantIndexOp::create(rewriter, loc, strideW);

    auto loopN = scf::ForOp::create(rewriter, loc, c0, boundN, c1);
    rewriter.setInsertionPointToStart(loopN.getBody());
    Value ivN = loopN.getInductionVar();

    auto loopOC = scf::ForOp::create(rewriter, loc, c0, boundOC, stepN);
    rewriter.setInsertionPointToStart(loopOC.getBody());
    Value ivOC = loopOC.getInductionVar();

    auto loopOH = scf::ForOp::create(rewriter, loc, c0, boundOH, stepM);
    rewriter.setInsertionPointToStart(loopOH.getBody());
    Value ivOH = loopOH.getInductionVar();

    auto loopOW = scf::ForOp::create(rewriter, loc, c0, boundOW, c1);
    rewriter.setInsertionPointToStart(loopOW.getBody());
    Value ivOW = loopOW.getInductionVar();

    auto loopIC = scf::ForOp::create(rewriter, loc, c0, boundIC, stepK);
    rewriter.setInsertionPointToStart(loopIC.getBody());
    Value ivIC = loopIC.getInductionVar();

    auto loopFH = scf::ForOp::create(rewriter, loc, c0, boundFH, c1);
    rewriter.setInsertionPointToStart(loopFH.getBody());
    Value ivFH = loopFH.getInductionVar();

    auto loopFW = scf::ForOp::create(rewriter, loc, c0, boundFW, c1);
    rewriter.setInsertionPointToStart(loopFW.getBody());
    Value ivFW = loopFW.getInductionVar();

    Value ihBase = arith::MulIOp::create(rewriter, loc, ivOH, strideHVal);
    ihBase = arith::AddIOp::create(rewriter, loc, ihBase, ivFH);
    Value iw = arith::MulIOp::create(rewriter, loc, ivOW, strideWVal);
    iw = arith::AddIOp::create(rewriter, loc, iw, ivFW);

    auto inputTileType = MemRefType::get({TILE_2M, TILE_K}, inputElemType);
    auto filterTileType = MemRefType::get({TILE_K, TILE_N}, inputElemType);
    auto outputTileType =
        MemRefType::get({TILE_M, TILE_N}, rewriter.getI32Type());

    Value inputTile = memref::AllocaOp::create(rewriter, loc, inputTileType);
    Value filterTile = memref::AllocaOp::create(rewriter, loc, filterTileType);
    Value outputTile = memref::AllocaOp::create(rewriter, loc, outputTileType);

    Value tileMBound = arith::ConstantIndexOp::create(rewriter, loc, TILE_M);
    Value tile2MBound = arith::ConstantIndexOp::create(rewriter, loc, TILE_2M);
    Value tileKBound = arith::ConstantIndexOp::create(rewriter, loc, TILE_K);
    Value tileNBound = arith::ConstantIndexOp::create(rewriter, loc, TILE_N);

    auto fillInputLoop = scf::ForOp::create(rewriter, loc, c0, tile2MBound, c1);
    rewriter.setInsertionPointToStart(fillInputLoop.getBody());
    Value fillM = fillInputLoop.getInductionVar();

    auto fillInputInnerLoop =
        scf::ForOp::create(rewriter, loc, c0, tileKBound, c1);
    rewriter.setInsertionPointToStart(fillInputInnerLoop.getBody());
    Value fillK = fillInputInnerLoop.getInductionVar();

    Value mTimesStride =
        arith::MulIOp::create(rewriter, loc, fillM, strideHVal);
    Value inputIH = arith::AddIOp::create(rewriter, loc, ihBase, mTimesStride);
    Value inputIC = arith::AddIOp::create(rewriter, loc, ivIC, fillK);
    Value inputVal = memref::LoadOp::create(
        rewriter, loc, input, ValueRange{ivN, inputIC, inputIH, iw});
    memref::StoreOp::create(rewriter, loc, inputVal, inputTile,
                            ValueRange{fillM, fillK});

    rewriter.setInsertionPointAfter(fillInputLoop);

    auto fillFilterLoop = scf::ForOp::create(rewriter, loc, c0, tileKBound, c1);
    rewriter.setInsertionPointToStart(fillFilterLoop.getBody());
    Value fillFK = fillFilterLoop.getInductionVar();

    auto fillFilterInnerLoop =
        scf::ForOp::create(rewriter, loc, c0, tileNBound, c1);
    rewriter.setInsertionPointToStart(fillFilterInnerLoop.getBody());
    Value fillFN = fillFilterInnerLoop.getInductionVar();

    Value filterOC = arith::AddIOp::create(rewriter, loc, ivOC, fillFN);
    Value filterIC = arith::AddIOp::create(rewriter, loc, ivIC, fillFK);
    Value filterVal = memref::LoadOp::create(
        rewriter, loc, filter, ValueRange{filterOC, filterIC, ivFH, ivFW});
    memref::StoreOp::create(rewriter, loc, filterVal, filterTile,
                            ValueRange{fillFK, fillFN});

    rewriter.setInsertionPointAfter(fillFilterLoop);

    auto loadOutputLoop = scf::ForOp::create(rewriter, loc, c0, tileMBound, c1);
    rewriter.setInsertionPointToStart(loadOutputLoop.getBody());
    Value loadM = loadOutputLoop.getInductionVar();

    auto loadOutputInnerLoop =
        scf::ForOp::create(rewriter, loc, c0, tileNBound, c1);
    rewriter.setInsertionPointToStart(loadOutputInnerLoop.getBody());
    Value loadN = loadOutputInnerLoop.getInductionVar();

    Value outOC = arith::AddIOp::create(rewriter, loc, ivOC, loadN);
    Value outOH = arith::AddIOp::create(rewriter, loc, ivOH, loadM);
    Value outVal = memref::LoadOp::create(rewriter, loc, output,
                                          ValueRange{ivN, outOC, outOH, ivOW});
    memref::StoreOp::create(rewriter, loc, outVal, outputTile,
                            ValueRange{loadM, loadN});

    rewriter.setInsertionPointAfter(loadOutputLoop);

    if (strideH == 1) {
      Vmadot1Op::create(rewriter, loc, outputTile, inputTile, filterTile);
    } else if (strideH == 2) {
      Vmadot2Op::create(rewriter, loc, outputTile, inputTile, filterTile);
    } else if (strideH == 3) {
      Vmadot3Op::create(rewriter, loc, outputTile, inputTile, filterTile);
    } else {
      Value slide = arith::ConstantIntOp::create(rewriter, loc, 0, 64);
      VmadotnOp::create(rewriter, loc, outputTile, inputTile, filterTile,
                        slide);
    }

    auto storeOutputLoop =
        scf::ForOp::create(rewriter, loc, c0, tileMBound, c1);
    rewriter.setInsertionPointToStart(storeOutputLoop.getBody());
    Value storeM = storeOutputLoop.getInductionVar();

    auto storeOutputInnerLoop =
        scf::ForOp::create(rewriter, loc, c0, tileNBound, c1);
    rewriter.setInsertionPointToStart(storeOutputInnerLoop.getBody());
    Value storeN = storeOutputInnerLoop.getInductionVar();

    Value storeOC = arith::AddIOp::create(rewriter, loc, ivOC, storeN);
    Value storeOH = arith::AddIOp::create(rewriter, loc, ivOH, storeM);
    Value storeVal = memref::LoadOp::create(rewriter, loc, outputTile,
                                            ValueRange{storeM, storeN});
    memref::StoreOp::create(rewriter, loc, storeVal, output,
                            ValueRange{ivN, storeOC, storeOH, ivOW});

    rewriter.setInsertionPointAfter(storeOutputLoop);

    rewriter.setInsertionPointAfter(loopN);

    rewriter.eraseOp(convOp);

    return success();
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Pass Definition
//===----------------------------------------------------------------------===//

namespace {
class LowerLinalgToIMEPass
    : public PassWrapper<LowerLinalgToIMEPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerLinalgToIMEPass)

  StringRef getArgument() const final { return "lower-linalg-to-ime"; }
  StringRef getDescription() const final {
    return "Lower linalg dialect operations to IME dialect operations.";
  }

  LowerLinalgToIMEPass() = default;
  LowerLinalgToIMEPass(const LowerLinalgToIMEPass &other)
      : PassWrapper(other) {}

  Option<std::string> targetCPU{
      *this, "target", llvm::cl::desc("IME target: generic (K1) or k3 (A100)"),
      llvm::cl::init("generic")};
  Option<std::string> matmulShapes{
      *this, "matmul-shapes",
      llvm::cl::desc("Optional comma-separated KxN matmul shapes to lower"),
      llvm::cl::init("")};
  Option<int64_t> packedVectorSize{
      *this, "packed-vector-size",
      llvm::cl::desc("Consume panel-packed decode weights (0 means row-major)"),
      llvm::cl::init(0)};
  Option<bool> parallelTiles{
      *this, "parallel-tiles",
      llvm::cl::desc("Parallelize independent N tiles with private scratch"),
      llvm::cl::init(false)};
  Option<bool> verifyFP16{
      *this, "verify-fp16",
      llvm::cl::desc("Check a nonzero FP16 IME product before model execution"),
      llvm::cl::init(false)};
  Option<bool> a100FP16{
      *this, "a100-fp16",
      llvm::cl::desc(
          "Use A100 8x8x8 FP16 input / FP32 accumulation instructions"),
      llvm::cl::init(false)};

  Option<bool> a100Gemv{
      *this, "a100-gemv",
      llvm::cl::desc("Use register-resident GEMV with offline K8 panels"),
      llvm::cl::init(false)};

  Option<int64_t> gemmPanelWidth{
      *this, "gemm-panel-width",
      llvm::cl::desc("Runtime Prefill packing panel width (only 32 supported)"),
      llvm::cl::init(32)};

  Option<bool> a100Gemm{
      *this, "a100-gemm",
      llvm::cl::desc(
          "Use packed Prefill panels and register-resident 8x32 GEMM"),
      llvm::cl::init(false)};

  Option<bool> a100GemmPreserveSubnormals{
      *this, "a100-gemm-preserve-subnormals",
      llvm::cl::desc("Preserve FP16 subnormal inputs of packed A100 GEMM"),
      llvm::cl::init(false)};

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<IMEDialect>();
    registry.insert<linalg::LinalgDialect>();
    registry.insert<math::MathDialect>();
    registry.insert<scf::SCFDialect>();
    registry.insert<arith::ArithDialect>();
    registry.insert<memref::MemRefDialect>();
    registry.insert<cf::ControlFlowDialect>();
    registry.insert<vector::VectorDialect>();
  }

  void runOnOperation() override;
};
} // namespace

void LowerLinalgToIMEPass::runOnOperation() {
  MLIRContext *context = &getContext();
  ModuleOp module = getOperation();

  RewritePatternSet patterns(context);

  if (targetCPU != "generic" && targetCPU != "k3") {
    module.emitError("unsupported IME target: ") << targetCPU;
    return signalPassFailure();
  }
  bool k3 = targetCPU == "k3";
  if (packedVectorSize < 0) {
    module.emitError("packed-vector-size must be nonnegative");
    return signalPassFailure();
  }
  if (gemmPanelWidth != 32) {
    module.emitError("A100 Prefill packing only supports gemm-panel-width=32");
    return signalPassFailure();
  }
  if ((a100FP16 && !k3) || (a100Gemv && a100Gemm) ||
      ((a100Gemm || a100Gemv) && !a100FP16) || (a100Gemm && packedVectorSize)) {
    module.emitError(
        "A100 FP16 kernels require target=k3 and compatible kernel options");
    return signalPassFailure();
  }
  if (a100GemmPreserveSubnormals && !a100Gemm) {
    module.emitError("a100-gemm-preserve-subnormals requires a100-gemm");
    return signalPassFailure();
  }
  patterns.add<MatmulToIMELowering>(
      context, k3, matmulShapes, packedVectorSize, parallelTiles, verifyFP16,
      a100FP16, a100Gemv, a100Gemm, gemmPanelWidth, a100GemmPreserveSubnormals);
  // Selected packed matmuls must not redirect attention or generic operations.
  if (matmulShapes.empty() && packedVectorSize == 0 && !a100FP16) {
    patterns
        .add<GenericMatmulToIMELowering, BatchMatmulTransposeBToIMELowering>(
            context, k3);
  }
  if (!k3) {
    patterns.add<Conv2DNhwcHwcfToIMELowering>(context);
    patterns.add<Conv2DNchwFchwToIMELowering>(context);
  }

  if (failed(applyPatternsGreedily(module, std::move(patterns)))) {
    signalPassFailure();
  }
}

//===----------------------------------------------------------------------===//
// Pass Registration
//===----------------------------------------------------------------------===//

namespace mlir {
namespace buddy {
void registerLowerLinalgToIMEPass() {
  PassRegistration<LowerLinalgToIMEPass>();
}
} // namespace buddy
} // namespace mlir

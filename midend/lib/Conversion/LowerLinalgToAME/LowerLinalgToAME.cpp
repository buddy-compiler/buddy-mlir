//===- LowerLinalgToAME.cpp - Linalg to ZTT v0.6 AME lowering--------------===//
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

#include "Conversion/LowerLinalgToAME/LowerLinalgToAME.h"
#include "Dialect/AME/AMEDialect.h"
#include "Dialect/AME/AMEOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/RISCVXAME.h"

using namespace mlir;
using namespace ::buddy::ame;

namespace {

static bool isAMEFloat(Type type);
static bool isNarrowFloat(Type type);
static uint64_t floatDescriptor(Type type);
static bool isSupportedFloatScalar(Operation &scalar);

/// Only this tuple has the same wrapping arithmetic as arith.muli/addi without
/// an additional floating-point, widening, packing or saturation contract.
static bool isSupported(linalg::MatmulOp op) {
  auto m = getAffineDimExpr(0, op.getContext());
  auto n = getAffineDimExpr(1, op.getContext());
  auto k = getAffineDimExpr(2, op.getContext());
  SmallVector<AffineMap> maps = {AffineMap::get(3, 0, {m, k}, op.getContext()),
                                 AffineMap::get(3, 0, {k, n}, op.getContext()),
                                 AffineMap::get(3, 0, {m, n}, op.getContext())};
  if (op.getNumResults() || op.getIndexingMapsArray() != maps)
    return false;
  return llvm::all_of(op->getOperandTypes(), [](Type type) {
    auto memref = dyn_cast<MemRefType>(type);
    if (!memref || memref.getRank() != 2 ||
        !memref.getElementType().isSignlessInteger(32))
      return false;
    Attribute space = memref.getMemorySpace();
    auto integerSpace = dyn_cast_if_present<IntegerAttr>(space);
    return !space || (integerSpace && integerSpace.getValue().isZero());
  });
}

static bool isSupportedMatmul(linalg::GenericOp op) {
  if (op.getNumResults() || op.getInputs().size() != 2 ||
      op.getOutputs().size() != 1 ||
      op.getIteratorTypesArray() !=
          SmallVector<utils::IteratorType>{utils::IteratorType::parallel,
                                           utils::IteratorType::parallel,
                                           utils::IteratorType::reduction})
    return false;
  auto m = getAffineDimExpr(0, op.getContext());
  auto n = getAffineDimExpr(1, op.getContext());
  auto k = getAffineDimExpr(2, op.getContext());
  SmallVector<AffineMap> maps = {AffineMap::get(3, 0, {m, k}, op.getContext()),
                                 AffineMap::get(3, 0, {k, n}, op.getContext()),
                                 AffineMap::get(3, 0, {m, n}, op.getContext())};
  if (op.getIndexingMapsArray() != maps ||
      !llvm::all_of(op->getOperandTypes(), [](Type type) {
        auto memref = dyn_cast<MemRefType>(type);
        if (!memref || memref.getRank() != 2 ||
            !memref.getElementType().isSignlessInteger(32))
          return false;
        Attribute space = memref.getMemorySpace();
        auto integerSpace = dyn_cast_if_present<IntegerAttr>(space);
        return !space || (integerSpace && integerSpace.getValue().isZero());
      }))
    return false;
  Block &body = op.getRegion().front();
  if (body.getOperations().size() != 3)
    return false;
  auto mul = dyn_cast<arith::MulIOp>(body.front());
  auto add = dyn_cast<arith::AddIOp>(*std::next(body.begin()));
  auto operandsMatch = [](Operation *operation, Value lhs, Value rhs) {
    return (operation->getOperand(0) == lhs &&
            operation->getOperand(1) == rhs) ||
           (operation->getOperand(0) == rhs && operation->getOperand(1) == lhs);
  };
  return mul && add &&
         operandsMatch(mul, body.getArgument(0), body.getArgument(1)) &&
         operandsMatch(add, mul.getResult(), body.getArgument(2)) &&
         body.getTerminator()->getOperand(0) == add.getResult();
}

// Recognize the default contraction maps and a multiply/add region, allowing
// only the exact input promotions specified by the scalar region.
static bool isFloatingMatmul(linalg::LinalgOp op) {
  if (op->getNumResults() || op.getNumDpsInputs() != 2 ||
      op.getNumDpsInits() != 1 || !op.hasPureBufferSemantics() ||
      op.getIteratorTypesArray() !=
          SmallVector<utils::IteratorType>{utils::IteratorType::parallel,
                                           utils::IteratorType::parallel,
                                           utils::IteratorType::reduction})
    return false;
  auto m = getAffineDimExpr(0, op.getContext());
  auto n = getAffineDimExpr(1, op.getContext());
  auto k = getAffineDimExpr(2, op.getContext());
  SmallVector<AffineMap> maps = {AffineMap::get(3, 0, {m, k}, op.getContext()),
                                 AffineMap::get(3, 0, {k, n}, op.getContext()),
                                 AffineMap::get(3, 0, {m, n}, op.getContext())};
  if (op.getIndexingMapsArray() != maps)
    return false;
  for (Type type : op->getOperandTypes()) {
    auto memref = dyn_cast<MemRefType>(type);
    if (!memref || memref.getRank() != 2 ||
        !isAMEFloat(memref.getElementType()))
      return false;
    Attribute space = memref.getMemorySpace();
    auto integerSpace = dyn_cast_if_present<IntegerAttr>(space);
    if (space && (!integerSpace || !integerSpace.getValue().isZero()))
      return false;
  }
  Block &body = *op.getBlock();
  Type outputType = body.getArgument(2).getType();
  // Each input must have the accumulator type, or be widened exactly once
  // from FP16/BF16 to FP32. Exclude hidden narrowing.
  Value inputs[] = {body.getArgument(0), body.getArgument(1)};
  arith::MulFOp mul;
  arith::AddFOp add;
  for (Operation &scalar : body.without_terminator()) {
    if (!isSupportedFloatScalar(scalar))
      return false;
    if (auto ext = dyn_cast<arith::ExtFOp>(scalar)) {
      if (mul || add)
        return false;
      if (ext.getIn() == inputs[0] && isNarrowFloat(inputs[0].getType()))
        inputs[0] = ext.getResult();
      else if (ext.getIn() == inputs[1] && isNarrowFloat(inputs[1].getType()))
        inputs[1] = ext.getResult();
      else
        return false;
    } else if (auto product = dyn_cast<arith::MulFOp>(scalar)) {
      if (mul || add)
        return false;
      mul = product;
    } else if (auto sum = dyn_cast<arith::AddFOp>(scalar)) {
      if (!mul || add)
        return false;
      add = sum;
    } else {
      return false;
    }
  }
  auto matches = [](Operation *operation, Value lhs, Value rhs) {
    return (operation->getOperand(0) == lhs &&
            operation->getOperand(1) == rhs) ||
           (operation->getOperand(0) == rhs && operation->getOperand(1) == lhs);
  };
  return mul && add && inputs[0].getType() == outputType &&
         inputs[1].getType() == outputType &&
         matches(mul, inputs[0], inputs[1]) &&
         matches(add, mul.getResult(), body.getArgument(2)) &&
         body.getTerminator()->getOperand(0) == add.getResult();
}

/// Stage through contiguous tiles instead of deriving raw addresses from input
/// memrefs. Scalar load/store honor their offsets and arbitrary strided
/// layouts, and padding prevents all matrix memory operations from touching a
/// tail.
class MatmulEmitter {
public:
  MatmulEmitter(IRRewriter &rewriter, linalg::LinalgOp op, unsigned side)
      : b(rewriter), loc(op.getLoc()), a(op->getOperand(0)),
        rhs(op->getOperand(1)), c(op->getOperand(2)), side(side),
        body(*op.getBlock()), element(getElementTypeOrSelf(c)) {}

  void emit() {
    c0 = arith::ConstantIndexOp::create(b, loc, 0);
    c1 = arith::ConstantIndexOp::create(b, loc, 1);
    tileSide = arith::ConstantIndexOp::create(b, loc, side);
    zero = isAMEFloat(element)
               ? Value(arith::ConstantOp::create(b, loc,
                                                 b.getFloatAttr(element, 0.0)))
               : Value(arith::ConstantIntOp::create(b, loc, 0, 32));
    m = memref::DimOp::create(b, loc, a, 0);
    n = memref::DimOp::create(b, loc, rhs, 1);
    k = memref::DimOp::create(b, loc, a, 1);
    Value zero64 = arith::ConstantIntOp::create(b, loc, 0, 64);
    Value one64 = arith::ConstantIntOp::create(b, loc, 1, 64);
    Value owner = AmeAcquireOp::create(b, loc, b.getI64Type(), zero64);
    Value bit = arith::AndIOp::create(b, loc, owner, one64);
    Value owned =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, bit, zero64);
    auto dispatch = scf::IfOp::create(b, loc, owned, true);
    b.setInsertionPointToStart(dispatch.thenBlock());
    emitAME();
    b.setInsertionPointToStart(dispatch.elseBlock());
    emitScalar();
    b.setInsertionPointAfter(dispatch);
  }

private:
  IRRewriter &b;
  Location loc;
  Value a, rhs, c;
  unsigned side;
  Block &body;
  Type element;
  Value c0, c1, tileSide, zero, m, n, k;

  void loop(Value bound, Value step, function_ref<void(Value)> body) {
    auto op = scf::ForOp::create(b, loc, c0, bound, step);
    b.setInsertionPointToStart(op.getBody());
    body(op.getInductionVar());
    b.setInsertionPointAfter(op);
  }

  Value add(Value lhs, Value rhs) {
    return arith::AddIOp::create(b, loc, lhs, rhs);
  }

  Value inBounds(Value row, Value col, Value rows, Value cols) {
    Value r =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, row, rows);
    Value s =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, col, cols);
    return arith::AndIOp::create(b, loc, r, s);
  }

  unsigned squares() { return isNarrowFloat(element) ? 2 : 1; }

  // Lay out two adjacent output-column squares for packed narrow matrices.
  Value slotOffset(unsigned slot) {
    return arith::ConstantIndexOp::create(b, loc, slot * side);
  }

  // Load one in-bounds element and promote exactly to the accumulation type.
  Value loadOrZero(Value source, Value row, Value col, Value valid,
                   Value padding) {
    Type type = padding.getType();
    auto select = scf::IfOp::create(b, loc, TypeRange{type}, valid, true);
    b.setInsertionPointToStart(select.thenBlock());
    Value value = memref::LoadOp::create(b, loc, source, ValueRange{row, col});
    if (value.getType() != type)
      value = arith::ExtFOp::create(b, loc, type, value,
                                    arith::FastMathFlagsAttr{});
    scf::YieldOp::create(b, loc, value);
    b.setInsertionPointToStart(select.elseBlock());
    scf::YieldOp::create(b, loc, padding);
    b.setInsertionPointAfter(select);
    return select.getResult(0);
  }

  void pack(Value source, Value tile, Value rowBase, Value colBase, Value rows,
            Value cols, bool packRows = false) {
    Type type = getElementTypeOrSelf(tile);
    Value padding = type == element ? zero
                                    : Value(arith::ConstantOp::create(
                                          b, loc, b.getFloatAttr(type, 0.0)));
    unsigned pack = isNarrowFloat(type) ? 2 : 1;
    for (unsigned slot = 0; slot < pack; ++slot) {
      Value offset = slotOffset(slot);
      loop(tileSide, c1, [&](Value i) {
        loop(tileSide, c1, [&](Value j) {
          Value row = add(add(rowBase, i), packRows ? offset : c0);
          Value col = add(add(colBase, j), packRows ? c0 : offset);
          Value value = loadOrZero(source, row, col,
                                   inBounds(row, col, rows, cols), padding);
          memref::StoreOp::create(b, loc, value, tile,
                                  ValueRange{add(i, offset), j});
        });
      });
    }
  }

  void unpack(Value tile, Value rowBase, Value colBase) {
    for (unsigned slot = 0; slot < squares(); ++slot) {
      Value offset = slotOffset(slot);
      loop(tileSide, c1, [&](Value i) {
        loop(tileSide, c1, [&](Value j) {
          Value row = add(rowBase, i), col = add(add(colBase, offset), j);
          auto store =
              scf::IfOp::create(b, loc, inBounds(row, col, m, n), false);
          b.setInsertionPointToStart(store.thenBlock());
          Value value = memref::LoadOp::create(b, loc, tile,
                                               ValueRange{add(i, offset), j});
          memref::StoreOp::create(b, loc, value, c, ValueRange{row, col});
          b.setInsertionPointAfter(store);
        });
      });
    }
  }

  Value pointer(Value tile) {
    // These are our own contiguous, zero-offset stack tiles, not input memrefs.
    Value address =
        memref::ExtractAlignedPointerAsIndexOp::create(b, loc, tile);
    Value integer = arith::IndexCastOp::create(b, loc, b.getI64Type(), address);
    return LLVM::IntToPtrOp::create(
        b, loc, LLVM::LLVMPointerType::get(b.getContext()), integer);
  }

  Value configure(Type type, Value descriptor, bool accumulator = false) {
    Value seed = LLVM::UndefOp::create(b, loc, type);
    if (accumulator)
      return AsettypOp::create(b, loc, type, seed, descriptor);
    return MsettypOp::create(b, loc, type, seed, descriptor);
  }

  bool allowsContraction() {
    // The fused instruction rounds once per multiply-add. The source region
    // must explicitly permit contraction at both rounding points.
    for (Operation &scalar : body.without_terminator()) {
      if (auto mul = dyn_cast<arith::MulFOp>(scalar)) {
        if (!arith::bitEnumContainsAll(mul.getFastmath(),
                                       arith::FastMathFlags::contract) ||
            mul.getRoundingmode())
          return false;
      }
      if (auto add = dyn_cast<arith::AddFOp>(scalar)) {
        if (!arith::bitEnumContainsAll(add.getFastmath(),
                                       arith::FastMathFlags::contract) ||
            add.getRoundingmode())
          return false;
      }
    }
    return true;
  }

  // A strict floating-point contraction is a sequence of outer products.
  // Replicate the A column and B row across the output squares. Separate
  // matrix multiply and add instructions preserve both rounding points and
  // the original reduction order.
  Value outerProduct(Value row, Value col, Value kk, Value aTile, Value bTile,
                     Value aPtr, Value bPtr, Type matrix, Value descriptor,
                     Value initial) {
    for (unsigned slot = 0; slot < squares(); ++slot) {
      Value offset = slotOffset(slot);
      loop(tileSide, c1, [&](Value i) {
        loop(tileSide, c1, [&](Value j) {
          Value r = add(row, i), c = add(add(col, offset), j);
          Value validRow =
              arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, r, m);
          Value validCol =
              arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, c, n);
          Value left = loadOrZero(a, r, kk, validRow, zero);
          Value right = loadOrZero(rhs, kk, c, validCol, zero);
          memref::StoreOp::create(b, loc, left, aTile,
                                  ValueRange{add(i, offset), j});
          memref::StoreOp::create(b, loc, right, bTile,
                                  ValueRange{add(i, offset), j});
        });
      });
    }
    Value lhs =
        MlsRmOp::create(b, loc, matrix, configure(matrix, descriptor), aPtr);
    Value right =
        MlsRmOp::create(b, loc, matrix, configure(matrix, descriptor), bPtr);
    Value product = MmulEwOp::create(b, loc, matrix,
                                     configure(matrix, descriptor), lhs, right);
    return MaddEwOp::create(b, loc, matrix, configure(matrix, descriptor),
                            initial, product);
  }

  void emitAME() {
    // Bound stack usage even when the original matmul is nested in a loop.
    Value savedStack = LLVM::StackSaveOp::create(
        b, loc, LLVM::LLVMPointerType::get(b.getContext()));
    auto tileType = MemRefType::get({squares() * side, side}, element);
    Value aTile = memref::AllocaOp::create(b, loc, tileType);
    Value bTile = memref::AllocaOp::create(b, loc, tileType);
    Value cTile = memref::AllocaOp::create(b, loc, tileType);
    Value aPtr = pointer(aTile), bPtr = pointer(bTile), cPtr = pointer(cTile);
    auto matrix = LLVM::LLVMTargetExtType::get(
        b.getContext(), "riscv.ztt.matrix", {element}, {side, side});
    auto accumulator = LLVM::LLVMTargetExtType::get(
        b.getContext(), "riscv.ztt.acc", {element}, {side, side});
    // ZTT v0.6 signed, non-saturating i32 descriptor. Modular arithmetic is
    // bit-identical to i32 arith.muli/addi, including negative values/overflow.
    bool floating = isAMEFloat(element);
    Type lhsElement = getElementTypeOrSelf(a);
    Type rhsElement = getElementTypeOrSelf(rhs);
    // Every finite FP16 product is exactly representable in FP32 (including
    // products of subnormals). Fusing the multiply and add in this case
    // preserves the scalar rounding points. BF16 has a wider exponent range
    // and can underflow or overflow FP32 before addition.
    bool exactProduct =
        element.isF32() && lhsElement.isF16() && rhsElement.isF16();
    bool fused =
        !floating || (element.isF32() && (exactProduct || allowsContraction()));
    bool packedK = fused && element.isF32() && lhsElement == rhsElement &&
                   isNarrowFloat(lhsElement);
    Value descriptor = arith::ConstantIntOp::create(
        b, loc, floating ? floatDescriptor(element) : 0x40000020, 64);
    Type inputMatrix = matrix;
    Value inputDescriptor = descriptor;
    Value fusedATile = aTile, fusedBTile = bTile;
    Value fusedAPtr = aPtr, fusedBPtr = bPtr;
    Value kStep = tileSide;
    if (packedK) {
      auto packedType = MemRefType::get({2 * side, side}, lhsElement);
      fusedATile = memref::AllocaOp::create(b, loc, packedType);
      fusedBTile = memref::AllocaOp::create(b, loc, packedType);
      fusedAPtr = pointer(fusedATile);
      fusedBPtr = pointer(fusedBTile);
      inputMatrix = LLVM::LLVMTargetExtType::get(
          b.getContext(), "riscv.ztt.matrix", {lhsElement}, {side, side});
      inputDescriptor =
          arith::ConstantIntOp::create(b, loc, floatDescriptor(lhsElement), 64);
      kStep = slotOffset(2);
    }
    // A padded floating-point reduction can change a negative zero into a
    // positive zero. Only complete K tiles enter the fused floating path.
    Value fullK = k;
    if (floating) {
      fullK = c0;
      if (fused) {
        Value remainder = arith::RemUIOp::create(b, loc, k, kStep);
        fullK = arith::SubIOp::create(b, loc, k, remainder);
      }
    }
    Value colStep = slotOffset(squares());
    loop(m, tileSide, [&](Value row) {
      loop(n, colStep, [&](Value col) {
        pack(c, cTile, row, col, m, n);
        Value cConfig = configure(matrix, descriptor);
        Value initialC = MlsRmOp::create(b, loc, matrix, cConfig, cPtr);
        Value output = initialC;
        if (fused) {
          Value accConfig = configure(accumulator, descriptor, true);
          Value initial =
              MmovAMOp::create(b, loc, accumulator, accConfig, initialC);
          auto reduction =
              scf::ForOp::create(b, loc, c0, fullK, kStep, ValueRange{initial});
          b.setInsertionPointToStart(reduction.getBody());
          Value kk = reduction.getInductionVar();
          // A's packed squares advance along columns (K); B's advance along
          // rows (K). The instruction accumulates both into one FP32 square.
          pack(a, fusedATile, row, kk, m, k);
          pack(rhs, fusedBTile, kk, col, k, n, packedK);
          Value aConfig = configure(inputMatrix, inputDescriptor);
          Value bConfig = configure(inputMatrix, inputDescriptor);
          Value lhs = MlsRmOp::create(b, loc, inputMatrix, aConfig, fusedAPtr);
          Value right =
              MlsRmOp::create(b, loc, inputMatrix, bConfig, fusedBPtr);
          Value result =
              Mmulacc2dOp::create(b, loc, accumulator,
                                  reduction.getRegionIterArgs()[0], lhs, right);
          scf::YieldOp::create(b, loc, result);
          b.setInsertionPointAfter(reduction);
          output =
              MmovMAOp::create(b, loc, matrix, configure(matrix, descriptor),
                               reduction.getResult(0));
        }
        if (floating) {
          auto reduction =
              scf::ForOp::create(b, loc, fullK, k, c1, ValueRange{output});
          b.setInsertionPointToStart(reduction.getBody());
          Value result = outerProduct(
              row, col, reduction.getInductionVar(), aTile, bTile, aPtr, bPtr,
              matrix, descriptor, reduction.getRegionIterArgs()[0]);
          scf::YieldOp::create(b, loc, result);
          b.setInsertionPointAfter(reduction);
          output = reduction.getResult(0);
        }
        MssRmOp::create(b, loc, output, cPtr);
        unpack(cTile, row, col);
      });
    });
    LLVM::StackRestoreOp::create(b, loc, savedStack);
    AmeReleaseOp::create(b, loc);
  }

  void emitScalar() {
    loop(m, c1, [&](Value i) {
      loop(n, c1, [&](Value j) {
        Value initial = memref::LoadOp::create(b, loc, c, ValueRange{i, j});
        auto reduction =
            scf::ForOp::create(b, loc, c0, k, c1, ValueRange{initial});
        b.setInsertionPointToStart(reduction.getBody());
        Value kk = reduction.getInductionVar();
        Value lhs = memref::LoadOp::create(b, loc, a, ValueRange{i, kk});
        Value right = memref::LoadOp::create(b, loc, rhs, ValueRange{kk, j});
        IRMapping values;
        values.map(body.getArgument(0), lhs);
        values.map(body.getArgument(1), right);
        values.map(body.getArgument(2), reduction.getRegionIterArgs()[0]);
        for (Operation &scalar : body.without_terminator())
          b.clone(scalar, values);
        scf::YieldOp::create(
            b, loc, values.lookup(body.getTerminator()->getOperand(0)));
        b.setInsertionPointAfter(reduction);
        memref::StoreOp::create(b, loc, reduction.getResult(0), c,
                                ValueRange{i, j});
      });
    });
  }
};

static bool isAMEFloat(Type type) {
  return type.isF32() || type.isF16() || type.isBF16();
}

static bool isNarrowFloat(Type type) { return type.isF16() || type.isBF16(); }

// ZTT descriptors select IEEE infinity/subnormal support and RNE rounding.
static uint64_t floatDescriptor(Type type) {
  unsigned exponentBits = type.isF16() ? 5 : 8;
  return (uint64_t(exponentBits) << 26) | (1 << 21) | (1 << 20) | (1 << 8) |
         type.getIntOrFloatBitWidth();
}

static bool isSupportedFloatScalar(Operation &scalar) {
  if (scalar.getNumResults() != 1 ||
      !isAMEFloat(scalar.getResult(0).getType()) ||
      !llvm::all_of(scalar.getOperandTypes(), isAMEFloat))
    return false;
  if (auto rounding = dyn_cast<arith::ArithRoundingModeInterface>(&scalar)) {
    auto mode = rounding.getRoundingModeAttr();
    if (mode && mode.getValue() != arith::RoundingMode::to_nearest_even)
      return false;
  }
  if (isa<arith::ConstantOp, arith::AddFOp, arith::SubFOp, arith::MulFOp,
          arith::MinimumFOp, arith::MaximumFOp>(scalar))
    return true;
  if (auto ext = dyn_cast<arith::ExtFOp>(scalar))
    return isNarrowFloat(ext.getIn().getType()) && ext.getType().isF32();
  if (auto trunc = dyn_cast<arith::TruncFOp>(scalar))
    return trunc.getIn().getType().isF32() && isNarrowFloat(trunc.getType());
  return false;
}

/// A generic is a computation region. Match the iteration space, every
/// indexing map, and every scalar operation before changing it. Projected
/// permutations cover copies, transposes and broadcasts as well as arithmetic
/// regions, without assuming contiguous input/output storage.
static bool isPointwise(linalg::GenericOp op) {
  if (op.getNumResults() || op.getOutputs().size() != 1 ||
      op.getNumLoops() < 1 || op.getNumLoops() > 2 ||
      !op.hasPureBufferSemantics() ||
      !llvm::all_of(op.getIteratorTypesArray(), [](utils::IteratorType type) {
        return type == utils::IteratorType::parallel;
      }))
    return false;
  auto maps = op.getIndexingMapsArray();
  if (!maps.back().isPermutation())
    return false;
  bool floating = isAMEFloat(getElementTypeOrSelf(op.getOutputs().front()));
  auto supportedType = [floating](Type type) {
    return floating ? isAMEFloat(type) : type.isSignlessInteger(32);
  };
  for (auto [type, map] : llvm::zip(op->getOperandTypes(), maps)) {
    // Linalg also permits scalar ins operands, whose indexing maps are empty.
    if (supportedType(type) && map.getNumResults() == 0)
      continue;
    auto memref = dyn_cast<MemRefType>(type);
    if (!memref || !supportedType(memref.getElementType()) ||
        !map.isProjectedPermutation())
      return false;
    Attribute space = memref.getMemorySpace();
    auto integerSpace = dyn_cast_if_present<IntegerAttr>(space);
    if (space && (!integerSpace || !integerSpace.getValue().isZero()))
      return false;
  }
  Block &body = op.getRegion().front();
  for (Operation &scalar : body.without_terminator()) {
    if (floating) {
      if (!isSupportedFloatScalar(scalar))
        return false;
      continue;
    }
    if (isa<arith::ConstantIntOp, arith::ConstantOp>(scalar)) {
      if (!scalar.getResult(0).getType().isSignlessInteger(32))
        return false;
    } else if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::AndIOp,
                    arith::OrIOp, arith::XOrIOp, arith::ShLIOp, arith::ShRSIOp,
                    arith::ShRUIOp, arith::MinSIOp, arith::MaxSIOp,
                    arith::MinUIOp, arith::MaxUIOp>(scalar)) {
      return false;
    }
    if (scalar.getNumResults() != 1 ||
        !scalar.getResult(0).getType().isSignlessInteger(32) ||
        !llvm::all_of(scalar.getOperandTypes(),
                      [](Type type) { return type.isSignlessInteger(32); }))
      return false;
  }
  return llvm::all_of(body.getTerminator()->getOperandTypes(), supportedType);
}

class PointwiseEmitter {
public:
  PointwiseEmitter(IRRewriter &rewriter, linalg::GenericOp op, unsigned side)
      : b(rewriter), op(op), loc(op.getLoc()), side(side),
        output(op.getOutputs().front()) {
    // Express all inputs in output-coordinate order. This also handles a
    // permuted output map, independently of the order of the parallel loops.
    AffineMap inverse = inversePermutation(op.getIndexingMapsArray().back());
    for (AffineMap map : op.getIndexingMapsArray())
      maps.push_back(map.compose(inverse));
  }

  void emit() {
    c0 = arith::ConstantIndexOp::create(b, loc, 0);
    c1 = arith::ConstantIndexOp::create(b, loc, 1);
    tileSide = arith::ConstantIndexOp::create(b, loc, side);
    rows = memref::DimOp::create(b, loc, output, 0);
    cols = op.getNumLoops() == 2
               ? Value(memref::DimOp::create(b, loc, output, 1))
               : c1;
    Value zero64 = arith::ConstantIntOp::create(b, loc, 0, 64);
    Value one64 = arith::ConstantIntOp::create(b, loc, 1, 64);
    Value owner = AmeAcquireOp::create(b, loc, b.getI64Type(), zero64);
    Value bit = arith::AndIOp::create(b, loc, owner, one64);
    Value owned =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, bit, zero64);
    auto dispatch = scf::IfOp::create(b, loc, owned, true);
    b.setInsertionPointToStart(dispatch.thenBlock());
    if (isAMEFloat(getElementTypeOrSelf(output)))
      emitFloatingAME();
    else
      emitAME();
    b.setInsertionPointToStart(dispatch.elseBlock());
    emitScalar();
    b.setInsertionPointAfter(dispatch);
  }

private:
  IRRewriter &b;
  linalg::GenericOp op;
  Location loc;
  unsigned side;
  Value output, c0, c1, tileSide, zero, rows, cols;
  Value signedType, unsignedType;
  Type matrix;
  SmallVector<AffineMap> maps;
  // A logical FP tile contains two squares whenever a 16-bit value is used.
  // Narrow values occupy one packed M register; FP32 values occupy one M
  // register per square. Keep the squares explicit to preserve cast rounding.
  using FloatMatrices = SmallVector<Value, 2>;
  struct FloatTile {
    Value storage;
    Value pointer;
  };
  llvm::DenseMap<Type, FloatTile> floatTiles;
  unsigned floatSquares = 1;

  void loop(Value bound, Value step, function_ref<void(Value)> body) {
    auto loop = scf::ForOp::create(b, loc, c0, bound, step);
    b.setInsertionPointToStart(loop.getBody());
    body(loop.getInductionVar());
    b.setInsertionPointAfter(loop);
  }

  Value add(Value lhs, Value rhs) {
    return arith::AddIOp::create(b, loc, lhs, rhs);
  }

  Value inBounds(Value row, Value col) {
    Value r =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, row, rows);
    Value c =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, col, cols);
    return arith::AndIOp::create(b, loc, r, c);
  }

  SmallVector<Value> indices(AffineMap map, Value row, Value col) {
    SmallVector<Value> result;
    for (AffineExpr expr : map.getResults())
      result.push_back(cast<AffineDimExpr>(expr).getPosition() == 0 ? row
                                                                    : col);
    return result;
  }

  Value configure(Value value, bool isUnsigned = false) {
    return MsettypOp::create(b, loc, matrix, value,
                             isUnsigned ? unsignedType : signedType);
  }

  Value seed(bool isUnsigned = false) {
    return configure(LLVM::UndefOp::create(b, loc, matrix), isUnsigned);
  }

  Value broadcast(Value scalar) {
    Value wide = arith::ExtSIOp::create(b, loc, b.getI64Type(), scalar);
    // The third operand supplies the source type explicitly. No amestype CSR
    // is needed, unlike the arithmetic .ew.x instruction forms.
    return MbcastMXOp::create(b, loc, matrix, seed(), wide, signedType);
  }

  /// Pack one input tile. For a transpose the staging tile is in source order
  /// and mls.cm performs the transpose. A projected single axis is staged only
  /// in row/column zero and then broadcast by the corresponding instruction.
  Value load(Value source, AffineMap map, Value rowBase, Value colBase,
             Value tile, Value ptr) {
    if (source.getType().isSignlessInteger(32))
      return broadcast(source);
    if (map.getNumResults() == 0)
      return broadcast(memref::LoadOp::create(b, loc, source, ValueRange{}));
    bool transpose = map.getNumResults() == 2 &&
                     cast<AffineDimExpr>(map.getResult(0)).getPosition() == 1;
    bool singleAxis = map.getNumResults() == 1;
    bool rowAxis = cast<AffineDimExpr>(map.getResult(0)).getPosition() == 0;
    loop(tileSide, c1, [&](Value i) {
      loop(tileSide, c1, [&](Value j) {
        Value row = add(rowBase, i), col = add(colBase, j);
        Value valid = inBounds(row, col);
        if (singleAxis) {
          // For a one-dimensional output, cols is one and the useful values
          // occupy column zero, exactly as for a column broadcast in 2-D.
          Value first = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                              rowAxis ? j : i, c0);
          valid = arith::AndIOp::create(b, loc, valid, first);
        }
        auto select =
            scf::IfOp::create(b, loc, TypeRange{b.getI32Type()}, valid, true);
        b.setInsertionPointToStart(select.thenBlock());
        Value value =
            memref::LoadOp::create(b, loc, source, indices(map, row, col));
        scf::YieldOp::create(b, loc, value);
        b.setInsertionPointToStart(select.elseBlock());
        scf::YieldOp::create(b, loc, zero);
        b.setInsertionPointAfter(select);
        memref::StoreOp::create(b, loc, select.getResult(0), tile,
                                transpose ? ValueRange{j, i}
                                          : ValueRange{i, j});
      });
    });
    Value result = transpose
                       ? Value(MlsCmOp::create(b, loc, matrix, seed(), ptr))
                       : Value(MlsRmOp::create(b, loc, matrix, seed(), ptr));
    if (singleAxis) {
      Value index = arith::ConstantIntOp::create(b, loc, 0, 64);
      result = rowAxis ? Value(McolbcastEwXOp::create(b, loc, matrix, seed(),
                                                      index, result))
                       : Value(MrowbcastEwXOp::create(b, loc, matrix, seed(),
                                                      index, result));
    }
    return result;
  }

  Value arithmetic(Operation &scalar, Value lhs, Value rhs) {
    bool isUnsigned = isa<arith::MinUIOp, arith::MaxUIOp>(scalar);
    if (isUnsigned) {
      // msettyp clears data. Convert into fresh non-saturating destinations:
      // same-width modular conversion preserves every i32 bit, even when
      // signedness changes. Restore signedness for subsequent region ops.
      lhs = MconvEwOp::create(b, loc, matrix, seed(true), lhs);
      rhs = MconvEwOp::create(b, loc, matrix, seed(true), rhs);
    }
    Value dest = seed(isUnsigned), result;
#define AME_BINARY(SCALAR, MATRIX)                                             \
  if (isa<arith::SCALAR>(scalar))                                              \
  result = MATRIX::create(b, loc, matrix, dest, lhs, rhs)
    AME_BINARY(AddIOp, MaddEwOp);
    // ZTT subtraction is ms2 - ms1, whereas arith.subi is lhs - rhs.
    if (isa<arith::SubIOp>(scalar))
      result = MsubEwOp::create(b, loc, matrix, dest, rhs, lhs);
    AME_BINARY(MulIOp, MmulEwOp);
    AME_BINARY(AndIOp, MandEwOp);
    AME_BINARY(OrIOp, MorEwOp);
    AME_BINARY(XOrIOp, MxorEwOp);
    AME_BINARY(ShLIOp, MsllEwOp);
    AME_BINARY(ShRSIOp, MsraEwOp);
    AME_BINARY(ShRUIOp, MsrlEwOp);
    AME_BINARY(MinSIOp, MminEwOp);
    AME_BINARY(MaxSIOp, MmaxEwOp);
    AME_BINARY(MinUIOp, MminEwOp);
    AME_BINARY(MaxUIOp, MmaxEwOp);
#undef AME_BINARY
    return isUnsigned ? Value(MconvEwOp::create(b, loc, matrix, seed(), result))
                      : result;
  }

  Type floatMatrix(Type element) {
    return LLVM::LLVMTargetExtType::get(b.getContext(), "riscv.ztt.matrix",
                                        {element}, {side, side});
  }

  Value floatSeed(Type element) {
    Type type = floatMatrix(element);
    Value descriptor =
        arith::ConstantIntOp::create(b, loc, floatDescriptor(element), 64);
    return MsettypOp::create(b, loc, type, LLVM::UndefOp::create(b, loc, type),
                             descriptor);
  }

  unsigned packFactor(Type element) { return isNarrowFloat(element) ? 2 : 1; }

  Value squareOffset(unsigned square) {
    return arith::ConstantIndexOp::create(b, loc, square * side);
  }

  // Lay out packed squares consecutively in memory. For a rank-one generic,
  // advance the row coordinate instead, since only column zero is useful.
  std::pair<Value, Value> floatCoordinates(Value rowBase, Value colBase,
                                           Value i, Value j, unsigned square) {
    Value row = add(rowBase, i), col = add(colBase, j);
    if (square) {
      if (op.getNumLoops() == 1)
        row = add(row, squareOffset(square));
      else
        col = add(col, squareOffset(square));
    }
    return {row, col};
  }

  void allocateFloatTile(Type element) {
    if (floatTiles.contains(element))
      return;
    unsigned pack = packFactor(element);
    Value storage = memref::AllocaOp::create(
        b, loc, MemRefType::get({pack * side, side}, element));
    Value address =
        memref::ExtractAlignedPointerAsIndexOp::create(b, loc, storage);
    Value integer = arith::IndexCastOp::create(b, loc, b.getI64Type(), address);
    Value pointer = LLVM::IntToPtrOp::create(
        b, loc, LLVM::LLVMPointerType::get(b.getContext()), integer);
    floatTiles.insert({element, {storage, pointer}});
    floatSquares = std::max(floatSquares, pack);
  }

  FloatMatrices loadFloating(Value source, AffineMap map, Value rowBase,
                             Value colBase) {
    Type element = getElementTypeOrSelf(source);
    FloatTile tile = floatTiles.lookup(element);
    unsigned pack = packFactor(element);
    Value padding =
        arith::ConstantOp::create(b, loc, b.getFloatAttr(element, 0.0));
    FloatMatrices matrices;
    for (unsigned base = 0; base < floatSquares; base += pack) {
      for (unsigned slot = 0; slot < pack; ++slot) {
        loop(tileSide, c1, [&](Value i) {
          loop(tileSide, c1, [&](Value j) {
            auto [row, col] =
                floatCoordinates(rowBase, colBase, i, j, base + slot);
            auto select = scf::IfOp::create(b, loc, TypeRange{element},
                                            inBounds(row, col), true);
            b.setInsertionPointToStart(select.thenBlock());
            Value value = source;
            if (isa<MemRefType>(source.getType()))
              value = memref::LoadOp::create(b, loc, source,
                                             indices(map, row, col));
            scf::YieldOp::create(b, loc, value);
            b.setInsertionPointToStart(select.elseBlock());
            scf::YieldOp::create(b, loc, padding);
            b.setInsertionPointAfter(select);
            memref::StoreOp::create(b, loc, select.getResult(0), tile.storage,
                                    ValueRange{add(i, squareOffset(slot)), j});
          });
        });
      }
      matrices.push_back(MlsRmOp::create(b, loc, floatMatrix(element),
                                         floatSeed(element), tile.pointer));
    }
    return matrices;
  }

  FloatMatrices floatingArithmetic(Operation &scalar, ArrayRef<Value> lhs,
                                   ArrayRef<Value> rhs) {
    Type element = scalar.getResult(0).getType();
    Type type = floatMatrix(element);
    FloatMatrices result;
    if (isa<arith::ExtFOp>(scalar)) {
      // Each half of the packed source becomes a separate FP32 square.
      for (unsigned slot = 0; slot < 2; ++slot) {
        Value index = arith::ConstantIntOp::create(b, loc, slot, 64);
        result.push_back(MunpackEwXOp::create(b, loc, type, floatSeed(element),
                                              index, lhs.front()));
      }
      return result;
    }
    if (isa<arith::TruncFOp>(scalar)) {
      // Packing updates one slot and preserves the other. Round only here,
      // after performing the original FP32 computation.
      Value packed = floatSeed(element);
      for (unsigned slot = 0; slot < 2; ++slot) {
        Value index = arith::ConstantIntOp::create(b, loc, slot, 64);
        packed = MpackEwXOp::create(b, loc, type, packed, index, lhs[slot]);
      }
      return {packed};
    }
    for (auto [left, right] : llvm::zip(lhs, rhs)) {
      Value dest = floatSeed(element);
      if (isa<arith::AddFOp>(scalar))
        result.push_back(MaddEwOp::create(b, loc, type, dest, left, right));
      else if (isa<arith::SubFOp>(scalar))
        result.push_back(MsubEwOp::create(b, loc, type, dest, right, left));
      else if (isa<arith::MulFOp>(scalar))
        result.push_back(MmulEwOp::create(b, loc, type, dest, left, right));
      else if (isa<arith::MinimumFOp>(scalar))
        result.push_back(MminEwOp::create(b, loc, type, dest, left, right));
      else
        result.push_back(MmaxEwOp::create(b, loc, type, dest, left, right));
    }
    return result;
  }

  void storeFloating(FloatMatrices matrices, Value rowBase, Value colBase) {
    Type element = getElementTypeOrSelf(output);
    FloatTile tile = floatTiles.lookup(element);
    unsigned pack = packFactor(element);
    for (auto [base, matrix] : llvm::enumerate(matrices)) {
      MssRmOp::create(b, loc, matrix, tile.pointer);
      for (unsigned slot = 0; slot < pack; ++slot) {
        loop(tileSide, c1, [&](Value i) {
          loop(tileSide, c1, [&](Value j) {
            auto [row, col] =
                floatCoordinates(rowBase, colBase, i, j, base * pack + slot);
            auto store = scf::IfOp::create(b, loc, inBounds(row, col), false);
            b.setInsertionPointToStart(store.thenBlock());
            Value value = memref::LoadOp::create(
                b, loc, tile.storage,
                ValueRange{add(i, squareOffset(slot)), j});
            memref::StoreOp::create(b, loc, value, output,
                                    indices(maps.back(), row, col));
            b.setInsertionPointAfter(store);
          });
        });
      }
    }
  }

  void emitFloatingAME() {
    Value saved = LLVM::StackSaveOp::create(
        b, loc, LLVM::LLVMPointerType::get(b.getContext()));
    Block &body = op.getRegion().front();
    for (BlockArgument arg : body.getArguments())
      if (!arg.use_empty())
        allocateFloatTile(arg.getType());
    for (Operation &scalar : body) {
      for (Type type : scalar.getOperandTypes())
        allocateFloatTile(type);
      for (Type type : scalar.getResultTypes())
        allocateFloatTile(type);
    }
    allocateFloatTile(getElementTypeOrSelf(output));
    Value wideStep = squareOffset(floatSquares);
    bool rankOne = op.getNumLoops() == 1;
    loop(rows, rankOne ? wideStep : tileSide, [&](Value rowBase) {
      loop(cols, rankOne ? tileSide : wideStep, [&](Value colBase) {
        llvm::DenseMap<Value, FloatMatrices> values;
        for (auto [index, arg] : llvm::enumerate(body.getArguments()))
          if (!arg.use_empty())
            values.try_emplace(arg,
                               loadFloating(op->getOperand(index), maps[index],
                                            rowBase, colBase));
        auto get = [&](Value value) -> FloatMatrices {
          auto it = values.find(value);
          if (it != values.end())
            return it->second;
          // Stage captured scalars with their original floating-point bits.
          FloatMatrices loaded = loadFloating(value, {}, rowBase, colBase);
          values.try_emplace(value, loaded);
          return loaded;
        };
        for (Operation &scalar : body.without_terminator()) {
          FloatMatrices result;
          if (isa<arith::ConstantOp>(scalar)) {
            Operation *constant = b.clone(scalar);
            result = loadFloating(constant->getResult(0), {}, rowBase, colBase);
          } else {
            auto lhs = get(scalar.getOperand(0));
            FloatMatrices rhs;
            if (scalar.getNumOperands() == 2)
              rhs = get(scalar.getOperand(1));
            result = floatingArithmetic(scalar, lhs, rhs);
          }
          values.try_emplace(scalar.getResult(0), result);
        }
        storeFloating(get(body.getTerminator()->getOperand(0)), rowBase,
                      colBase);
      });
    });
    LLVM::StackRestoreOp::create(b, loc, saved);
    AmeReleaseOp::create(b, loc);
  }

  void emitAME() {
    zero = arith::ConstantIntOp::create(b, loc, 0, 32);
    matrix = LLVM::LLVMTargetExtType::get(b.getContext(), "riscv.ztt.matrix",
                                          {b.getI32Type()}, {side, side});
    signedType = arith::ConstantIntOp::create(b, loc, 0x40000020, 64);
    unsignedType = arith::ConstantIntOp::create(b, loc, 0x20, 64);
    Value saved = LLVM::StackSaveOp::create(
        b, loc, LLVM::LLVMPointerType::get(b.getContext()));
    Value tile = memref::AllocaOp::create(
        b, loc, MemRefType::get({side, side}, b.getI32Type()));
    Value address =
        memref::ExtractAlignedPointerAsIndexOp::create(b, loc, tile);
    Value integer = arith::IndexCastOp::create(b, loc, b.getI64Type(), address);
    Value ptr = LLVM::IntToPtrOp::create(
        b, loc, LLVM::LLVMPointerType::get(b.getContext()), integer);
    loop(rows, tileSide, [&](Value rowBase) {
      loop(cols, tileSide, [&](Value colBase) {
        IRMapping values;
        Block &body = op.getRegion().front();
        for (auto [index, arg] : llvm::enumerate(body.getArguments())) {
          // outs often refers to uninitialized storage. Only read it if the
          // computation actually uses the corresponding region argument.
          if (!arg.use_empty())
            values.map(arg, load(op->getOperand(index), maps[index], rowBase,
                                 colBase, tile, ptr));
        }
        auto get = [&](Value value) {
          if (Value mapped = values.lookupOrNull(value))
            return mapped;
          Value mapped = broadcast(value); // An external scalar capture.
          values.map(value, mapped);
          return mapped;
        };
        for (Operation &scalar : body.without_terminator()) {
          Value result;
          if (isa<arith::ConstantOp>(scalar)) {
            Operation *constant = b.clone(scalar);
            result = broadcast(constant->getResult(0));
          } else {
            result = arithmetic(scalar, get(scalar.getOperand(0)),
                                get(scalar.getOperand(1)));
          }
          values.map(scalar.getResult(0), result);
        }
        Value result = get(body.getTerminator()->getOperand(0));
        MssRmOp::create(b, loc, result, ptr);
        loop(tileSide, c1, [&](Value i) {
          loop(tileSide, c1, [&](Value j) {
            Value row = add(rowBase, i), col = add(colBase, j);
            auto store = scf::IfOp::create(b, loc, inBounds(row, col), false);
            b.setInsertionPointToStart(store.thenBlock());
            Value value =
                memref::LoadOp::create(b, loc, tile, ValueRange{i, j});
            memref::StoreOp::create(b, loc, value, output,
                                    indices(maps.back(), row, col));
            b.setInsertionPointAfter(store);
          });
        });
      });
    });
    LLVM::StackRestoreOp::create(b, loc, saved);
    AmeReleaseOp::create(b, loc);
  }

  void emitScalar() {
    loop(rows, c1, [&](Value row) {
      loop(cols, c1, [&](Value col) {
        IRMapping values;
        Block &body = op.getRegion().front();
        for (auto [index, arg] : llvm::enumerate(body.getArguments()))
          if (!arg.use_empty()) {
            Value source = op->getOperand(index);
            values.map(
                arg, isa<MemRefType>(source.getType())
                         ? Value(memref::LoadOp::create(
                               b, loc, source, indices(maps[index], row, col)))
                         : source);
          }
        for (Operation &scalar : body.without_terminator())
          b.clone(scalar, values);
        Value result =
            values.lookupOrDefault(body.getTerminator()->getOperand(0));
        memref::StoreOp::create(b, loc, result, output,
                                indices(maps.back(), row, col));
      });
    });
  }
};

/// Match a single FP32 rank-2 reduction into a rank-1 buffer. Sum reductions
/// are tiled and regrouped, so they require explicit reassociation and signed
/// zero relaxation. IEEE minimum/maximum retain NaNs and order signed zeros.
static bool isFloatingReduction(linalg::GenericOp op) {
  if (!op.hasPureBufferSemantics() || op.getNumResults() ||
      op.getNumLoops() != 2 || op.getInputs().size() != 1 ||
      op.getOutputs().size() != 1)
    return false;
  auto iterators = op.getIteratorTypesArray();
  unsigned parallel =
      iterators.front() == utils::IteratorType::parallel ? 0 : 1;
  if (iterators[parallel] != utils::IteratorType::parallel ||
      iterators[1 - parallel] != utils::IteratorType::reduction)
    return false;
  for (auto [index, operand] : llvm::enumerate(op->getOperands())) {
    auto type = dyn_cast<MemRefType>(operand.getType());
    if (!type || type.getRank() != (index == 0 ? 2 : 1) ||
        !type.getElementType().isF32())
      return false;
    Attribute space = type.getMemorySpace();
    auto integerSpace = dyn_cast_if_present<IntegerAttr>(space);
    if (space && (!integerSpace || !integerSpace.getValue().isZero()))
      return false;
  }
  auto maps = op.getIndexingMapsArray();
  if (!maps.front().isPermutation() || maps.back().getNumResults() != 1 ||
      maps.back().getResult(0) != getAffineDimExpr(parallel, op.getContext()))
    return false;
  Block &body = op.getRegion().front();
  if (body.getOperations().size() != 2)
    return false;
  Operation &combiner = body.front();
  if (auto add = dyn_cast<arith::AddFOp>(combiner)) {
    using Flags = arith::FastMathFlags;
    if (!arith::bitEnumContainsAll(add.getFastmath(),
                                   Flags::reassoc | Flags::nsz) ||
        add.getRoundingmode().value_or(arith::RoundingMode::to_nearest_even) !=
            arith::RoundingMode::to_nearest_even)
      return false;
  } else if (!isa<arith::MinimumFOp, arith::MaximumFOp>(combiner)) {
    return false;
  }
  Value x = body.getArgument(0), acc = body.getArgument(1);
  return ((combiner.getOperand(0) == x && combiner.getOperand(1) == acc) ||
          (combiner.getOperand(0) == acc && combiner.getOperand(1) == x)) &&
         body.getTerminator()->getOperand(0) == combiner.getResult(0);
}

class FloatingReductionEmitter {
public:
  FloatingReductionEmitter(IRRewriter &rewriter, linalg::GenericOp op,
                           unsigned side)
      : b(rewriter), loc(op.getLoc()), side(side),
        input(op.getInputs().front()), output(op.getOutputs().front()),
        body(op.getRegion().front()) {
    auto maps = op.getIndexingMapsArray();
    // The instruction suffix describes the axis in physical matrix order,
    // rather than the order of the Linalg iteration dimensions.
    reduceColumns = maps.front().getResult(0) == maps.back().getResult(0);
  }

  void emit() {
    c0 = arith::ConstantIndexOp::create(b, loc, 0);
    c1 = arith::ConstantIndexOp::create(b, loc, 1);
    tileSide = arith::ConstantIndexOp::create(b, loc, side);
    extent = memref::DimOp::create(b, loc, output, 0);
    reductionExtent =
        memref::DimOp::create(b, loc, input, reduceColumns ? 1 : 0);
    Value zero64 = arith::ConstantIntOp::create(b, loc, 0, 64);
    Value one64 = arith::ConstantIntOp::create(b, loc, 1, 64);
    Value owner = AmeAcquireOp::create(b, loc, b.getI64Type(), zero64);
    Value bit = arith::AndIOp::create(b, loc, owner, one64);
    Value owned =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, bit, zero64);
    auto dispatch = scf::IfOp::create(b, loc, owned, true);
    b.setInsertionPointToStart(dispatch.thenBlock());
    emitAME();
    b.setInsertionPointToStart(dispatch.elseBlock());
    emitScalar();
    b.setInsertionPointAfter(dispatch);
  }

private:
  IRRewriter &b;
  Location loc;
  unsigned side;
  Value input, output;
  Block &body;
  bool reduceColumns;
  Value c0, c1, tileSide, extent, reductionExtent, descriptor;
  Type matrix;

  void loop(Value bound, Value step, function_ref<void(Value)> callback) {
    auto op = scf::ForOp::create(b, loc, c0, bound, step);
    b.setInsertionPointToStart(op.getBody());
    callback(op.getInductionVar());
    b.setInsertionPointAfter(op);
  }

  Value add(Value lhs, Value rhs) {
    return arith::AddIOp::create(b, loc, lhs, rhs);
  }

  Value inBounds(Value index, Value bound) {
    return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, index,
                                 bound);
  }

  Value loadInput(Value parallelIndex, Value reductionIndex) {
    return memref::LoadOp::create(
        b, loc, input,
        reduceColumns ? ValueRange{parallelIndex, reductionIndex}
                      : ValueRange{reductionIndex, parallelIndex});
  }

  void accumulate(Value index, Value partial) {
    Value initial = memref::LoadOp::create(b, loc, output, ValueRange{index});
    IRMapping values;
    values.map(body.getArgument(0), partial);
    values.map(body.getArgument(1), initial);
    Value result = b.clone(body.front(), values)->getResult(0);
    memref::StoreOp::create(b, loc, result, output, ValueRange{index});
  }

  Value seed() {
    return MsettypOp::create(b, loc, matrix,
                             LLVM::UndefOp::create(b, loc, matrix), descriptor);
  }

  Value reduce(Value source) {
    Value dest = seed();
    if (isa<arith::MinimumFOp>(body.front()))
      return reduceColumns
                 ? Value(MreduceminRowOp::create(b, loc, matrix, dest, source))
                 : Value(MreduceminColOp::create(b, loc, matrix, dest, source));
    if (isa<arith::MaximumFOp>(body.front()))
      return reduceColumns
                 ? Value(MreducemaxRowOp::create(b, loc, matrix, dest, source))
                 : Value(MreducemaxColOp::create(b, loc, matrix, dest, source));
    return reduceColumns
               ? Value(MreduceaddRowOp::create(b, loc, matrix, dest, source))
               : Value(MreduceaddColOp::create(b, loc, matrix, dest, source));
  }

  void emitAME() {
    FloatType f32 = b.getF32Type();
    auto ptrType = LLVM::LLVMPointerType::get(b.getContext());
    Value saved = LLVM::StackSaveOp::create(b, loc, ptrType);
    Value tile =
        memref::AllocaOp::create(b, loc, MemRefType::get({side, side}, f32));
    Value address =
        memref::ExtractAlignedPointerAsIndexOp::create(b, loc, tile);
    Value integer = arith::IndexCastOp::create(b, loc, b.getI64Type(), address);
    Value ptr = LLVM::IntToPtrOp::create(b, loc, ptrType, integer);
    matrix = LLVM::LLVMTargetExtType::get(b.getContext(), "riscv.ztt.matrix",
                                          {f32}, {side, side});
    // IEEE binary32, round-to-nearest-even, infinities and subnormals enabled.
    descriptor = arith::ConstantIntOp::create(b, loc, floatDescriptor(f32), 64);
    APFloat padding(0.0f);
    if (isa<arith::MinimumFOp>(body.front()))
      padding = APFloat::getInf(APFloat::IEEEsingle());
    else if (isa<arith::MaximumFOp>(body.front()))
      padding = APFloat::getInf(APFloat::IEEEsingle(), true);
    Value identity = arith::ConstantFloatOp::create(b, loc, f32, padding);
    loop(extent, tileSide, [&](Value base) {
      loop(reductionExtent, tileSide, [&](Value kBase) {
        loop(tileSide, c1, [&](Value i) {
          loop(tileSide, c1, [&](Value j) {
            Value index = add(base, reduceColumns ? i : j);
            Value k = add(kBase, reduceColumns ? j : i);
            Value valid = arith::AndIOp::create(b, loc, inBounds(index, extent),
                                                inBounds(k, reductionExtent));
            auto select =
                scf::IfOp::create(b, loc, TypeRange{f32}, valid, true);
            b.setInsertionPointToStart(select.thenBlock());
            scf::YieldOp::create(b, loc, loadInput(index, k));
            b.setInsertionPointToStart(select.elseBlock());
            scf::YieldOp::create(b, loc, identity);
            b.setInsertionPointAfter(select);
            memref::StoreOp::create(b, loc, select.getResult(0), tile,
                                    ValueRange{i, j});
          });
        });
        Value source = MlsRmOp::create(b, loc, matrix, seed(), ptr);
        MssRmOp::create(b, loc, reduce(source), ptr);
        // The reduction instruction broadcasts each partial result along the
        // reduced axis. Read one lane and combine with the original output.
        loop(tileSide, c1, [&](Value i) {
          Value index = add(base, i);
          auto store =
              scf::IfOp::create(b, loc, inBounds(index, extent), false);
          b.setInsertionPointToStart(store.thenBlock());
          Value partial = memref::LoadOp::create(
              b, loc, tile,
              reduceColumns ? ValueRange{i, c0} : ValueRange{c0, i});
          accumulate(index, partial);
          b.setInsertionPointAfter(store);
        });
      });
    });
    LLVM::StackRestoreOp::create(b, loc, saved);
    AmeReleaseOp::create(b, loc);
  }

  void emitScalar() {
    loop(extent, c1, [&](Value index) {
      loop(reductionExtent, c1,
           [&](Value k) { accumulate(index, loadInput(index, k)); });
    });
  }
};

class LowerLinalgToAMEPass
    : public PassWrapper<LowerLinalgToAMEPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerLinalgToAMEPass)
  LowerLinalgToAMEPass() = default;
  LowerLinalgToAMEPass(const LowerLinalgToAMEPass &other)
      : PassWrapper(other) {}

  StringRef getArgument() const final { return "lower-linalg-to-ame"; }
  StringRef getDescription() const final {
    return "Lower bufferized integer/floating-point Linalg matmul and generic "
           "regions to ZTT v0.6 AME";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<AMEDialect, arith::ArithDialect, func::FuncDialect,
                    LLVM::LLVMDialect, linalg::LinalgDialect,
                    memref::MemRefDialect, scf::SCFDialect>();
  }

  void runOnOperation() override {
    if (target != "generic" && target != "gem5") {
      getOperation().emitError("unsupported AME target: ")
          << target << "; expected generic or gem5";
      return signalPassFailure();
    }
    unsigned side = llvm::RISCV::getXAMEProfile(target == "gem5").TileSide;
    SmallVector<linalg::MatmulOp> matmuls;
    getOperation().walk([&](linalg::MatmulOp op) {
      if (isSupported(op) || isFloatingMatmul(op))
        matmuls.push_back(op);
    });
    IRRewriter rewriter(&getContext());
    for (linalg::MatmulOp op : matmuls) {
      rewriter.setInsertionPoint(op);
      MatmulEmitter(rewriter, op, side).emit();
      rewriter.eraseOp(op);
    }
    SmallVector<linalg::GenericOp> generics;
    getOperation().walk([&](linalg::GenericOp op) {
      if (isSupportedMatmul(op) || isFloatingMatmul(op) || isPointwise(op) ||
          isFloatingReduction(op))
        generics.push_back(op);
    });
    for (linalg::GenericOp op : generics) {
      rewriter.setInsertionPoint(op);
      if (isSupportedMatmul(op) || isFloatingMatmul(op))
        MatmulEmitter(rewriter, op, side).emit();
      else if (isFloatingReduction(op))
        FloatingReductionEmitter(rewriter, op, side).emit();
      else
        PointwiseEmitter(rewriter, op, side).emit();
      rewriter.eraseOp(op);
    }
  }

private:
  Option<std::string> target{
      *this, "target",
      llvm::cl::desc("XAME profile: generic (8x8) or gem5 (4x4)"),
      llvm::cl::init("generic")};
};

} // namespace

std::unique_ptr<Pass> mlir::buddy::createLowerLinalgToAMEPass() {
  return std::make_unique<LowerLinalgToAMEPass>();
}

void mlir::buddy::registerLowerLinalgToAMEPass() {
  PassRegistration<LowerLinalgToAMEPass>();
}

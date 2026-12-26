//===- LowerLinalgToBDLAME.cpp - Linalg to BDLAME lowering ----------------===//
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

#include "Conversion/LowerLinalgToBDLAME/LowerLinalgToBDLAME.h"
#include "Dialect/BDLAME/BDLAMEOps.h"
#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

#include <cstdint>

using namespace mlir;
using namespace ::buddy::bdlame;

namespace {

// BDL-v1-mini has 16 rows per register, 32-byte M rows and 64-byte Acc rows.
constexpr int64_t tileM = 16;
constexpr int64_t tileN = 16;
constexpr int64_t inputStride = 32;
constexpr int64_t outputStride = 64;
constexpr unsigned numDescriptors = 8;
constexpr uint32_t mba = 1u << 19;

struct MatrixFormat {
  uint32_t input;
  uint32_t accumulator;
};

static bool matchesPair(Operation *op, Value lhs, Value rhs) {
  return (op->getOperand(0) == lhs && op->getOperand(1) == rhs) ||
         (op->getOperand(0) == rhs && op->getOperand(1) == lhs);
}

/// Match the exact scalar multiply-add, including casts to the accumulator.
/// FP16 and FP8 products are exactly representable in FP32. BF16 products
/// can overflow or underflow FP32 before addition, so they need permission
/// to contract the multiply and add (or an explicit FMA).
static FailureOr<MatrixFormat>
getMatrixFormat(Block &body, bool allowFPContract, bool allowFPReassoc) {
  if (body.getNumArguments() != 3)
    return failure();
  Value a = body.getArgument(0), b = body.getArgument(1);
  Value c = body.getArgument(2);
  Type input = a.getType(), output = c.getType();
  if (input != b.getType())
    return failure();

  auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
  if (!yield || yield.getNumOperands() != 1)
    return failure();
  Operation *sum = yield.getOperand(0).getDefiningOp();
  if (!sum || sum->getBlock() != &body)
    return failure();

  Value lhs, rhs;
  bool isSigned = false;
  uint32_t inputBits = 0, outputBits = 0;
  if (output.isSignlessInteger(32) &&
      (input.isSignlessInteger(8) || input.isSignlessInteger(16))) {
    auto add = dyn_cast<arith::AddIOp>(sum);
    if (!add || body.getOperations().size() != 5 ||
        add.getOverflowFlags() != arith::IntegerOverflowFlags::none)
      return failure();
    Value product = add.getLhs() == c ? add.getRhs() : add.getLhs();
    auto mul = product.getDefiningOp<arith::MulIOp>();
    if (!mul || !matchesPair(add, product, c) ||
        mul.getOverflowFlags() != arith::IntegerOverflowFlags::none)
      return failure();
    lhs = mul.getLhs();
    rhs = mul.getRhs();
    if (auto ext = lhs.getDefiningOp<arith::ExtSIOp>()) {
      auto other = rhs.getDefiningOp<arith::ExtSIOp>();
      if (!other)
        return failure();
      lhs = ext.getIn();
      rhs = other.getIn();
      isSigned = true;
    } else {
      auto unsignedExt = lhs.getDefiningOp<arith::ExtUIOp>();
      auto other = rhs.getDefiningOp<arith::ExtUIOp>();
      if (!unsignedExt || !other)
        return failure();
      lhs = unsignedExt.getIn();
      rhs = other.getIn();
    }
    inputBits = input.getIntOrFloatBitWidth();
    outputBits = 32;
    if (isSigned) {
      inputBits |= 1u << 30;
      outputBits |= 1u << 30;
    }
  } else if (output.isF32()) {
    using arith::FastMathFlags;
    // Ztt v0.7 standard floating-point descriptors, round to nearest even.
    if (input.isF16())
      inputBits = 0x14300110;
    else if (input.isBF16())
      inputBits = 0x20300110;
    else if (isa<Float8E4M3FNType>(input))
      inputBits = 0x10100108;
    else if (isa<Float8E5M2Type>(input))
      inputBits = 0x14300108;
    else
      return failure();
    outputBits = 0x20300120;

    if (auto fma = dyn_cast<math::FmaOp>(sum)) {
      if (body.getOperations().size() != 4 || fma.getC() != c ||
          fma.getRoundingmode() ||
          (!allowFPReassoc && !arith::bitEnumContainsAll(
                                  fma.getFastmath(), FastMathFlags::reassoc)))
        return failure();
      lhs = fma.getA();
      rhs = fma.getB();
    } else {
      auto add = dyn_cast<arith::AddFOp>(sum);
      if (!add || body.getOperations().size() != 5)
        return failure();
      Value product = add.getLhs() == c ? add.getRhs() : add.getLhs();
      auto mul = product.getDefiningOp<arith::MulFOp>();
      if (!mul || !matchesPair(add, product, c) || add.getRoundingmode() ||
          mul.getRoundingmode())
        return failure();
      if (!allowFPReassoc &&
          !arith::bitEnumContainsAll(add.getFastmath(), FastMathFlags::reassoc))
        return failure();
      if (input.isBF16() && !allowFPContract &&
          !arith::bitEnumContainsAll(add.getFastmath() & mul.getFastmath(),
                                     FastMathFlags::contract))
        return failure();
      lhs = mul.getLhs();
      rhs = mul.getRhs();
    }
    auto ext = lhs.getDefiningOp<arith::ExtFOp>();
    auto other = rhs.getDefiningOp<arith::ExtFOp>();
    if (!ext || !other)
      return failure();
    lhs = ext.getIn();
    rhs = other.getIn();
  } else {
    return failure();
  }
  if (!((lhs == a && rhs == b) || (lhs == b && rhs == a)))
    return failure();
  return MatrixFormat{inputBits | mba, outputBits | mba};
}

static bool isHostMemRef(Type type) {
  auto memref = dyn_cast<MemRefType>(type);
  if (!memref)
    return false;
  Attribute space = memref.getMemorySpace();
  auto integer = dyn_cast_if_present<IntegerAttr>(space);
  return !space || (integer && integer.getValue().isZero());
}

/// Emit a tiled contraction for projected-permutation indexing maps. The
/// innermost M, N and K dimensions use the matrix engine; any remaining
/// dimensions are ordinary loops. A missing M or N is a unit dimension.
class ContractionEmitter {
public:
  ContractionEmitter(IRRewriter &rewriter, linalg::LinalgOp op,
                     linalg::ContractionDimensions dims, MatrixFormat format)
      : b(rewriter), loc(op.getLoc()), maps(op.getIndexingMapsArray()),
        a(op.getDpsInputs()[0]), rhs(op.getDpsInputs()[1]),
        c(op.getDpsInits()[0]), format(format) {
    unsigned loops = op.getNumLoops();
    mDim = dims.m.empty() ? loops++ : dims.m.back();
    nDim = dims.n.empty() ? loops++ : dims.n.back();
    kDim = dims.k.back();
    bounds.resize(loops);
    indices.resize(loops);
    zero = index(0);
    one = index(1);
    for (auto [operand, map] : llvm::zip(op->getOperands(), maps))
      for (auto [axis, expression] : llvm::enumerate(map.getResults())) {
        unsigned dim = cast<AffineDimExpr>(expression).getPosition();
        if (!bounds[dim])
          bounds[dim] = memref::DimOp::create(b, loc, operand, axis);
      }
    for (Value &bound : bounds)
      if (!bound)
        bound = one;
  }

  void emit() {
    Type input = cast<MemRefType>(a.getType()).getElementType();
    Type output = cast<MemRefType>(c.getType()).getElementType();
    int64_t tileK = inputStride * 8 / input.getIntOrFloatBitWidth();
    mStep = index(tileM);
    nStep = index(tileN);
    kStep = index(tileK);

    // An empty iteration space must leave the output and engine untouched.
    Value nonempty = arith::ConstantIntOp::create(b, loc, 1, 1);
    for (Value bound : bounds) {
      Value hasIterations =
          arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, bound, zero);
      nonempty = arith::AndIOp::create(b, loc, nonempty, hasIterations);
    }
    auto guard = scf::IfOp::create(b, loc, nonempty, false);
    b.setInsertionPointToStart(guard.thenBlock());
    pointerType = LLVM::LLVMPointerType::get(b.getContext());
    Value savedStack = LLVM::StackSaveOp::create(b, loc, pointerType);
    aTile = allocate(tileM, tileK, input);
    bTile = allocate(tileN, tileK, input);
    cTile = allocate(tileM, tileN, output);
    aAddress = pointer(aTile);
    bAddress = pointer(bTile);
    cAddress = pointer(cTile);
    inputBytes = arith::ConstantIntOp::create(b, loc, inputStride, 64);
    outputBytes = arith::ConstantIntOp::create(b, loc, outputStride, 64);
    matrix = targetType("riscv.bdlame.matrix");
    accumulator = targetType("riscv.bdlame.acc");

    configureDescriptors();
    outerLoops(0);
    LLVM::StackRestoreOp::create(b, loc, savedStack);
    b.setInsertionPointAfter(guard);
  }

private:
  IRRewriter &b;
  Location loc;
  SmallVector<AffineMap> maps;
  Value a, rhs, c;
  MatrixFormat format;
  unsigned mDim, nDim, kDim;
  SmallVector<Value> bounds, indices;
  Value zero, one, mStep, nStep, kStep;
  Value aTile, bTile, cTile, aAddress, bAddress, cAddress;
  Value inputBytes, outputBytes;
  Type pointerType, matrix, accumulator;

  Value index(int64_t value) {
    return arith::ConstantIndexOp::create(b, loc, value);
  }

  Type targetType(StringRef name) {
    return LLVM::LLVMTargetExtType::get(b.getContext(), name, {}, {});
  }

  Value allocate(int64_t rows, int64_t cols, Type element) {
    return memref::AllocaOp::create(b, loc,
                                    MemRefType::get({rows, cols}, element),
                                    b.getI64IntegerAttr(64));
  }

  Value pointer(Value buffer) {
    Value address =
        memref::ExtractAlignedPointerAsIndexOp::create(b, loc, buffer);
    Value integer = arith::IndexCastOp::create(b, loc, b.getI64Type(), address);
    return LLVM::IntToPtrOp::create(b, loc, pointerType, integer);
  }

  void fence() { LLVM::FenceOp::create(b, loc, LLVM::AtomicOrdering::seq_cst); }

  void configureDescriptors() {
    fence();
    MsetgroupmodeiOp::create(b, loc, b.getI64Type(), b.getI32IntegerAttr(0));
    Value mdBits = arith::ConstantIntOp::create(b, loc, format.input, 32);
    Value adBits = arith::ConstantIntOp::create(b, loc, format.accumulator, 32);
    Type md = targetType("riscv.bdlame.md");
    Type ad = targetType("riscv.bdlame.ad");
    SmallVector<Value, numDescriptors> descriptors;
    // Descriptor and payload registers are allocated independently by LLVM.
    // Keep all Md values live at once to program every possible M register.
    for (unsigned i = 0; i < numDescriptors; ++i)
      descriptors.push_back(MsettypOp::create(b, loc, md, mdBits));
    for (Value desc : descriptors)
      MgettypOp::create(b, loc, desc);
    descriptors.clear();
    for (unsigned i = 0; i < numDescriptors; ++i)
      descriptors.push_back(AsettypOp::create(b, loc, ad, adBits));
    for (Value desc : descriptors)
      AgettypOp::create(b, loc, desc);
  }

  void loop(Value bound, Value step, function_ref<void(Value)> body) {
    auto forOp = scf::ForOp::create(b, loc, zero, bound, step);
    b.setInsertionPointToStart(forOp.getBody());
    body(forOp.getInductionVar());
    b.setInsertionPointAfter(forOp);
  }

  Value remaining(unsigned dim, Value offset, Value step) {
    Value rest = arith::SubIOp::create(b, loc, bounds[dim], offset);
    return arith::MinUIOp::create(b, loc, rest, step);
  }

  Value add(Value lhs, Value rhs) {
    return arith::AddIOp::create(b, loc, lhs, rhs);
  }

  SmallVector<Value> access(unsigned operand) {
    SmallVector<Value> result;
    for (AffineExpr expr : maps[operand].getResults())
      result.push_back(indices[cast<AffineDimExpr>(expr).getPosition()]);
    return result;
  }

  void transfer(unsigned operand, Value buffer, Value tile, unsigned rowDim,
                unsigned colDim, Value rowBase, Value colBase, Value rows,
                Value cols, bool unpack = false) {
    loop(rows, one, [&](Value row) {
      loop(cols, one, [&](Value col) {
        indices[rowDim] = add(rowBase, row);
        indices[colDim] = add(colBase, col);
        SmallVector<Value> offsets = access(operand);
        if (unpack) {
          Value value =
              memref::LoadOp::create(b, loc, tile, ValueRange{row, col});
          memref::StoreOp::create(b, loc, value, buffer, offsets);
        } else {
          Value value = memref::LoadOp::create(b, loc, buffer, offsets);
          memref::StoreOp::create(b, loc, value, tile, ValueRange{row, col});
        }
      });
    });
  }

  void emitTiles() {
    loop(bounds[mDim], mStep, [&](Value mBase) {
      Value m = remaining(mDim, mBase, mStep);
      loop(bounds[nDim], nStep, [&](Value nBase) {
        Value n = remaining(nDim, nBase, nStep);
        transfer(2, c, cTile, mDim, nDim, mBase, nBase, m, n);
        loop(bounds[kDim], kStep, [&](Value kBase) {
          Value k = remaining(kDim, kBase, kStep);
          transfer(0, a, aTile, mDim, kDim, mBase, kBase, m, k);
          // The B load role expects N rows of K elements.
          transfer(1, rhs, bTile, nDim, kDim, nBase, kBase, n, k);
          fence();
          auto configureSize = [&](Value size) {
            return arith::IndexCastOp::create(b, loc, b.getI64Type(), size);
          };
          MsettilemOp::create(b, loc, configureSize(m));
          MsettilenOp::create(b, loc, configureSize(n));
          MsettilekOp::create(b, loc, configureSize(k));
          Value left = MlsStAOp::create(b, loc, matrix, aAddress, inputBytes);
          Value right = MlsStBOp::create(b, loc, matrix, bAddress, inputBytes);
          Value initial =
              MlsStCOp::create(b, loc, accumulator, cAddress, outputBytes);
          Value result = Mmulacc2dOp::create(b, loc, initial, left, right);
          MssStCOp::create(b, loc, result, cAddress, outputBytes);
          // Target-extension values cannot be carried through LLVM PHIs.
          // Reuse the memory tile for the next K chunk.
          fence();
        });
        transfer(2, c, cTile, mDim, nDim, mBase, nBase, m, n, true);
      });
    });
  }

  void outerLoops(unsigned dim) {
    if (dim == bounds.size()) {
      emitTiles();
      return;
    }
    if (dim == mDim || dim == nDim || dim == kDim) {
      outerLoops(dim + 1);
      return;
    }
    loop(bounds[dim], one, [&](Value iv) {
      indices[dim] = iv;
      outerLoops(dim + 1);
    });
  }
};

class LowerLinalgToBDLAMEPass
    : public PassWrapper<LowerLinalgToBDLAMEPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerLinalgToBDLAMEPass)
  LowerLinalgToBDLAMEPass() = default;
  LowerLinalgToBDLAMEPass(const LowerLinalgToBDLAMEPass &other)
      : PassWrapper(other) {}

  StringRef getArgument() const final { return "lower-linalg-to-bdlame"; }
  StringRef getDescription() const final {
    return "Lower bufferized matrix contractions to Ztt v0.7 BDLAME";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<BDLAMEDialect, arith::ArithDialect, LLVM::LLVMDialect,
                    linalg::LinalgDialect, memref::MemRefDialect,
                    scf::SCFDialect>();
  }

  void runOnOperation() override {
    SmallVector<linalg::LinalgOp> candidates;
    getOperation().walk([&](linalg::LinalgOp op) { candidates.push_back(op); });
    AliasAnalysis aliases(getOperation());
    IRRewriter rewriter(&getContext());
    for (linalg::LinalgOp op : candidates) {
      if (!op.hasPureBufferSemantics() || op.getNumDpsInputs() != 2 ||
          op.getNumDpsInits() != 1 ||
          !llvm::all_of(op->getOperandTypes(), isHostMemRef))
        continue;
      auto maps = op.getIndexingMapsArray();
      if (!llvm::all_of(
              maps, [](AffineMap map) { return map.isProjectedPermutation(); }))
        continue;
      auto dims = linalg::inferContractionDims(op);
      if (failed(dims) || dims->k.empty() ||
          dims->m.size() + dims->n.size() + dims->k.size() +
                  dims->batch.size() !=
              op.getNumLoops())
        continue;
      // Every reduction dimension must be absent from the output.
      if (llvm::any_of(dims->k, [&](unsigned dim) {
            return llvm::is_contained(maps[2].getResults(),
                                      getAffineDimExpr(dim, &getContext()));
          }))
        continue;
      auto format =
          getMatrixFormat(*op.getBlock(), allowFPContract, allowFPReassoc);
      if (failed(format))
        continue;
      Value c = op.getDpsInits()[0];
      if (!aliases.alias(c, op.getDpsInputs()[0]).isNo() ||
          !aliases.alias(c, op.getDpsInputs()[1]).isNo())
        continue;
      rewriter.setInsertionPoint(op);
      ContractionEmitter(rewriter, op, *dims, *format).emit();
      rewriter.eraseOp(op);
    }
  }

private:
  Option<bool> allowFPContract{
      *this, "allow-fp-contract",
      llvm::cl::desc("Allow fused floating-point multiplication and addition"),
      llvm::cl::init(false)};
  Option<bool> allowFPReassoc{
      *this, "allow-fp-reassoc",
      llvm::cl::desc("Allow BDLAME to reassociate floating-point accumulation"),
      llvm::cl::init(false)};
};

} // namespace

std::unique_ptr<Pass> mlir::buddy::createLowerLinalgToBDLAMEPass() {
  return std::make_unique<LowerLinalgToBDLAMEPass>();
}

void mlir::buddy::registerLowerLinalgToBDLAMEPass() {
  PassRegistration<LowerLinalgToBDLAMEPass>();
}

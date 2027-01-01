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
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "Dialect/IME/IMEDialect.h"
#include "Dialect/IME/IMEOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include <algorithm>

using namespace mlir;
using namespace buddy::ime;

namespace mlir::ime_lowering {
void rewriteTiledAttention(ModuleOp module, bool verifyFP16);
} // namespace mlir::ime_lowering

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

namespace mlir::ime_lowering {
// Unsupported floating-point IME encodings can behave as a no-op on some
// hardware. Check a known nonzero product before enabling a model's IME path.
void insertFP16IMECheck(RewriterBase &rewriter, Location loc, ModuleOp module,
                        bool a100, func::FuncOp caller) {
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
} // namespace mlir::ime_lowering

namespace {
using mlir::ime_lowering::insertFP16IMECheck;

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

static Value acquirePanelSlots(PatternRewriter &b, Location loc,
                               int64_t bytesPerSlot, bool doubleBuffer) {
  auto bufferType = MemRefType::get({ShapedType::kDynamic}, b.getI8Type());
  StringRef acquire = "buddy_spacemit_acquire_panels";
  StringRef release = "buddy_spacemit_release_panels";
  {
    OpBuilder::InsertionGuard guard(b);
    auto module =
        b.getInsertionBlock()->getParentOp()->getParentOfType<ModuleOp>();
    b.setInsertionPointToStart(module.getBody());
    for (auto [name, type] :
         {std::make_pair(acquire,
                         b.getFunctionType({b.getI64Type(), b.getI64Type()},
                                           {bufferType})),
          std::make_pair(release, b.getFunctionType({bufferType}, {}))})
      if (!module.lookupSymbol<func::FuncOp>(name)) {
        auto decl = func::FuncOp::create(b, loc, name, type);
        decl.setPrivate();
        decl->setAttr("llvm.emit_c_interface", b.getUnitAttr());
      }
  }
  Value bytes = arith::ConstantIntOp::create(b, loc, bytesPerSlot, 64);
  Value slots = arith::ConstantIntOp::create(b, loc, doubleBuffer ? 2 : 1, 64);
  return func::CallOp::create(b, loc, acquire, TypeRange{bufferType},
                              ValueRange{bytes, slots})
      .getResult(0);
}

// Only loop-carried slots must have identical types. Stage the next panel
// between row tiles. A single slot keeps the same tile computation without
// overlap.
static void runPanelBlocks(
    PatternRewriter &b, Location loc, int64_t k, int64_t blockK, Value panel,
    Value other, llvm::function_ref<void(Value, Value, Value, int64_t)> pack,
    llvm::function_ref<void(Value, Value, int64_t, Value, int64_t)> emitRows) {
  auto index = [&](int64_t v) {
    return arith::ConstantIndexOp::create(b, loc, v);
  };
  Value zero = index(0);
  int64_t end = k - k % blockK;
  if (other) {
    pack(zero, panel, zero, blockK);
    Value current = panel, next = other;
    if (end > blockK) {
      auto blocks = scf::ForOp::create(b, loc, zero, index(end - blockK),
                                       index(blockK), ValueRange{panel, other});
      b.setInsertionPointToStart(blocks.getBody());
      ValueRange slots = blocks.getRegionIterArgs();
      emitRows(blocks.getInductionVar(), slots[0], blockK, slots[1], blockK);
      scf::YieldOp::create(b, loc, ValueRange{slots[1], slots[0]});
      b.setInsertionPointAfter(blocks);
      current = blocks.getResult(0);
      next = blocks.getResult(1);
    }
    emitRows(index(end - blockK), current, blockK, next, k - end);
    if (end != k)
      emitRows(index(end), next, k - end, {}, 0);
  } else {
    auto serialBlock = [&](Value begin, int64_t len) {
      pack(begin, panel, zero, len);
      emitRows(begin, panel, len, {}, 0);
    };
    auto loop = scf::ForOp::create(b, loc, zero, index(end), index(blockK));
    b.setInsertionPointToStart(loop.getBody());
    serialBlock(loop.getInductionVar(), blockK);
    b.setInsertionPointAfter(loop);
    if (end != k)
      serialBlock(index(end), k - end);
  }
}

// Keep one short B panel hot across all eight-row output tiles. A partial C
// stays in FP32 between K blocks and is narrowed just once at the end.
static void emitBlockedGemmPanel(PatternRewriter &b, Location loc,
                                 Value packedA, Value B, Value C, Value column,
                                 int64_t m, int64_t k, int64_t n,
                                 int64_t blockK, bool doubleBuffer,
                                 Value prepackedPanel) {
  OpBuilder::InsertionGuard guard(b);
  auto index = [&](int64_t v) {
    return arith::ConstantIndexOp::create(b, loc, v);
  };
  auto attr = [&](int64_t v) { return b.getIndexAttr(v); };
  Value zero = index(0), one = index(1), eight = index(8), rows = index(m);
  auto panelType = MemRefType::get({blockK * 32}, b.getF16Type());
  // When only the tail follows the first block, the second panel never
  // rotates back into the loop. Lease one contiguous span for the two
  // unequal views so an unused suffix cannot force a TCM fallback.
  const int64_t otherK = std::min(blockK, k - blockK);
  const bool shortPair = doubleBuffer && otherK < blockK;
  const int64_t leaseK = shortPair ? k : blockK;
  Value buffer =
      acquirePanelSlots(b, loc, leaseK * 32 * 2, doubleBuffer && !shortPair);
  Value panel =
      memref::ViewOp::create(b, loc, panelType, buffer, zero, ValueRange{});
  // One row of acc is a whole IME accumulator (8 x 8 FP32 lanes).
  Value acc = memref::AllocOp::create(
      b, loc, MemRefType::get({m / 8 * 4, 64}, b.getF32Type()));
  auto f16 = VectorType::get({8}, b.getF16Type());
  auto f32 = VectorType::get({8}, b.getF32Type());
  auto tileBase = [&](Value row) -> Value {
    Value block = arith::DivUIOp::create(b, loc, row, eight);
    return arith::MulIOp::create(b, loc, block, index(4));
  };
  auto transferC = [&](bool initialize) {
    OpBuilder::InsertionGuard guard(b);
    auto loop = scf::ForOp::create(b, loc, zero, rows, one);
    b.setInsertionPointToStart(loop.getBody());
    Value row = loop.getInductionVar();
    Value tile = tileBase(row);
    Value inner = arith::RemUIOp::create(b, loc, row, eight);
    Value lane = arith::MulIOp::create(b, loc, inner, eight);
    for (int group = 0; group < 4; ++group) {
      Value groupRow = arith::AddIOp::create(b, loc, tile, index(group));
      Value col = arith::AddIOp::create(b, loc, column, index(8 * group));
      if (initialize) {
        Value v = vector::LoadOp::create(b, loc, f16, C, ValueRange{row, col});
        v = arith::ExtFOp::create(b, loc, f32, v);
        vector::StoreOp::create(b, loc, v, acc, ValueRange{groupRow, lane});
      } else {
        Value v = vector::LoadOp::create(b, loc, f32, acc,
                                         ValueRange{groupRow, lane});
        v = arith::TruncFOp::create(b, loc, f16, v);
        vector::StoreOp::create(b, loc, v, C, ValueRange{row, col});
      }
    }
  };
  transferC(true);
  auto view = [&](Value source, ArrayRef<OpFoldResult> offsets,
                  ArrayRef<OpFoldResult> sizes) -> Value {
    SmallVector<OpFoldResult> strides(sizes.size(), attr(1));
    return memref::SubViewOp::create(b, loc, source, offsets, sizes, strides);
  };
  // A K fragment of 8 rows occupies 8*32 consecutive packed elements.
  auto pack = [&](Value begin, Value slot, Value slotK, int64_t len) {
    Value dest = slot;
    if (len != blockK) {
      Value offset = arith::MulIOp::create(b, loc, slotK, index(32));
      dest = view(slot, {offset}, {attr(len * 32)});
    }
    if (prepackedPanel) {
      Value offset = arith::MulIOp::create(b, loc, begin, index(32));
      Value source = view(prepackedPanel, {offset}, {attr(len * 32)});
      memref::CopyOp::create(b, loc, source, dest);
      return;
    }
    Value blockB = view(B, {begin, attr(0)}, {attr(len), attr(n)});
    PackBF16Op::create(b, loc, dest, blockB, column, b.getI64IntegerAttr(len));
  };
  auto emitRows = [&](Value begin, Value current, int64_t len, Value next,
                      int64_t nextLen) {
    Value packedB =
        len == blockK ? current : view(current, {attr(0)}, {attr(len * 32)});
    Value kBase = arith::MulIOp::create(b, loc, begin, eight);
    Value nextK = arith::AddIOp::create(b, loc, begin, index(len));
    auto rowRange = [&](int64_t first, int64_t end, int64_t perRow,
                        int64_t extraK) {
      if (first == end)
        return;
      OpBuilder::InsertionGuard guard(b);
      auto loop = scf::ForOp::create(b, loc, index(first), index(end), eight);
      b.setInsertionPointToStart(loop.getBody());
      Value row = loop.getInductionVar();
      Value rowBase = arith::MulIOp::create(b, loc, row, index(k));
      Value offset = arith::AddIOp::create(b, loc, rowBase, kBase);
      Value a = view(packedA, {offset}, {attr(8 * len)});
      Value dest = view(acc, {tileBase(row), attr(0)}, {attr(4), attr(64)});
      GemmF16Op::create(b, loc, dest, a, packedB, zero, zero,
                        b.getI64IntegerAttr(len), b.getI64IntegerAttr(32));
      if (perRow) {
        Value dstK = arith::MulIOp::create(b, loc, row, index(perRow));
        dstK = arith::AddIOp::create(b, loc, dstK, index(extraK));
        Value srcK = arith::AddIOp::create(b, loc, nextK, dstK);
        pack(srcK, next, dstK, perRow * 8);
      }
    };
    // Distribute whole K8 tiles across current 8-row GEMMs. At most two
    // constant fragment sizes are needed even when the next panel is a tail.
    int64_t perRow = nextLen / m, extraK = nextLen % m;
    rowRange(0, extraK, perRow + 1, 0);
    rowRange(extraK, m, perRow, extraK);
  };
  Value other;
  if (doubleBuffer) {
    auto otherType = MemRefType::get({otherK * 32}, b.getF16Type());
    other = memref::ViewOp::create(b, loc, otherType, buffer,
                                   index(blockK * 32 * 2), ValueRange{});
  }
  runPanelBlocks(b, loc, k, blockK, panel, other, pack, emitRows);
  transferC(false);
  memref::DeallocOp::create(b, loc, acc);
  func::CallOp::create(b, loc, "buddy_spacemit_release_panels", TypeRange{},
                       ValueRange{buffer});
}

static constexpr llvm::StringLiteral prepackedGemmBAttr =
    "ime.prefill_packed_b";

// The exporter represents a packed, immutable weight as an unpack. Fuse it
// only if the unpack is the sole producer of the private row-major temporary
// and the GEMM has no M/N tail that would still read row-major B.
static linalg::UnPackOp findPrepackedGemmB(linalg::MatmulOp matmul, Value b,
                                           int64_t m, int64_t k, int64_t n) {
  if (m <= 0 || m % 8 || k <= 0 || k % 8 || n <= 0 || n % 32)
    return {};
  auto alloc = b.getDefiningOp<memref::AllocOp>();
  if (!alloc || matmul.getInputs()[0] == b || matmul.getOutputs()[0] == b)
    return {};

  linalg::UnPackOp unpack;
  for (Operation *user : b.getUsers()) {
    if (user == matmul.getOperation() || isa<memref::DeallocOp>(user))
      continue;
    auto candidate = dyn_cast<linalg::UnPackOp>(user);
    if (!candidate || unpack || candidate.getDest() != b ||
        !candidate->hasAttrOfType<UnitAttr>(prepackedGemmBAttr) ||
        candidate->getBlock() != matmul->getBlock() ||
        !candidate->isBeforeInBlock(matmul))
      return {};
    unpack = candidate;
  }
  if (!unpack || unpack.getOuterDimsPerm() != ArrayRef<int64_t>{1, 0} ||
      unpack.getInnerDimsPos() != ArrayRef<int64_t>{1, 0} ||
      unpack.getStaticInnerTiles() != ArrayRef<int64_t>{32, 8})
    return {};

  auto type = cast<MemRefType>(unpack.getSource().getType());
  SmallVector<int64_t> strides;
  int64_t offset;
  if (type.getMemorySpace() ||
      type.getShape() != ArrayRef<int64_t>{n / 32, k / 8, 32, 8} ||
      failed(type.getStridesAndOffset(strides, offset)))
    return {};
  int64_t expectedStrides[] = {k * 32, 256, 8, 1};
  for (auto [stride, expected] : llvm::zip_equal(strides, expectedStrides))
    if (!ShapedType::isDynamic(stride) && stride != expected)
      return {};
  return unpack;
}

// At least one full output tile and a nonempty reduction are required.
static bool canTileA100Gemm(int64_t M, int64_t K, int64_t N) {
  return M >= 8 && K > 0 && K % 8 == 0 && N >= 32;
}

static bool isRowMajor2D(MemRefType ty, int64_t N) {
  if (!ty.hasStaticShape() || ty.getRank() != 2)
    return false;
  SmallVector<int64_t> strides;
  int64_t offset;
  return succeeded(ty.getStridesAndOffset(strides, offset)) &&
         strides == SmallVector<int64_t>{N, 1};
}

// Emit register-resident 8x32 A100 FP16 IME GEMM for 2D memrefs:
//   C[M, N] += A[M, K] * (transposeB ? B[N, K]^T : B[K, N])
// Supports arbitrary M >= 8, K % 8 == 0, N >= 32 with vectorized FP32-acc
// tails.
static void emitA100FastGemmF16(PatternRewriter &rewriter, Location loc,
                                Value A, Value B, Value C, int64_t M, int64_t K,
                                int64_t N, bool transposeB, bool useParallel,
                                int64_t gemmTileM = 8, int64_t kBlock = 0,
                                bool doubleBuffer = false,
                                Value prepackedB = Value()) {
  assert((!prepackedB || (!transposeB && M % 8 == 0 && N % 32 == 0)) &&
         "prepacked B requires non-transposed full-tile A100 GEMM");
  auto AType = cast<MemRefType>(A.getType());
  auto BType = cast<MemRefType>(B.getType());
  auto CType = cast<MemRefType>(C.getType());
  Type elemTy = AType.getElementType();
  bool aUnit = AType.isLastDimUnitStride();
  bool bUnit = BType.isLastDimUnitStride();

  auto index = [&](int64_t value) -> Value {
    return arith::ConstantIndexOp::create(rewriter, loc, value);
  };
  Value zero = index(0), one = index(1), eight = index(8),
        thirtyTwo = index(32);
  const int64_t tiledM = (M / 8) * 8;
  const int64_t tiledN = (N / 32) * 32;
  Value boundM = index(tiledM), boundK = index(K), boundN = index(tiledN);

  Value packedA =
      memref::AllocOp::create(rewriter, loc, MemRefType::get({M * K}, elemTy));
  Operation *packRowsOp = nullptr;
  Value rowVar;
  if (useParallel) {
    auto par = scf::ParallelOp::create(rewriter, loc, ValueRange{zero},
                                       ValueRange{boundM}, ValueRange{eight});
    rewriter.setInsertionPointToStart(par.getBody());
    rowVar = par.getInductionVars()[0];
    packRowsOp = par;
  } else {
    auto loop = scf::ForOp::create(rewriter, loc, zero, boundM, eight);
    rewriter.setInsertionPointToStart(loop.getBody());
    rowVar = loop.getInductionVar();
    packRowsOp = loop;
  }
  Value rowBase = arith::MulIOp::create(rewriter, loc, rowVar, boundK);
  auto packK = scf::ForOp::create(rewriter, loc, zero, boundK, eight);
  rewriter.setInsertionPointToStart(packK.getBody());
  Value kb = packK.getInductionVar();
  Value block = arith::AddIOp::create(
      rewriter, loc, arith::MulIOp::create(rewriter, loc, kb, eight), rowBase);
  auto packRow = scf::ForOp::create(rewriter, loc, zero, eight, one);
  rewriter.setInsertionPointToStart(packRow.getBody());
  Value r = packRow.getInductionVar();
  Value sourceRow = arith::AddIOp::create(rewriter, loc, rowVar, r);
  Value offset = arith::AddIOp::create(
      rewriter, loc, arith::MulIOp::create(rewriter, loc, r, eight), block);
  if (aUnit) {
    Value vec =
        vector::LoadOp::create(rewriter, loc, VectorType::get({8}, elemTy), A,
                               ValueRange{sourceRow, kb});
    vector::StoreOp::create(rewriter, loc, vec, packedA, ValueRange{offset});
  } else {
    auto packKK = scf::ForOp::create(rewriter, loc, zero, eight, one);
    rewriter.setInsertionPointToStart(packKK.getBody());
    Value kk = packKK.getInductionVar();
    Value val = memref::LoadOp::create(
        rewriter, loc, A,
        ValueRange{sourceRow, arith::AddIOp::create(rewriter, loc, kb, kk)});
    memref::StoreOp::create(
        rewriter, loc, val, packedA,
        ValueRange{arith::AddIOp::create(rewriter, loc, offset, kk)});
  }
  rewriter.setInsertionPointAfter(packRowsOp);

  memref::ExtractStridedMetadataOp packedMetadata;
  if (prepackedB) {
    packedMetadata =
        memref::ExtractStridedMetadataOp::create(rewriter, loc, prepackedB);
    // Bufferization can erase the strides of a function argument. Check
    // them once before treating all panels as consecutive flat buffers.
    int64_t expectedStrides[] = {K * 32, 256, 8, 1};
    for (auto [stride, expected] :
         llvm::zip_equal(packedMetadata.getStrides(), expectedStrides)) {
      Value matches = arith::CmpIOp::create(
          rewriter, loc, arith::CmpIPredicate::eq, stride, index(expected));
      cf::AssertOp::create(rewriter, loc, matches,
                           "A100 Prefill requires contiguous packed weights");
    }
  }

  Operation *columnsOp = nullptr;
  Value colVar;
  if (useParallel) {
    auto par =
        scf::ParallelOp::create(rewriter, loc, ValueRange{zero},
                                ValueRange{boundN}, ValueRange{thirtyTwo});
    rewriter.setInsertionPointToStart(par.getBody());
    colVar = par.getInductionVars()[0];
    columnsOp = par;
  } else {
    auto loop = scf::ForOp::create(rewriter, loc, zero, boundN, thirtyTwo);
    rewriter.setInsertionPointToStart(loop.getBody());
    colVar = loop.getInductionVar();
    columnsOp = loop;
  }
  int64_t panelSize = K * 32;
  Value packedB;
  if (prepackedB) {
    Value panelOffset = arith::MulIOp::create(rewriter, loc, colVar, boundK);
    Value offset = arith::AddIOp::create(
        rewriter, loc, packedMetadata.getOffset(), panelOffset);
    auto layout = StridedLayoutAttr::get(
        rewriter.getContext(), ShapedType::kDynamic, ArrayRef<int64_t>{1});
    auto panelType = MemRefType::get({panelSize}, elemTy, layout);
    packedB = memref::ReinterpretCastOp::create(
        rewriter, loc, panelType, packedMetadata.getBaseBuffer(), offset,
        ArrayRef<OpFoldResult>{rewriter.getIndexAttr(panelSize)},
        ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1)});
  }
  // A prepacked panel is already in IME order. Stage slices only when the
  // caller explicitly requests K blocking, otherwise consume it in place.
  if (!transposeB && kBlock && K > kBlock) {
    emitBlockedGemmPanel(rewriter, loc, packedA, B, C, colVar, tiledM, K, N,
                         kBlock, doubleBuffer, packedB);
  } else {
    if (!prepackedB) {
      packedB = memref::AllocOp::create(rewriter, loc,
                                        MemRefType::get({panelSize}, elemTy));
    }
    if (!prepackedB && !transposeB) {
      PackBF16Op::create(rewriter, loc, packedB, B, colVar,
                         rewriter.getI64IntegerAttr(K));
    } else if (transposeB) {
      auto packBK = scf::ForOp::create(rewriter, loc, zero, boundK, eight);
      rewriter.setInsertionPointToStart(packBK.getBody());
      Value kbB = packBK.getInductionVar();
      Value kBlockOff = arith::MulIOp::create(rewriter, loc, kbB, thirtyTwo);
      auto packBN = scf::ForOp::create(rewriter, loc, zero, thirtyTwo, one);
      rewriter.setInsertionPointToStart(packBN.getBody());
      Value localN = packBN.getInductionVar();
      Value srcRow = arith::AddIOp::create(rewriter, loc, colVar, localN);
      Value dstOff = arith::AddIOp::create(
          rewriter, loc, kBlockOff,
          arith::MulIOp::create(rewriter, loc, localN, eight));
      if (bUnit) {
        Value vec =
            vector::LoadOp::create(rewriter, loc, VectorType::get({8}, elemTy),
                                   B, ValueRange{srcRow, kbB});
        vector::StoreOp::create(rewriter, loc, vec, packedB,
                                ValueRange{dstOff});
      } else {
        auto packBKK = scf::ForOp::create(rewriter, loc, zero, eight, one);
        rewriter.setInsertionPointToStart(packBKK.getBody());
        Value kk = packBKK.getInductionVar();
        Value val = memref::LoadOp::create(
            rewriter, loc, B,
            ValueRange{srcRow, arith::AddIOp::create(rewriter, loc, kbB, kk)});
        memref::StoreOp::create(
            rewriter, loc, val, packedB,
            ValueRange{arith::AddIOp::create(rewriter, loc, dstOff, kk)});
      }
      rewriter.setInsertionPointAfter(packBK);
    }
    const int64_t tileRows = std::min(gemmTileM, tiledM);
    const int64_t fullRows = tiledM - tiledM % tileRows;
    Value rowLimit = fullRows == tiledM ? boundM : index(fullRows);
    Value rowStep = tileRows == 8 ? eight : index(tileRows);
    auto emitGemm = [&](Value row, int64_t numRows) {
      GemmF16Op::create(rewriter, loc, C, packedA, packedB, row, colVar,
                        rewriter.getI64IntegerAttr(K),
                        rewriter.getI64IntegerAttr(N),
                        rewriter.getI64IntegerAttr(numRows));
    };
    auto rows = scf::ForOp::create(rewriter, loc, zero, rowLimit, rowStep);
    rewriter.setInsertionPointToStart(rows.getBody());
    emitGemm(rows.getInductionVar(), tileRows);
    rewriter.setInsertionPointAfter(rows);
    if (fullRows != tiledM)
      emitGemm(rowLimit, 8);
    if (!prepackedB)
      memref::DeallocOp::create(rewriter, loc, packedB);
  }
  rewriter.setInsertionPointAfter(columnsOp);
  memref::DeallocOp::create(rewriter, loc, packedA);

  // Vectorized FP32-accumulating tail for any remaining M or N rows/columns.
  auto emitTail = [&](int64_t mStart, int64_t mEnd, int64_t nStart,
                      int64_t nEnd) {
    if (mStart >= mEnd || nStart >= nEnd)
      return;
    Type f32Ty = rewriter.getF32Type();
    if (transposeB && aUnit && bUnit) {
      int64_t vf = (K % 32 == 0) ? 32 : ((K % 16 == 0) ? 16 : 8);
      auto loadTy = VectorType::get({vf}, elemTy);
      auto accTy = VectorType::get({vf}, f32Ty);
      Value f0 = arith::ConstantFloatOp::create(
          rewriter, loc, rewriter.getF32Type(), APFloat(0.0f));
      Value vzero = vector::BroadcastOp::create(rewriter, loc, accTy, f0);
      auto emitDot = [&](OpBuilder &b, Location l, Value i, Value j) {
        auto kFor = scf::ForOp::create(
            b, l, zero, boundK, index(vf), ValueRange{vzero},
            [&](OpBuilder &fb, Location fl, Value kIdx, ValueRange it) {
              Value aRaw = vector::LoadOp::create(fb, fl, loadTy, A,
                                                  ValueRange{i, kIdx});
              Value bRaw = vector::LoadOp::create(fb, fl, loadTy, B,
                                                  ValueRange{j, kIdx});
              Value aV = arith::ExtFOp::create(fb, fl, accTy, aRaw);
              Value bV = arith::ExtFOp::create(fb, fl, accTy, bRaw);
              Value acc = vector::FMAOp::create(fb, fl, aV, bV, it[0]);
              scf::YieldOp::create(fb, fl, acc);
            });
        Value cur = memref::LoadOp::create(b, l, C, ValueRange{i, j});
        Value curF32 = arith::ExtFOp::create(b, l, f32Ty, cur);
        Value sumF32 = vector::ReductionOp::create(
            b, l, vector::CombiningKind::ADD, kFor.getResult(0), curF32,
            arith::FastMathFlags::reassoc);
        Value out = arith::TruncFOp::create(b, l, elemTy, sumF32);
        memref::StoreOp::create(b, l, out, C, ValueRange{i, j});
      };
      if (useParallel) {
        scf::ParallelOp::create(
            rewriter, loc, ValueRange{index(mStart), index(nStart)},
            ValueRange{index(mEnd), index(nEnd)}, ValueRange{one, one},
            [&](OpBuilder &pb, Location pl, ValueRange ivs) {
              emitDot(pb, pl, ivs[0], ivs[1]);
            });
      } else {
        auto mLoop =
            scf::ForOp::create(rewriter, loc, index(mStart), index(mEnd), one);
        rewriter.setInsertionPointToStart(mLoop.getBody());
        auto nLoop =
            scf::ForOp::create(rewriter, loc, index(nStart), index(nEnd), one);
        rewriter.setInsertionPointToStart(nLoop.getBody());
        emitDot(rewriter, loc, mLoop.getInductionVar(),
                nLoop.getInductionVar());
        rewriter.setInsertionPointAfter(mLoop);
      }
      return;
    }

    if (!transposeB && bUnit && isRowMajor2D(CType, N) &&
        (nEnd - nStart) >= 32 && (nEnd - nStart) % 32 == 0) {
      auto loadTy = VectorType::get({32}, elemTy);
      auto accTy = VectorType::get({32}, f32Ty);
      auto emitVecRow = [&](OpBuilder &b, Location l, Value i, Value j) {
        Value cRaw = vector::LoadOp::create(b, l, loadTy, C, ValueRange{i, j});
        Value cInit = arith::ExtFOp::create(b, l, accTy, cRaw);
        auto kFor = scf::ForOp::create(
            b, l, zero, boundK, one, ValueRange{cInit},
            [&](OpBuilder &fb, Location fl, Value kIdx, ValueRange it) {
              Value aRaw =
                  memref::LoadOp::create(fb, fl, A, ValueRange{i, kIdx});
              Value aS = arith::ExtFOp::create(fb, fl, f32Ty, aRaw);
              Value aV = vector::BroadcastOp::create(fb, fl, accTy, aS);
              Value bRaw = vector::LoadOp::create(fb, fl, loadTy, B,
                                                  ValueRange{kIdx, j});
              Value bV = arith::ExtFOp::create(fb, fl, accTy, bRaw);
              Value acc = vector::FMAOp::create(fb, fl, aV, bV, it[0]);
              scf::YieldOp::create(fb, fl, acc);
            });
        Value out = arith::TruncFOp::create(b, l, loadTy, kFor.getResult(0));
        vector::StoreOp::create(b, l, out, C, ValueRange{i, j});
      };
      if (useParallel) {
        scf::ParallelOp::create(
            rewriter, loc, ValueRange{index(mStart), index(nStart)},
            ValueRange{index(mEnd), index(nEnd)}, ValueRange{one, thirtyTwo},
            [&](OpBuilder &pb, Location pl, ValueRange ivs) {
              emitVecRow(pb, pl, ivs[0], ivs[1]);
            });
      } else {
        auto mLoop =
            scf::ForOp::create(rewriter, loc, index(mStart), index(mEnd), one);
        rewriter.setInsertionPointToStart(mLoop.getBody());
        auto nLoop = scf::ForOp::create(rewriter, loc, index(nStart),
                                        index(nEnd), thirtyTwo);
        rewriter.setInsertionPointToStart(nLoop.getBody());
        emitVecRow(rewriter, loc, mLoop.getInductionVar(),
                   nLoop.getInductionVar());
        rewriter.setInsertionPointAfter(mLoop);
      }
      return;
    }

    auto emitScalar = [&](OpBuilder &b, Location l, Value i, Value j) {
      Value cur = memref::LoadOp::create(b, l, C, ValueRange{i, j});
      Value init = arith::ExtFOp::create(b, l, f32Ty, cur);
      auto red = scf::ForOp::create(
          b, l, zero, boundK, one, ValueRange{init},
          [&](OpBuilder &fb, Location fl, Value kIdx, ValueRange it) {
            Value lhs = memref::LoadOp::create(fb, fl, A, ValueRange{i, kIdx});
            Value rhs =
                transposeB
                    ? memref::LoadOp::create(fb, fl, B, ValueRange{j, kIdx})
                    : memref::LoadOp::create(fb, fl, B, ValueRange{kIdx, j});
            Value lhsF32 = arith::ExtFOp::create(fb, fl, f32Ty, lhs);
            Value rhsF32 = arith::ExtFOp::create(fb, fl, f32Ty, rhs);
            Value prod = arith::MulFOp::create(fb, fl, lhsF32, rhsF32);
            Value sum = arith::AddFOp::create(fb, fl, it[0], prod);
            scf::YieldOp::create(fb, fl, sum);
          });
      Value out = arith::TruncFOp::create(b, l, elemTy, red.getResult(0));
      memref::StoreOp::create(b, l, out, C, ValueRange{i, j});
    };
    if (useParallel) {
      scf::ParallelOp::create(
          rewriter, loc, ValueRange{index(mStart), index(nStart)},
          ValueRange{index(mEnd), index(nEnd)}, ValueRange{one, one},
          [&](OpBuilder &pb, Location pl, ValueRange ivs) {
            emitScalar(pb, pl, ivs[0], ivs[1]);
          });
    } else {
      auto mLoop =
          scf::ForOp::create(rewriter, loc, index(mStart), index(mEnd), one);
      rewriter.setInsertionPointToStart(mLoop.getBody());
      auto nLoop =
          scf::ForOp::create(rewriter, loc, index(nStart), index(nEnd), one);
      rewriter.setInsertionPointToStart(nLoop.getBody());
      emitScalar(rewriter, loc, mLoop.getInductionVar(),
                 nLoop.getInductionVar());
      rewriter.setInsertionPointAfter(mLoop);
    }
  };

  if (tiledN != N)
    emitTail(0, tiledM, tiledN, N);
  if (tiledM != M)
    emitTail(tiledM, M, 0, N);
}

class MatmulToIMELowering : public OpRewritePattern<linalg::MatmulOp> {
public:
  MatmulToIMELowering(MLIRContext *context, bool k3, StringRef shapes = "",
                      int64_t packedWidth = 0, bool parallelTiles = false,
                      bool verifyFP16 = false, bool a100 = false,
                      bool fastGemv = false, bool fastGemm = false,
                      int64_t gemmPanelWidth = 32, int64_t gemmTileM = 8,
                      int64_t kBlock = 0, bool doubleBuffer = false)
      : OpRewritePattern(context), k3(k3), shapes(shapes.str()),
        packedWidth(packedWidth), parallelTiles(parallelTiles),
        verifyFP16(verifyFP16), a100(a100), fastGemv(fastGemv),
        fastGemm(fastGemm), gemmPanelWidth(gemmPanelWidth),
        gemmTileM(gemmTileM), kBlock(kBlock), doubleBuffer(doubleBuffer) {}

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
    // PackBF16 and GemmF16 also require static B and C descriptors.
    if (fastGemm &&
        (!a100 || !isFloatMatmul || !CElemType.isF16() || packedWidth ||
         !canTileA100Gemm(M, K, N) || N % 32 ||
         !AType.getLayout().isIdentity() || BShape[0] != K ||
         !BType.isStrided() || CType.getShape() != ArrayRef<int64_t>{M, N} ||
         !CType.getLayout().isIdentity()))
      return rewriter.notifyMatchFailure(
          matmulOp, "A100 GEMM requires static FP16 matrices, contiguous A/C, "
                    "M>=8, positive K%8=0 and positive N%32=0");
    if (verifyFP16 && isFloatMatmul)
      insertFP16IMECheck(rewriter, loc, matmulOp->getParentOfType<ModuleOp>(),
                         a100, matmulOp->getParentOfType<func::FuncOp>());

    if (fastGemm) {
      linalg::UnPackOp prepacked = findPrepackedGemmB(matmulOp, B, M, K, N);
      emitA100FastGemmF16(rewriter, loc, A, B, C, M, K, N,
                          /*transposeB=*/false, /*useParallel=*/true, gemmTileM,
                          kBlock, doubleBuffer,
                          prepacked ? prepacked.getSource() : Value());
      rewriter.eraseOp(matmulOp);
      if (prepacked) {
        rewriter.eraseOp(prepacked);
        for (Operation *user : llvm::make_early_inc_range(B.getUsers()))
          rewriter.eraseOp(user); // The only remaining uses free the temporary.
        rewriter.eraseOp(B.getDefiningOp());
      }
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
  int64_t gemmTileM;
  int64_t kBlock;
  bool doubleBuffer;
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

  Option<int64_t> kBlock{
      *this, "gemm-k-block",
      llvm::cl::desc("K elements per online A100 B panel (0 uses full K)"),
      llvm::cl::init(0)};

  Option<bool> doubleBuffer{
      *this, "gemm-double-buffer",
      llvm::cl::desc(
          "Stage the next online B panel between eight-row IME GEMMs"),
      llvm::cl::init(false)};

  Option<bool> a100Gemm{
      *this, "a100-gemm",
      llvm::cl::desc("Use packed Prefill panels and register-resident GEMM"),
      llvm::cl::init(false)};
  Option<int64_t> a100GemmTileM{
      *this, "a100-gemm-tile-m",
      llvm::cl::desc("Output rows per A100 FP16 GEMM microkernel (8 or 16)"),
      llvm::cl::init(8)};

  Option<bool> fuseAttention{
      *this, "fuse-attention",
      llvm::cl::desc("Tile FP16 attention with FP32 softmax on A100"),
      llvm::cl::init(false)};
  Option<bool> patchEmbedding{
      *this, "patch-embedding",
      llvm::cl::desc("Lower non-overlapping patch projections on A100"),
      llvm::cl::init(false)};

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<IMEDialect, func::FuncDialect>();
    registry.insert<linalg::LinalgDialect>();
    registry.insert<scf::SCFDialect>();
    registry.insert<arith::ArithDialect>();
    registry.insert<memref::MemRefDialect>();
    registry.insert<cf::ControlFlowDialect>();
    registry.insert<vector::VectorDialect>();
  }

  void runOnOperation() override;
};
} // namespace

class MatmulTransposeBFastGemmLowering
    : public OpRewritePattern<linalg::MatmulOp> {
public:
  MatmulTransposeBFastGemmLowering(MLIRContext *context, StringRef shapes,
                                   bool verifyFP16)
      : OpRewritePattern(context), shapes(shapes.str()),
        verifyFP16(verifyFP16) {}

  LogicalResult matchAndRewrite(linalg::MatmulOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<linalg::MatmulTransposeBOp>(op.getOperation()) ||
        !op.hasPureBufferSemantics())
      return failure();
    Value A = op.getInputs()[0];
    Value B = op.getInputs()[1];
    Value C = op.getOutputs()[0];
    auto AType = dyn_cast<MemRefType>(A.getType());
    auto BType = dyn_cast<MemRefType>(B.getType());
    auto CType = dyn_cast<MemRefType>(C.getType());
    if (!AType || !BType || !CType || !AType.hasStaticShape() ||
        !BType.hasStaticShape() || !CType.hasStaticShape())
      return failure();
    if (AType.getRank() != 2 || BType.getRank() != 2 || CType.getRank() != 2)
      return failure();
    if (!AType.getElementType().isF16() || !BType.getElementType().isF16() ||
        !CType.getElementType().isF16())
      return failure();
    int64_t M = AType.getDimSize(0);
    int64_t K = AType.getDimSize(1);
    int64_t N = BType.getDimSize(0);
    if (BType.getDimSize(1) != K || CType.getDimSize(0) != M ||
        CType.getDimSize(1) != N)
      return failure();
    if (!canTileA100Gemm(M, K, N) || !isRowMajor2D(CType, N))
      return failure();
    if (!shapes.empty()) {
      SmallVector<StringRef> selected;
      StringRef(shapes).split(selected, ',', -1, false);
      std::string shape = std::to_string(K) + "x" + std::to_string(N);
      if (!llvm::is_contained(selected, StringRef(shape)))
        return failure();
    }
    if (verifyFP16)
      insertFP16IMECheck(rewriter, op.getLoc(), op->getParentOfType<ModuleOp>(),
                         /*a100=*/true, op->getParentOfType<func::FuncOp>());
    emitA100FastGemmF16(rewriter, op.getLoc(), A, B, C, M, K, N,
                        /*transposeB=*/true, /*useParallel=*/true);
    rewriter.eraseOp(op);
    return success();
  }

private:
  std::string shapes;
  bool verifyFP16;
};

class BatchMatmulTransposeBFastGemmLowering
    : public OpRewritePattern<linalg::BatchMatmulOp> {
public:
  BatchMatmulTransposeBFastGemmLowering(MLIRContext *context, bool verifyFP16)
      : OpRewritePattern(context), verifyFP16(verifyFP16) {}

  LogicalResult matchAndRewrite(linalg::BatchMatmulOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics() ||
        !isa<linalg::BatchMatmulTransposeBOp>(op.getOperation()))
      return failure();
    Location loc = op.getLoc();
    Value A = op.getInputs()[0];
    Value B = op.getInputs()[1];
    Value C = op.getOutputs()[0];
    auto AType = dyn_cast<MemRefType>(A.getType());
    auto BType = dyn_cast<MemRefType>(B.getType());
    auto CType = dyn_cast<MemRefType>(C.getType());
    if (!AType || !BType || !CType || !AType.hasStaticShape() ||
        !BType.hasStaticShape() || !CType.hasStaticShape())
      return failure();
    if (AType.getRank() != 3 || BType.getRank() != 3 || CType.getRank() != 3)
      return failure();
    if (!AType.getElementType().isF16() || !BType.getElementType().isF16() ||
        !CType.getElementType().isF16())
      return failure();
    int64_t Batch = AType.getDimSize(0);
    int64_t M = AType.getDimSize(1);
    int64_t K = AType.getDimSize(2);
    int64_t N = BType.getDimSize(1);
    if (BType.getDimSize(0) != Batch || BType.getDimSize(2) != K ||
        CType.getDimSize(0) != Batch || CType.getDimSize(1) != M ||
        CType.getDimSize(2) != N)
      return failure();
    if (Batch < 1 || !canTileA100Gemm(M, K, N))
      return failure();
    SmallVector<int64_t> aStrides, bStrides, cStrides;
    int64_t aOff, bOff, cOff;
    if (failed(AType.getStridesAndOffset(aStrides, aOff)) ||
        failed(BType.getStridesAndOffset(bStrides, bOff)) ||
        failed(CType.getStridesAndOffset(cStrides, cOff)))
      return failure();
    if (cStrides[1] != N || cStrides[2] != 1)
      return failure();

    if (verifyFP16)
      insertFP16IMECheck(rewriter, loc, op->getParentOfType<ModuleOp>(),
                         /*a100=*/true, op->getParentOfType<func::FuncOp>());

    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
    Value batchBound = arith::ConstantIndexOp::create(rewriter, loc, Batch);
    bool parBatch = Batch >= 8;

    auto buildSlice = [&](Value mem, MemRefType ty, ArrayRef<int64_t> strides,
                          Value bIdx) -> Value {
      auto subLayout =
          StridedLayoutAttr::get(rewriter.getContext(), ShapedType::kDynamic,
                                 ArrayRef<int64_t>{strides[1], strides[2]});
      auto subType =
          MemRefType::get({ty.getDimSize(1), ty.getDimSize(2)},
                          ty.getElementType(), subLayout, ty.getMemorySpace());
      return memref::SubViewOp::create(
          rewriter, loc, subType, mem,
          ArrayRef<OpFoldResult>{bIdx, rewriter.getIndexAttr(0),
                                 rewriter.getIndexAttr(0)},
          ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1),
                                 rewriter.getIndexAttr(ty.getDimSize(1)),
                                 rewriter.getIndexAttr(ty.getDimSize(2))},
          ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1),
                                 rewriter.getIndexAttr(1),
                                 rewriter.getIndexAttr(1)});
    };

    Operation *batchOp = nullptr;
    Value bIdx;
    if (parBatch) {
      auto par =
          scf::ParallelOp::create(rewriter, loc, ValueRange{c0},
                                  ValueRange{batchBound}, ValueRange{c1});
      rewriter.setInsertionPointToStart(par.getBody());
      bIdx = par.getInductionVars()[0];
      batchOp = par;
    } else {
      auto loop = scf::ForOp::create(rewriter, loc, c0, batchBound, c1);
      rewriter.setInsertionPointToStart(loop.getBody());
      bIdx = loop.getInductionVar();
      batchOp = loop;
    }

    Value subA = buildSlice(A, AType, aStrides, bIdx);
    Value subB = buildSlice(B, BType, bStrides, bIdx);
    Value subC = buildSlice(C, CType, cStrides, bIdx);
    emitA100FastGemmF16(rewriter, loc, subA, subB, subC, M, K, N,
                        /*transposeB=*/true, /*useParallel=*/!parBatch);
    rewriter.setInsertionPointAfter(batchOp);
    rewriter.eraseOp(op);
    return success();
  }

private:
  bool verifyFP16;
};

class Conv1dNcwFcwToIMELowering
    : public OpRewritePattern<linalg::Conv1DNcwFcwOp> {
public:
  Conv1dNcwFcwToIMELowering(MLIRContext *context, bool verifyFP16)
      : OpRewritePattern(context), verifyFP16(verifyFP16) {}

  LogicalResult matchAndRewrite(linalg::Conv1DNcwFcwOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics())
      return failure();
    auto stridesAttr = op.getStrides();
    auto dilationsAttr = op.getDilations();
    int64_t stride = stridesAttr.getValues<APInt>()[0].getSExtValue();
    int64_t dilation = dilationsAttr.getValues<APInt>()[0].getSExtValue();
    if (dilation != 1 || stride < 1)
      return failure();

    Value input = op.getInputs()[0];
    Value filter = op.getInputs()[1];
    Value output = op.getOutputs()[0];
    auto inTy = dyn_cast<MemRefType>(input.getType());
    auto fltTy = dyn_cast<MemRefType>(filter.getType());
    auto outTy = dyn_cast<MemRefType>(output.getType());
    if (!inTy || !fltTy || !outTy || !inTy.hasStaticShape() ||
        !fltTy.hasStaticShape() || !outTy.hasStaticShape())
      return failure();
    if (!inTy.getElementType().isF16() || !fltTy.getElementType().isF16() ||
        !outTy.getElementType().isF16())
      return failure();
    int64_t N = inTy.getDimSize(0);
    int64_t IC = inTy.getDimSize(1);
    int64_t OC = fltTy.getDimSize(0);
    int64_t KW = fltTy.getDimSize(2);
    int64_t OW = outTy.getDimSize(2);
    int64_t K = IC * KW;
    if (N != 1 || fltTy.getDimSize(1) != IC || outTy.getDimSize(0) != 1 ||
        outTy.getDimSize(1) != OC || !canTileA100Gemm(OW, K, OC))
      return failure();

    Location loc = op.getLoc();
    if (verifyFP16)
      insertFP16IMECheck(rewriter, loc, op->getParentOfType<ModuleOp>(),
                         /*a100=*/true, op->getParentOfType<func::FuncOp>());

    Type f16Ty = rewriter.getF16Type();
    auto index = [&](int64_t v) -> Value {
      return arith::ConstantIndexOp::create(rewriter, loc, v);
    };
    Value c0 = index(0), c1 = index(1), cKW = index(KW),
          cStride = index(stride);
    Value cIC = index(IC), cOC = index(OC), cOW = index(OW);

    // 1. Build im2col[OW, IC * KW] in parallel over OW.
    Value im2col =
        memref::AllocOp::create(rewriter, loc, MemRefType::get({OW, K}, f16Ty));
    auto im2colPar = scf::ParallelOp::create(rewriter, loc, ValueRange{c0},
                                             ValueRange{cOW}, ValueRange{c1});
    rewriter.setInsertionPointToStart(im2colPar.getBody());
    Value ow = im2colPar.getInductionVars()[0];
    Value inBase = arith::MulIOp::create(rewriter, loc, ow, cStride);
    auto icLoop = scf::ForOp::create(rewriter, loc, c0, cIC, c1);
    rewriter.setInsertionPointToStart(icLoop.getBody());
    Value ic = icLoop.getInductionVar();
    Value kBase = arith::MulIOp::create(rewriter, loc, ic, cKW);
    for (int64_t kw = 0; kw < KW; ++kw) {
      Value kwVal = index(kw);
      Value iw = arith::AddIOp::create(rewriter, loc, inBase, kwVal);
      Value kIdx = arith::AddIOp::create(rewriter, loc, kBase, kwVal);
      Value v =
          memref::LoadOp::create(rewriter, loc, input, ValueRange{c0, ic, iw});
      memref::StoreOp::create(rewriter, loc, v, im2col, ValueRange{ow, kIdx});
    }
    rewriter.setInsertionPointAfter(im2colPar);

    // 2. Pack filter[OC, IC, KW] into contiguous W2d[OC, IC * KW] in parallel.
    Value W2d =
        memref::AllocOp::create(rewriter, loc, MemRefType::get({OC, K}, f16Ty));
    auto wPar = scf::ParallelOp::create(rewriter, loc, ValueRange{c0},
                                        ValueRange{cOC}, ValueRange{c1});
    rewriter.setInsertionPointToStart(wPar.getBody());
    Value ocW = wPar.getInductionVars()[0];
    auto wIcLoop = scf::ForOp::create(rewriter, loc, c0, cIC, c1);
    rewriter.setInsertionPointToStart(wIcLoop.getBody());
    Value icW = wIcLoop.getInductionVar();
    Value kBaseW = arith::MulIOp::create(rewriter, loc, icW, cKW);
    for (int64_t kw = 0; kw < KW; ++kw) {
      Value kwVal = index(kw);
      Value kIdx = arith::AddIOp::create(rewriter, loc, kBaseW, kwVal);
      Value v = memref::LoadOp::create(rewriter, loc, filter,
                                       ValueRange{ocW, icW, kwVal});
      memref::StoreOp::create(rewriter, loc, v, W2d, ValueRange{ocW, kIdx});
    }
    rewriter.setInsertionPointAfter(wPar);

    // 3. Allocate and zero-fill Y2d[OW, OC].
    Value Y2d = memref::AllocOp::create(rewriter, loc,
                                        MemRefType::get({OW, OC}, f16Ty));
    Value zeroF16 = arith::ConstantOp::create(rewriter, loc, f16Ty,
                                              rewriter.getZeroAttr(f16Ty));
    auto zPar = scf::ParallelOp::create(rewriter, loc, ValueRange{c0},
                                        ValueRange{cOW}, ValueRange{c1});
    rewriter.setInsertionPointToStart(zPar.getBody());
    Value owZ = zPar.getInductionVars()[0];
    if (OC % 32 == 0) {
      auto zVecTy = VectorType::get({32}, f16Ty);
      Value zVec = vector::BroadcastOp::create(rewriter, loc, zVecTy, zeroF16);
      auto zCol = scf::ForOp::create(rewriter, loc, c0, cOC, index(32));
      rewriter.setInsertionPointToStart(zCol.getBody());
      vector::StoreOp::create(rewriter, loc, zVec, Y2d,
                              ValueRange{owZ, zCol.getInductionVar()});
    } else {
      auto zCol = scf::ForOp::create(rewriter, loc, c0, cOC, c1);
      rewriter.setInsertionPointToStart(zCol.getBody());
      memref::StoreOp::create(rewriter, loc, zeroF16, Y2d,
                              ValueRange{owZ, zCol.getInductionVar()});
    }
    rewriter.setInsertionPointAfter(zPar);

    // 4. Compute Y2d[OW, OC] = im2col[OW, K] * W2d[OC, K]^T using A100 IME.
    emitA100FastGemmF16(rewriter, loc, im2col, W2d, Y2d, OW, K, OC,
                        /*transposeB=*/true, /*useParallel=*/true);

    // 5. Accumulate Y2d[ow, oc] into output[0, oc, ow] in parallel over OC.
    auto outPar = scf::ParallelOp::create(rewriter, loc, ValueRange{c0},
                                          ValueRange{cOC}, ValueRange{c1});
    rewriter.setInsertionPointToStart(outPar.getBody());
    Value ocO = outPar.getInductionVars()[0];
    auto owLoop = scf::ForOp::create(rewriter, loc, c0, cOW, c1);
    rewriter.setInsertionPointToStart(owLoop.getBody());
    Value owO = owLoop.getInductionVar();
    Value yVal =
        memref::LoadOp::create(rewriter, loc, Y2d, ValueRange{owO, ocO});
    Value curVal =
        memref::LoadOp::create(rewriter, loc, output, ValueRange{c0, ocO, owO});
    Value sumVal = arith::AddFOp::create(rewriter, loc, curVal, yVal);
    memref::StoreOp::create(rewriter, loc, sumVal, output,
                            ValueRange{c0, ocO, owO});
    rewriter.setInsertionPointAfter(outPar);

    memref::DeallocOp::create(rewriter, loc, Y2d);
    memref::DeallocOp::create(rewriter, loc, W2d);
    memref::DeallocOp::create(rewriter, loc, im2col);
    rewriter.eraseOp(op);
    return success();
  }

private:
  bool verifyFP16;
};

static void rewritePatchEmbeddingConvs(ModuleOp module, bool verifyFP16) {
  SmallVector<linalg::Conv2DNhwcFhwcOp> convs;
  module.walk([&](linalg::Conv2DNhwcFhwcOp conv) { convs.push_back(conv); });
  IRRewriter rewriter(module.getContext());

  for (linalg::Conv2DNhwcFhwcOp conv : convs) {
    if (conv.getNumDpsInputs() != 2 || conv.getNumDpsInits() != 1)
      continue;
    Value input = conv.getInputs()[0];
    Value filter = conv.getInputs()[1];
    Value output = conv.getOutputs()[0];
    auto inTy = dyn_cast<MemRefType>(input.getType());
    auto filTy = dyn_cast<MemRefType>(filter.getType());
    auto outTy = dyn_cast<MemRefType>(output.getType());
    if (!inTy || !filTy || !outTy || !inTy.hasStaticShape() ||
        !filTy.hasStaticShape() || !outTy.hasStaticShape() ||
        inTy.getRank() != 4 || filTy.getRank() != 4 || outTy.getRank() != 4 ||
        !inTy.getElementType().isF16() || !filTy.getElementType().isF16() ||
        !outTy.getElementType().isF16() || !inTy.getLayout().isIdentity() ||
        !filTy.getLayout().isIdentity() || !outTy.getLayout().isIdentity())
      continue;

    int64_t M = inTy.getDimSize(0), H = inTy.getDimSize(1),
            W = inTy.getDimSize(2), C = inTy.getDimSize(3);
    int64_t N = filTy.getDimSize(0), KH = filTy.getDimSize(1),
            KW = filTy.getDimSize(2), FC = filTy.getDimSize(3);
    if (H <= 0 || W <= 0 || C <= 0 || H != KH || W != KW || C != FC ||
        outTy.getDimSize(0) != M || outTy.getDimSize(1) != 1 ||
        outTy.getDimSize(2) != 1 || outTy.getDimSize(3) != N || M < 8 ||
        M % 8 != 0 || N < 32 || N % 32 != 0)
      continue;

    auto strides = conv.getStrides();
    auto dilations = conv.getDilations();
    if (!strides || !dilations)
      continue;
    SmallVector<int64_t> strideVals(strides.getValues<int64_t>());
    SmallVector<int64_t> dilVals(dilations.getValues<int64_t>());
    if (strideVals != SmallVector<int64_t>{H, W} ||
        dilVals != SmallVector<int64_t>{1, 1})
      continue;

    Location loc = conv.getLoc();
    rewriter.setInsertionPoint(conv);
    if (verifyFP16)
      insertFP16IMECheck(rewriter, loc, module, /*a100=*/true,
                         conv->getParentOfType<func::FuncOp>());

    int64_t K = H * W * C;
    int64_t completeK = (K / 8) * 8;
    int64_t paddedK = ((K + 7) / 8) * 8;
    Type f16 = rewriter.getF16Type();
    auto index = [&](int64_t v) -> Value {
      return arith::ConstantIndexOp::create(rewriter, loc, v);
    };
    Value c0 = index(0), c1 = index(1), c8 = index(8), c32 = index(32);
    Value boundM = index(M), boundN = index(N), boundPaddedK = index(paddedK);
    Value zeroF16 = arith::ConstantOp::create(rewriter, loc, f16,
                                              rewriter.getFloatAttr(f16, 0.0));

    SmallVector<ReassociationIndices> reassoc = {{0}, {1, 2, 3}};
    Value A2D = memref::CollapseShapeOp::create(rewriter, loc, input, reassoc);
    Value F2D = memref::CollapseShapeOp::create(rewriter, loc, filter, reassoc);
    Value C2D = memref::CollapseShapeOp::create(rewriter, loc, output, reassoc);

    Value packedA = memref::AllocOp::create(
        rewriter, loc, MemRefType::get({M * paddedK}, f16));
    auto packRows = scf::ParallelOp::create(rewriter, loc, ValueRange{c0},
                                            ValueRange{boundM}, ValueRange{c8});
    {
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(packRows.getBody());
      Value row = packRows.getInductionVars()[0];
      Value rowBase = arith::MulIOp::create(rewriter, loc, row, boundPaddedK);
      if (completeK > 0) {
        Value vCompleteK = index(completeK);
        auto packK = scf::ForOp::create(rewriter, loc, c0, vCompleteK, c8);
        rewriter.setInsertionPointToStart(packK.getBody());
        Value kb = packK.getInductionVar();
        Value blk = arith::AddIOp::create(
            rewriter, loc, arith::MulIOp::create(rewriter, loc, kb, c8),
            rowBase);
        auto packRow = scf::ForOp::create(rewriter, loc, c0, c8, c1);
        rewriter.setInsertionPointToStart(packRow.getBody());
        Value r = packRow.getInductionVar();
        Value srcRow = arith::AddIOp::create(rewriter, loc, row, r);
        Value dstOff = arith::AddIOp::create(
            rewriter, loc, arith::MulIOp::create(rewriter, loc, r, c8), blk);
        Value vec =
            vector::LoadOp::create(rewriter, loc, VectorType::get({8}, f16),
                                   A2D, ValueRange{srcRow, kb});
        vector::StoreOp::create(rewriter, loc, vec, packedA,
                                ValueRange{dstOff});
      }
      if (completeK < K) {
        rewriter.setInsertionPoint(packRows.getBody()->getTerminator());
        Value blk = arith::AddIOp::create(
            rewriter, loc,
            arith::MulIOp::create(rewriter, loc, index(completeK), c8),
            rowBase);
        Value remK = index(K - completeK);
        Value vCompleteK = index(completeK);
        auto tailR = scf::ForOp::create(rewriter, loc, c0, c8, c1);
        rewriter.setInsertionPointToStart(tailR.getBody());
        Value r = tailR.getInductionVar();
        Value srcRow = arith::AddIOp::create(rewriter, loc, row, r);
        Value rowOff = arith::AddIOp::create(
            rewriter, loc, arith::MulIOp::create(rewriter, loc, r, c8), blk);
        auto tailK = scf::ForOp::create(rewriter, loc, c0, c8, c1);
        rewriter.setInsertionPointToStart(tailK.getBody());
        Value ko = tailK.getInductionVar();
        Value inBound = arith::CmpIOp::create(
            rewriter, loc, arith::CmpIPredicate::ult, ko, remK);
        auto ifOp = scf::IfOp::create(rewriter, loc, f16, inBound, true);
        rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
        Value srcK = arith::AddIOp::create(rewriter, loc, vCompleteK, ko);
        Value v = memref::LoadOp::create(rewriter, loc, A2D,
                                         ValueRange{srcRow, srcK});
        scf::YieldOp::create(rewriter, loc, v);
        rewriter.setInsertionPointToStart(&ifOp.getElseRegion().front());
        scf::YieldOp::create(rewriter, loc, zeroF16);
        rewriter.setInsertionPointAfter(ifOp);
        Value dstOff = arith::AddIOp::create(rewriter, loc, rowOff, ko);
        memref::StoreOp::create(rewriter, loc, ifOp.getResult(0), packedA,
                                ValueRange{dstOff});
      }
    }

    auto columns = scf::ParallelOp::create(rewriter, loc, ValueRange{c0},
                                           ValueRange{boundN}, ValueRange{c32});
    {
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(columns.getBody());
      Value col = columns.getInductionVars()[0];
      Value packedB = memref::AllocOp::create(
          rewriter, loc, MemRefType::get({paddedK * 32}, f16));
      if (completeK > 0) {
        OpFoldResult idx0 = rewriter.getIndexAttr(0);
        OpFoldResult idx1 = rewriter.getIndexAttr(1);
        Value fSub = memref::SubViewOp::create(
            rewriter, loc, F2D, SmallVector<OpFoldResult>{idx0, idx0},
            SmallVector<OpFoldResult>{rewriter.getIndexAttr(N),
                                      rewriter.getIndexAttr(completeK)},
            SmallVector<OpFoldResult>{idx1, idx1});
        Value fTrans = memref::TransposeOp::create(
            rewriter, loc, fSub,
            AffineMapAttr::get(AffineMap::getPermutationMap(
                ArrayRef<unsigned>{1, 0}, rewriter.getContext())));
        Value pbSub = memref::SubViewOp::create(
            rewriter, loc, packedB, SmallVector<OpFoldResult>{idx0},
            SmallVector<OpFoldResult>{rewriter.getIndexAttr(completeK * 32)},
            SmallVector<OpFoldResult>{idx1});
        PackBF16Op::create(rewriter, loc, pbSub, fTrans, col,
                           rewriter.getI64IntegerAttr(completeK));
      }
      if (completeK < K) {
        Value tailOff = index(completeK * 32);
        Value remK = index(K - completeK);
        Value vCompleteK = index(completeK);
        auto tailC = scf::ForOp::create(rewriter, loc, c0, c32, c1);
        rewriter.setInsertionPointToStart(tailC.getBody());
        Value c = tailC.getInductionVar();
        Value srcCol = arith::AddIOp::create(rewriter, loc, col, c);
        Value colOff =
            arith::AddIOp::create(rewriter, loc, tailOff,
                                  arith::MulIOp::create(rewriter, loc, c, c8));
        auto tailK = scf::ForOp::create(rewriter, loc, c0, c8, c1);
        rewriter.setInsertionPointToStart(tailK.getBody());
        Value ko = tailK.getInductionVar();
        Value inBound = arith::CmpIOp::create(
            rewriter, loc, arith::CmpIPredicate::ult, ko, remK);
        auto ifOp = scf::IfOp::create(rewriter, loc, f16, inBound, true);
        rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
        Value srcK = arith::AddIOp::create(rewriter, loc, vCompleteK, ko);
        Value v = memref::LoadOp::create(rewriter, loc, F2D,
                                         ValueRange{srcCol, srcK});
        scf::YieldOp::create(rewriter, loc, v);
        rewriter.setInsertionPointToStart(&ifOp.getElseRegion().front());
        scf::YieldOp::create(rewriter, loc, zeroF16);
        rewriter.setInsertionPointAfter(ifOp);
        Value dstOff = arith::AddIOp::create(rewriter, loc, colOff, ko);
        memref::StoreOp::create(rewriter, loc, ifOp.getResult(0), packedB,
                                ValueRange{dstOff});
      }
      rewriter.setInsertionPoint(columns.getBody()->getTerminator());
      auto rows = scf::ForOp::create(rewriter, loc, c0, boundM, c8);
      rewriter.setInsertionPointToStart(rows.getBody());
      GemmF16Op::create(
          rewriter, loc, C2D, packedA, packedB, rows.getInductionVar(), col,
          rewriter.getI64IntegerAttr(paddedK), rewriter.getI64IntegerAttr(N));
      rewriter.setInsertionPointAfter(rows);
      memref::DeallocOp::create(rewriter, loc, packedB);
    }
    memref::DeallocOp::create(rewriter, loc, packedA);
    rewriter.eraseOp(conv);
  }
}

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
  if (kBlock < 0 || kBlock % 8 || (kBlock && !a100Gemm)) {
    module.emitError(
        "gemm-k-block requires a100-gemm and a nonnegative multiple of 8");
    return signalPassFailure();
  }
  if (doubleBuffer && !kBlock) {
    module.emitError("gemm-double-buffer requires gemm-k-block");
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
  // Paired 16-row tiles apply only to the full-K row-major F16 GEMM path;
  // default tile_m=8 preserves existing 8x32 and any K-blocked schedules.
  if (a100GemmTileM != 8 && (a100GemmTileM != 16 || !a100Gemm)) {
    module.emitError("a100-gemm-tile-m must be 8, or 16 with a100-gemm");
    return signalPassFailure();
  }
  if (a100Gemm && matmulShapes.empty()) {
    if (patchEmbedding)
      rewritePatchEmbeddingConvs(module, verifyFP16);
    if (fuseAttention)
      ime_lowering::rewriteTiledAttention(module, verifyFP16);
  }
  patterns.add<MatmulToIMELowering>(context, k3, matmulShapes, packedVectorSize,
                                    parallelTiles, verifyFP16, a100FP16,
                                    a100Gemv, a100Gemm, gemmPanelWidth,
                                    a100GemmTileM, kBlock, doubleBuffer);
  if (a100Gemm) {
    patterns.add<MatmulTransposeBFastGemmLowering>(context, matmulShapes,
                                                   verifyFP16);
    if (matmulShapes.empty()) {
      patterns.add<BatchMatmulTransposeBFastGemmLowering,
                   Conv1dNcwFcwToIMELowering>(context, verifyFP16);
    }
  }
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
    return signalPassFailure();
  }
  WalkResult packedWeights = module.walk([](linalg::UnPackOp op) {
    if (!op->hasAttr(prepackedGemmBAttr))
      return WalkResult::advance();
    op.emitError("A100 Prefill packed weight requires a compatible IME GEMM");
    return WalkResult::interrupt();
  });
  if (packedWeights.wasInterrupted())
    signalPassFailure();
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

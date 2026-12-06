//===- GemmLowering.cpp - Lower GEMM to RVV microkernel calls -------------===//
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
// Converts matmul to RVUK, selects an RVV microkernel, and emits the call.
//
//===----------------------------------------------------------------------===//

#include "RVUK/RVUK.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
#include <limits>

using namespace mlir;
using namespace buddy::rvuk;
namespace buddy::rvuk {
void registerGemmFusion();
bool supportsDenseCall(GemmOp op);
bool denseBTransposed(GemmOp op);
void emitDenseSchedule(GemmOp op, bool transposed, bool parallel);
} // namespace buddy::rvuk

namespace {
struct ConvertMatmul : PassWrapper<ConvertMatmul, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertMatmul)
  ConvertMatmul() = default;
  ConvertMatmul(const ConvertMatmul &other) : PassWrapper(other) {}
  Option<bool> allowContract{*this, "allow-fp-contract", llvm::cl::init(false)};
  StringRef getArgument() const final { return "convert-matmul-to-rvuk"; }
  void getDependentDialects(DialectRegistry &r) const final {
    r.insert<RVUKDialect>();
  }
  void runOnOperation() final {
    if (!allowContract)
      return;
    getOperation().walk([](linalg::MatmulOp op) {
      if (!op.isDefaultIndexingMaps(op.getIndexingMaps()))
        return;
      auto a = op.getDpsInputs()[0], b = op.getDpsInputs()[1],
           d = op.getDpsInits()[0];
      auto in = getElementTypeOrSelf(a), out = getElementTypeOrSelf(d);
      if (!(in.isF16() || in.isF32()) || in != getElementTypeOrSelf(b) ||
          !(in == out || (in.isF16() && out.isF32())))
        return;
      OpBuilder builder(op);
      auto num =
          GemmNumericsAttr::get(op.getContext(),
                                in == out ? GemmArithmetic::OrderedFma
                                          : GemmArithmetic::OrderedWideningFma,
                                out, out);
      // linalg.matmul accumulates into its initial value, even when its storage
      // happens to be the same as the output buffer.
      auto gemm = GemmOp::create(
          builder, op.getLoc(),
          op->getResultTypes().empty() ? Type() : d.getType(), a, b, d, d,
          Value(), Value(), Value(), Value(), Value(), StringAttr(), false,
          false, num, GemmBiasAxisAttr(), GemmMode::InitialC);
      op->replaceAllUsesWith(gemm->getResults());
      op.erase();
    });
  }
};

struct Matrix {
  Value data, rows, cols, stride;
};
Matrix unpack(OpBuilder &b, Location loc, Value value, unsigned strideDim = 0) {
  auto type = cast<MemRefType>(value.getType());
  auto meta = memref::ExtractStridedMetadataOp::create(b, loc, value);
  auto size = [&](Value idx) -> Value {
    return arith::IndexCastOp::create(b, loc, b.getI64Type(), idx);
  };
  auto ptr = LLVM::LLVMPointerType::get(b.getContext());
  Value aligned = memref::ExtractAlignedPointerAsIndexOp::create(b, loc, value);
  Value base = LLVM::IntToPtrOp::create(b, loc, ptr, size(aligned));
  Value data =
      LLVM::GEPOp::create(b, loc, ptr, type.getElementType(), base,
                          ArrayRef<LLVM::GEPArg>{size(meta.getOffset())});
  return {data, size(meta.getSizes()[0]), size(meta.getSizes()[1]),
          size(meta.getStrides()[strideDim])};
}

bool unitStride(Value v, unsigned axis = 1) {
  auto ty = dyn_cast<MemRefType>(v.getType());
  SmallVector<int64_t> strides;
  int64_t offset;
  return ty && !ty.getMemorySpace() &&
         succeeded(ty.getStridesAndOffset(strides, offset)) &&
         strides[axis] == 1;
}

LogicalResult verifyRvvGemm(GemmOp op) {
  if (op.getMode() != GemmMode::InitialC || op.getBias() || op.getClampMin() ||
      op.getClampMax() || op.getAlpha() || op.getBeta())
    return op.emitOpError(
        "RVV GEMM supports initial_c without bias, clamp, alpha or beta");
  Type input = getElementTypeOrSelf(op.getA());
  if (!(input.isF16() || input.isF32()) ||
      input != getElementTypeOrSelf(op.getB()))
    return op.emitOpError("RVV GEMM requires homogeneous FP16 or FP32 inputs");
  return success();
}

// The signature includes storage, accumulator precision and layout. Packing
// and the destination conversion are implementation choices of a variant.
StringRef plainVariant(GemmOp op) {
  if (!unitStride(op.getA()) || !unitStride(op.getD()) ||
      (op.getC() && !unitStride(op.getC())))
    return {};
  bool nt = !unitStride(op.getB());
  if (nt && !unitStride(op.getB(), 0))
    return {};
  auto a = cast<MemRefType>(op.getA().getType());
  auto d = op.getD().getType();
  int64_t m = a.getDimSize(0), k = a.getDimSize(1), n = d.getDimSize(1);
  if ((d.getElementType().isF32() ||
       op.getNumericsAttr().getAccumulatorType().isF32()) &&
      m >= 8 && n >= 16 && k >= 64 && m <= 512 && n <= 512 && k <= 1024) {
    if (d.getElementType().isF16())
      return "gemm_1xnbias_clamp_f16_f16p_f16p_8x1vl_f32acc_rvv";
    return a.getElementType().isF32()
               ? "gemm_1xnbias_clamp_f32_f32p_f32p_8x3vl_rvv"
               : "gemm_1xnbias_clamp_f32_f32p_f16p_8x1vl_rvv";
  }
  if (m == 1 && n > 1 && a.getElementType().isF32())
    return nt ? "gemm_1xnbias_clamp_f32_f32_f32_8x3vl_rvv"
              : "gemm_1xnbias_clamp_f32_f32_f32_2x8vl_rvv";
  if (getElementTypeOrSelf(op.getA()).isF32())
    return nt ? "gemm_1xnbias_clamp_f32_f32_f32t_8x3vl_rvv"
              : "gemm_1xnbias_clamp_f32_f32_f32_8x3vl_rvv";
  if (op.getD().getType().getElementType().isF32())
    return "gemm_1xnbias_clamp_f32_f32_f16t_8x1vl_rvv";
  if (op.getNumericsAttr().getAccumulatorType().isF32())
    return nt ? "gemm_1xnbias_clamp_f16_f16_f16t_8x1vl_f32acc_rvv"
              : "gemm_1xnbias_clamp_f16_f16_f16_8x1vl_f32acc_rvv";
  return nt ? "gemm_1xnbias_clamp_f16_f16_f16t_8x3vl_rvv"
            : "gemm_1xnbias_clamp_f16_f16_f16_8x3vl_rvv";
}

StringRef denseVariant(GemmOp op) {
  if (!supportsDenseCall(op))
    return {};
  if (op.getD().getType().getDimSize(0) == 1) {
    if (getElementTypeOrSelf(op.getA()).isF32())
      return denseBTransposed(op) ? "gemm_1xnbias_clamp_f32_f32_f32_8x3vl_rvv"
                                  : "gemm_1xnbias_clamp_f32_f32_f32_2x8vl_rvv";
    return denseBTransposed(op)
               ? "gemm_1xnbias_clamp_f16_f16_f16t_8x1vl_f32acc_rvv"
               : "gemm_1xnbias_clamp_f16_f16_f16_8x1vl_f32acc_rvv";
  }
  return getElementTypeOrSelf(op.getA()).isF32()
             ? "gemm_1xnbias_clamp_f32_f32p_f32p_8x3vl_rvv"
             : "gemm_1xnbias_clamp_f16_f16p_f16p_8x1vl_f32acc_rvv";
}

struct Select : PassWrapper<Select, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Select)
  Select() = default;
  Select(const Select &other) : PassWrapper(other) {}
  Option<std::string> target{*this, "execution-target", llvm::cl::init("rvv")};
  Option<std::string> pinned{*this, "gemm-variant",
                             llvm::cl::desc("Require this RVV variant")};
  StringRef getArgument() const final { return "rvuk-variant-select"; }
  void getDependentDialects(DialectRegistry &r) const final {
    r.insert<memref::MemRefDialect>();
  }
  void runOnOperation() final {
    if (target != "rvv") {
      getOperation().emitError("unsupported GEMM execution target: ") << target;
      return signalPassFailure();
    }
    auto walk = getOperation().walk([&](GemmOp op) {
      if (op.getResult()) {
        op.emitError("run bufferization before selecting a GEMM variant");
        return WalkResult::interrupt();
      }
      if (failed(verifyRvvGemm(op)))
        return WalkResult::interrupt();
      // Turn logical transposes into zero-copy views so the variant matcher
      // sees the physical strides. Only registered layouts are accepted.
      OpBuilder builder(op);
      auto transpose = [&](Value input) -> Value {
        auto map = AffineMap::getPermutationMap(ArrayRef<unsigned>{1, 0},
                                                op.getContext());
        return memref::TransposeOp::create(builder, op.getLoc(), input,
                                           AffineMapAttr::get(map));
      };
      if (op.getTransposeA()) {
        op.getAMutable().set(transpose(op.getA()));
        op.setTransposeA(false);
      }
      if (op.getTransposeB()) {
        op.getBMutable().set(transpose(op.getB()));
        op.setTransposeB(false);
      }
      auto dense = denseVariant(op), plain = plainVariant(op);
      StringRef choice =
          op.getVariant().value_or(dense.empty() ? plain : dense);
      if (!pinned.empty()) {
        if (op.getVariant() && choice != pinned.getValue()) {
          op.emitError("pinned GEMM variants disagree");
          return WalkResult::interrupt();
        }
        choice = pinned.getValue();
      }
      if (choice.empty() || (choice != dense && choice != plain)) {
        op.emitError("no compatible RVV GEMM variant for the requested layout "
                     "and precision");
        return WalkResult::interrupt();
      }
      op.setVariantAttr(StringAttr::get(op.getContext(), choice));
      return WalkResult::advance();
    });
    if (walk.wasInterrupted())
      signalPassFailure();
  }
};

LogicalResult emitPlainCall(GemmOp op, StringRef symbol) {
  OpBuilder b(op);
  auto loc = op.getLoc();
  bool nt = !unitStride(op.getB());
  Matrix a = unpack(b, loc, op.getA()),
         rhs = unpack(b, loc, op.getB(), nt ? 1 : 0),
         d = unpack(b, loc, op.getD());
  // Some public microkernels preload A/B even for an empty reduction.
  // Preserve initial_c and positive zero without touching the inputs.
  Value zero = arith::ConstantIntOp::create(b, loc, 0, 64);
  std::optional<OpBuilder::InsertionGuard> endNonempty;
  auto aType = cast<MemRefType>(op.getA().getType());
  if (aType.isDynamicDim(1) || aType.getDimSize(1) == 0) {
    Value nonempty =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, a.cols, zero);
    auto guard = scf::IfOp::create(b, loc, nonempty, true);
    endNonempty.emplace(b);
    b.setInsertionPointToStart(&guard.getElseRegion().front());
    if (Value c = op.getC()) {
      if (c != op.getD())
        memref::CopyOp::create(b, loc, c, op.getD());
    } else {
      Value value = arith::ConstantOp::create(
          b, loc, b.getFloatAttr(op.getD().getType().getElementType(), 0.0));
      linalg::FillOp::create(b, loc, ValueRange{value}, ValueRange{op.getD()});
    }
    b.setInsertionPointToStart(&guard.getThenRegion().front());
  }
  bool packed = symbol.contains("_f32p_") || symbol.contains("_f16p_");
  // The mixed torq-tile ABI takes FP32 A and a physically transposed FP16 B.
  // Widening an FP16 operand to FP32 is exact, including between K tiles.
  SmallVector<Value> temporaries;
  if (getElementTypeOrSelf(op.getA()).isF16() &&
      op.getD().getType().getElementType().isF32()) {
    Value z = arith::ConstantIndexOp::create(b, loc, 0),
          one = arith::ConstantIndexOp::create(b, loc, 1);
    auto stage = [&](Value src, bool transpose) {
      Value rows = memref::DimOp::create(b, loc, src, 0),
            cols = memref::DimOp::create(b, loc, src, 1);
      auto type = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic},
                                  transpose ? b.getF16Type() : b.getF32Type());
      Value tmp = memref::AllocOp::create(
          b, loc, type,
          ValueRange{transpose ? cols : rows, transpose ? rows : cols});
      temporaries.push_back(tmp);
      {
        OpBuilder::InsertionGuard guard(b);
        auto x = scf::ForOp::create(b, loc, z, rows, one);
        b.setInsertionPointToStart(x.getBody());
        auto y = scf::ForOp::create(b, loc, z, cols, one);
        b.setInsertionPointToStart(y.getBody());
        Value i = x.getInductionVar(), j = y.getInductionVar();
        Value v = memref::LoadOp::create(b, loc, src, ValueRange{i, j});
        if (!transpose)
          v = arith::ExtFOp::create(b, loc, b.getF32Type(), v,
                                    arith::FastMathFlagsAttr());
        memref::StoreOp::create(
            b, loc, v, tmp, ValueRange{transpose ? j : i, transpose ? i : j});
      }
      return unpack(b, loc, tmp);
    };
    a = stage(op.getA(), false);
    if (!nt && !packed)
      rhs = stage(op.getB(), true);
  }
  if (packed) {
    auto pack = [&](StringRef prefix, Matrix source, int64_t extent, Type elem,
                    Value count) {
      int64_t k = aType.getDimSize(1);
      auto type = MemRefType::get({extent, k}, elem);
      Value buffer = memref::AllocOp::create(b, loc, type);
      temporaries.push_back(buffer);
      Value data = unpack(b, loc, buffer).data;
      auto name = (prefix + *op.getVariant()).str();
      SmallVector<Value> args{count, a.cols,      source.stride, a.cols,
                              zero,  source.data, data};
      auto module = op->getParentOfType<ModuleOp>();
      if (!module.lookupSymbol(name)) {
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(module.getBody());
        func::FuncOp::create(b, loc, name,
                             b.getFunctionType(ValueRange(args).getTypes(), {}))
            .setPrivate();
      }
      func::CallOp::create(b, loc, name, TypeRange{}, args);
      return data;
    };
    a.data = pack("tqt_run_a_pack_", a, aType.getDimSize(0),
                  op.getD().getType().getElementType(), d.rows);
    rhs.data =
        pack(nt ? "tqt_run_bt_pack_" : "tqt_run_b_pack_", rhs,
             op.getD().getType().getDimSize(1), aType.getElementType(), d.cols);
    a.stride = rhs.stride = a.cols;
  }
  Value null = LLVM::ZeroOp::create(b, loc, d.data.getType());
  Value residual = null, ldc = zero;
  if (auto c = op.getC()) {
    Matrix cm = c == op.getD() ? d : unpack(b, loc, c);
    residual = cm.data;
    ldc = cm.stride;
  }
  auto out = cast<FloatType>(op.getD().getType().getElementType());
  double inf = std::numeric_limits<double>::infinity();
  auto limit = [&](double v) -> Value {
    return arith::ConstantOp::create(b, loc, b.getFloatAttr(out, v));
  };
  SmallVector<Value> args{d.rows,   d.cols,   a.cols,      a.data,
                          a.stride, zero,     rhs.data,    rhs.stride,
                          zero,     residual, ldc,         d.data,
                          d.stride, null,     limit(-inf), limit(inf)};
  if (aType.getDimSize(0) == 1 && op.getD().getType().getDimSize(1) > 1 &&
      aType.getElementType().isF32() && nt) {
    // Each output column is a dot of two contiguous vectors. Evaluate
    // (A B^T)^T as B A^T, including the incoming row of accumulators.
    Value one = arith::ConstantIntOp::create(b, loc, 1, 64);
    args = {d.cols, one,  a.cols,      rhs.data,  rhs.stride, zero,
            a.data, one,  zero,        residual,  one,        d.data,
            one,    null, limit(-inf), limit(inf)};
  }
  auto abi = b.getFunctionType(ValueRange(args).getTypes(), {});
  auto module = op->getParentOfType<ModuleOp>();
  if (auto *existing = module.lookupSymbol(symbol)) {
    auto fn = dyn_cast<func::FuncOp>(existing);
    if (!fn || fn.getFunctionType() != abi)
      return op.emitError("incompatible declaration for ") << symbol;
  } else {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(module.getBody());
    func::FuncOp::create(b, loc, symbol, abi).setPrivate();
  }
  func::CallOp::create(b, loc, symbol, TypeRange{}, args);
  for (Value temp : temporaries)
    memref::DeallocOp::create(b, loc, temp);
  endNonempty.reset();
  op.erase();
  return success();
}
struct Lower : PassWrapper<Lower, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Lower)
  Lower() = default;
  Lower(const Lower &other) : PassWrapper(other) {}
  Option<bool> parallel{*this, "parallel", llvm::cl::init(false)};
  StringRef getArgument() const final { return "convert-rvuk-to-call"; }
  void getDependentDialects(DialectRegistry &r) const final {
    r.insert<arith::ArithDialect, func::FuncDialect, LLVM::LLVMDialect,
             memref::MemRefDialect, scf::SCFDialect, linalg::LinalgDialect>();
  }
  void runOnOperation() final {
    auto walk = getOperation().walk([&](GemmOp op) {
      auto variant = op.getVariant();
      if (!variant || variant->empty() || op.getResult() ||
          op.getTransposeA() || op.getTransposeB()) {
        op.emitError(
            "select a buffer GEMM variant before converting to a call");
        return WalkResult::interrupt();
      }
      if (failed(verifyRvvGemm(op)))
        return WalkResult::interrupt();
      std::string symbol = ("tqt_run_" + *variant).str();
      LogicalResult lowered = failure();
      if (*variant == denseVariant(op)) {
        emitDenseSchedule(op, denseBTransposed(op), parallel);
        lowered = success();
      } else if (*variant == plainVariant(op))
        lowered = emitPlainCall(op, symbol);
      else
        op.emitError("incompatible selected GEMM variant");
      return failed(lowered) ? WalkResult::interrupt() : WalkResult::advance();
    });
    if (walk.wasInterrupted())
      signalPassFailure();
  }
};
} // namespace
void buddy::rvuk::registerGemmPasses() {
  registerGemmFusion();
  PassRegistration<ConvertMatmul>();
  PassRegistration<Select>();
  PassRegistration<Lower>();
}

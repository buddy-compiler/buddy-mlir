//===- GemmFusion.cpp - Fuse RVUK GEMM with its destination store ---------===//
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
// Fuses tensor matmul with its destination store or final FP16 conversion.
//
//===----------------------------------------------------------------------===//

#include "RVUK/RVUK.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
using namespace buddy::rvuk;
namespace {
template <class Slice> bool prefix(Slice slice) {
  return llvm::all_of(slice.getStaticOffsets(),
                      [](int64_t v) { return v == 0; }) &&
         llvm::all_of(slice.getStaticStrides(),
                      [](int64_t v) { return v == 1; }) &&
         llvm::all_of(slice.getStaticSizes(), [](int64_t v) {
           return v > 0 || ShapedType::isDynamic(v);
         });
}
bool zeroFill(Value value) {
  auto fill = value.getDefiningOp<linalg::FillOp>();
  if (!fill || !fill.hasPureTensorSemantics())
    return false;
  auto literal = fill.getInputs()[0].getDefiningOp<arith::ConstantOp>();
  auto fp = literal ? dyn_cast<FloatAttr>(literal.getValue()) : FloatAttr();
  return fp && fp.getValue().isZero() && !fp.getValue().isNegative();
}
Value readInput(Value v) {
  if (auto padded = v.getDefiningOp<tensor::InsertSliceOp>()) {
    if (!prefix(padded) || !zeroFill(padded.getDest()) ||
        padded.getSourceType().getShape() != padded.getStaticSizes())
      return {};
    v = padded.getSource();
  }
  auto read = v.getDefiningOp<bufferization::ToTensorOp>();
  return read ? Value(read.getBuffer()) : Value();
}
bool halfStore(linalg::GenericOp op) {
  if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1 ||
      !op.hasPureTensorSemantics() || op.getNumParallelLoops() != 2 ||
      !llvm::all_of(op.getIndexingMapsArray(),
                    [](AffineMap m) { return m.isIdentity(); }))
    return false;
  auto &body = op.getRegion().front();
  if (body.getOperations().size() != 2)
    return false;
  auto trunc = dyn_cast<arith::TruncFOp>(body.front());
  return trunc && trunc.getIn() == body.getArgument(0) &&
         trunc.getOut().getType().isF16() && trunc.getIn().getType().isF32() &&
         body.back().getOperand(0) == trunc.getOut() &&
         !trunc.getRoundingmode();
}
bool denseLayout(MemRefType ty, bool transposed = false) {
  SmallVector<int64_t> s;
  int64_t off;
  return ty && ty.hasStaticShape() && ty.getRank() == 2 &&
         !ty.getMemorySpace() && !failed(ty.getStridesAndOffset(s, off)) &&
         (ty.getDimSize(0) == 1 ||
          s[0] == (transposed ? 1 : ty.getDimSize(1))) &&
         (ty.getDimSize(1) == 1 || s[1] == (transposed ? ty.getDimSize(0) : 1));
}
// Fuse a final FP16 rounding into an FP32-accumulating public GEMM. This
// also applies inside tiled kernels with strided or masked tensor loads.
void fuseTileStore(linalg::GenericOp store) {
  if (store->use_empty() || !halfStore(store))
    return;
  auto dot = store.getInputs()[0].getDefiningOp<linalg::MatmulOp>();
  if (!dot || !dot->hasOneUse() ||
      !dot.isDefaultIndexingMaps(dot.getIndexingMaps()) ||
      !zeroFill(dot.getOutputs()[0]) ||
      !getElementTypeOrSelf(dot.getInputs()[0]).isF16() ||
      !getElementTypeOrSelf(dot.getInputs()[1]).isF16())
    return;
  OpBuilder b(store);
  auto f32 = b.getF32Type();
  auto numerics = GemmNumericsAttr::get(
      b.getContext(), GemmArithmetic::OrderedWideningFma, f32, f32);
  Value dest = store.getOutputs()[0];
  auto gemm = GemmOp::create(
      b, store.getLoc(), dest.getType(), dot.getInputs()[0], dot.getInputs()[1],
      dest, Value(), Value(), Value(), Value(), Value(), Value(), StringAttr(),
      false, false, numerics, GemmBiasAxisAttr(), GemmMode::InitialC);
  store->replaceAllUsesWith(gemm->getResults());
  store.erase();
  dot.erase();
}
// Recover the actual (unpadded) tile sizes, including edge extents computed
// from program_id. Only equate dynamic sizes that share the same SSA value.
SmallVector<OpFoldResult> extents(Value memref, OpBuilder &b) {
  auto ty = cast<MemRefType>(memref.getType());
  if (auto view = memref.getDefiningOp<memref::SubViewOp>();
      view && view.getMixedSizes().size() == 2)
    return view.getMixedSizes();
  SmallVector<OpFoldResult> sizes;
  if (ty.hasStaticShape())
    for (int64_t size : ty.getShape())
      sizes.push_back(b.getIndexAttr(size));
  return sizes;
}
bool tileLayout(MemRefType ty, unsigned unitAxis) {
  SmallVector<int64_t> strides;
  int64_t offset;
  return ty && !ty.getMemorySpace() && ty.getRank() == 2 &&
         succeeded(ty.getStridesAndOffset(strides, offset)) &&
         strides[unitAxis] == 1;
}
void fuse(func::FuncOp fn) {
  if (fn.isDeclaration() || !fn.getBody().hasOneBlock() ||
      fn.getNumResults() != 0)
    return;
  bufferization::MaterializeInDestinationOp store;
  // Moving tensor reads to the store is safe only within this pure computation.
  for (auto &op : fn.getBody().front()) {
    if (auto s = dyn_cast<bufferization::MaterializeInDestinationOp>(op)) {
      if (store)
        return;
      store = s;
    } else if (op.getDialect() && isa<arith::ArithDialect>(op.getDialect()) &&
               isMemoryEffectFree(&op)) {
      continue;
    } else if (!isa<memref::ReinterpretCastOp, memref::SubViewOp,
                    bufferization::ToTensorOp, tensor::EmptyOp,
                    tensor::InsertSliceOp, tensor::ExtractSliceOp,
                    func::ReturnOp>(op)) {
      auto linalg = dyn_cast<linalg::LinalgOp>(op);
      if (!linalg || !linalg.hasPureTensorSemantics() ||
          !isa<linalg::FillOp, linalg::MatmulOp, linalg::GenericOp>(op))
        return;
      // A generic region could contain externally visible operations.
      if (auto g = dyn_cast<linalg::GenericOp>(op); g && !halfStore(g))
        return;
    }
  }
  if (!store || store->getNumResults() || !store.getWritable())
    return;
  Value output = store.getDest(), x = store.getSource();
  if (auto slice = x.getDefiningOp<tensor::ExtractSliceOp>()) {
    if (!prefix(slice) || slice.getType().getShape() != slice.getStaticSizes())
      return;
    x = slice.getSource();
  }
  bool narrowed = false;
  if (auto cast = x.getDefiningOp<linalg::GenericOp>()) {
    if (!halfStore(cast))
      return;
    narrowed = true;
    x = cast.getInputs()[0];
  }
  auto dot = x.getDefiningOp<linalg::MatmulOp>();
  if (!dot || !dot.isDefaultIndexingMaps(dot.getIndexingMaps()) ||
      !cast<RankedTensorType>(x.getType()).getElementType().isF32() ||
      !zeroFill(dot.getOutputs()[0]))
    return;
  auto a = readInput(dot.getInputs()[0]), b = readInput(dot.getInputs()[1]);
  if (!a || !b)
    return;
  auto ta = dyn_cast<MemRefType>(a.getType()),
       tb = dyn_cast<MemRefType>(b.getType()),
       td = dyn_cast<MemRefType>(output.getType());
  if (!tileLayout(ta, 1) || !(tileLayout(tb, 1) || tileLayout(tb, 0)) ||
      !tileLayout(td, 1) || ta.getElementType() != tb.getElementType() ||
      ta.getElementType() != td.getElementType() ||
      !(narrowed ? ta.getElementType().isF16() : ta.getElementType().isF32()))
    return;
  OpBuilder builder(store);
  auto as = extents(a, builder), bs = extents(b, builder),
       ds = extents(output, builder);
  if (as.size() != 2 || bs.size() != 2 || ds.size() != 2 ||
      !isEqualConstantIntOrValue(as[0], ds[0]) ||
      !isEqualConstantIntOrValue(as[1], bs[0]) ||
      !isEqualConstantIntOrValue(bs[1], ds[1]))
    return;
  if (auto slice = store.getSource().getDefiningOp<tensor::ExtractSliceOp>();
      slice && !isEqualConstantIntOrValueArray(slice.getMixedSizes(), ds))
    return;
  auto loc = store.getLoc();
  // A Triton output pointer may alias an input. Restrict the public direct
  // call to fresh tile storage until both inputs have been consumed.
  Value dest = output;
  bool dense = denseLayout(ta) && (denseLayout(tb) || denseLayout(tb, true)) &&
               denseLayout(td);
  // A padded +0 * +0 FMA turns -0 into +0. For dynamic K, retain the
  // original reduction unless its padding status is statically known.
  if (!narrowed && ta.isDynamicDim(1))
    return;
  bool storedPadding =
      !narrowed &&
      ta.getDimSize(1) <
          cast<RankedTensorType>(dot.getInputs()[0].getType()).getDimSize(1);
  if (!dense || storedPadding) {
    SmallVector<Value> dynamic;
    for (unsigned i = 0; i < 2; ++i)
      if (td.isDynamicDim(i))
        dynamic.push_back(memref::DimOp::create(builder, loc, output, i));
    dest = memref::AllocOp::create(
        builder, loc, MemRefType::get(td.getShape(), td.getElementType()),
        dynamic);
  }
  auto f32 = builder.getF32Type();
  auto arithmetic = narrowed ? GemmArithmetic::OrderedWideningFma
                             : GemmArithmetic::OrderedFma;
  auto numerics = GemmNumericsAttr::get(fn.getContext(), arithmetic, f32, f32);
  GemmOp::create(builder, store.getLoc(), Type(), a, b, dest, Value(), Value(),
                 Value(), Value(), Value(), Value(), StringAttr(), false, false,
                 numerics, GemmBiasAxisAttr(), GemmMode::InitialC);
  if (dest != output) {
    if (storedPadding) {
      OpBuilder::InsertionGuard guard(builder);
      Value z = arith::ConstantIndexOp::create(builder, loc, 0),
            one = arith::ConstantIndexOp::create(builder, loc, 1);
      Value m = memref::DimOp::create(builder, loc, dest, 0),
            n = memref::DimOp::create(builder, loc, dest, 1);
      Value fzero =
          arith::ConstantOp::create(builder, loc, builder.getF32FloatAttr(0));
      auto rows = scf::ForOp::create(builder, loc, z, m, one);
      builder.setInsertionPointToStart(rows.getBody());
      auto cols = scf::ForOp::create(builder, loc, z, n, one);
      builder.setInsertionPointToStart(cols.getBody());
      SmallVector<Value, 2> at{rows.getInductionVar(), cols.getInductionVar()};
      Value value = memref::LoadOp::create(builder, loc, dest, at);
      value = arith::AddFOp::create(builder, loc, value, fzero);
      memref::StoreOp::create(builder, loc, value, output, at);
    } else {
      memref::CopyOp::create(builder, loc, dest, output);
    }
  }
  store.erase();
}
struct Fuse : PassWrapper<Fuse, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Fuse)
  Fuse() = default;
  Fuse(const Fuse &other) : PassWrapper(other) {}
  Option<bool> allowContract{*this, "allow-fp-contract", llvm::cl::init(false)};
  StringRef getArgument() const final { return "fuse-rvuk-gemm-destination"; }
  StringRef getDescription() const final {
    return "Fuse zero-padded tensor matmul and its output store. Non-dense "
           "layouts or stored padding require a temporary memref.alloc. Run "
           "--buffer-deallocation-pipeline or equivalent deallocation after "
           "bufferization to free this temporary.";
  }
  void getDependentDialects(DialectRegistry &r) const final {
    r.insert<RVUKDialect, scf::SCFDialect>();
  }
  void runOnOperation() final {
    if (allowContract) {
      getOperation().walk(fuse);
      getOperation().walk(fuseTileStore);
    }
  }
};
} // namespace
namespace buddy::rvuk {
bool denseBTransposed(GemmOp op) {
  return !denseLayout(cast<MemRefType>(op.getB().getType()));
}
bool supportsDenseCall(GemmOp op) {
  auto a = dyn_cast<MemRefType>(op.getA().getType()),
       b = dyn_cast<MemRefType>(op.getB().getType());
  auto d = dyn_cast<MemRefType>(op.getD().getType());
  auto num = op.getNumericsAttr();
  if (op.getC() || !denseLayout(a) || !denseLayout(d) ||
      !(denseLayout(b) || denseLayout(b, true)) ||
      a.getElementType() != d.getElementType() ||
      (num && !num.getAccumulatorType().isF32()))
    return false;
  // Sizes and byte offsets passed to the public packers must fit the RV64 ABI.
  const int64_t m = d.getDimSize(0), n = d.getDimSize(1), k = a.getDimSize(1);
  const int64_t maxElements = INT64_MAX / (d.getElementTypeBitWidth() / 8);
  return m > 0 && n > 0 && k > 0 && k <= maxElements / std::max(m, n) &&
         n <= maxElements / m;
}
void registerGemmFusion() { PassRegistration<Fuse>(); }
} // namespace buddy::rvuk

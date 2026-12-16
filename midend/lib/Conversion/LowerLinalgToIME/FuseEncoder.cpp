//===- FuseEncoder.cpp - FP16 encoder transformations ----------------*- C++
//-*-===//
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

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
namespace {
template <typename Op> Value src(Value v, unsigned i = 0) {
  if (!v || !v.getDefiningOp<Op>())
    return {};
  return v.getDefiningOp()->getOperand(i);
}
bool shape(Value v, ArrayRef<int64_t> dims, Type type) {
  return v && v.getType() == RankedTensorType::get(dims, type);
}
bool splat(Value v, float x) {
  if (!v || !v.getDefiningOp())
    return false;
  for (auto name : {"value", "values"}) {
    auto a = v.getDefiningOp()->getAttrOfType<DenseFPElementsAttr>(name);
    if (a && a.isSplat())
      return a.getSplatValue<APFloat>().convertToFloat() == x;
  }
  return false;
}
Value reshape(Value v) { return src<tosa::ReshapeOp>(v); }
Value narrowInput(Value v) { return src<tosa::CastOp>(v); }
Value transpose(Value x, ArrayRef<int32_t> perm) {
  auto in = src<tosa::TransposeOp>(x);
  return in && x.getDefiningOp<tosa::TransposeOp>().getPerms() == perm
             ? in
             : Value();
}
template <typename Reduction> Value reduce(Value x, unsigned axis) {
  auto in = src<Reduction>(x);
  return in && x.getDefiningOp<Reduction>().getAxis() == axis ? in : Value();
}

// Keep the fused region opaque through one-shot bufferization. The companion
// lowering defines these private functions in the same module.
struct EncoderFusion {
  ModuleOp module;
  OpBuilder b;
  explicit EncoderFusion(ModuleOp module) : module(module), b(module) {}
  void outline(Value out, StringRef kind, ValueRange args) {
    auto ty = cast<RankedTensorType>(out.getType());
    auto loc = out.getLoc();
    b.setInsertionPoint(out.getDefiningOp());
    auto mem = MemRefType::get(ty.getShape(), ty.getElementType());
    auto dest = memref::AllocOp::create(b, loc, mem, b.getI64IntegerAttr(64));
    SmallVector<Value> inputs{dest};
    llvm::append_range(inputs, args);
    auto ft = b.getFunctionType(ValueRange(inputs).getTypes(), {});
    auto name = ("__buddy_" + kind + "_" + Twine(ty.getDimSize(1)) + "x" +
                 Twine(ty.getDimSize(2)))
                    .str();
    auto fn = module.lookupSymbol<func::FuncOp>(name);
    if (!fn || fn.getFunctionType() != ft || !fn->hasAttr("buddy.encoder")) {
      OpBuilder::InsertionGuard guard(b);
      b.clearInsertionPoint();
      fn = func::FuncOp::create(b, loc, name, ft);
      fn.setPrivate();
      fn->setAttr("buddy.encoder", b.getStringAttr(kind));
      for (unsigned i = 1; i < inputs.size(); ++i) {
        fn.setArgAttr(i, "bufferization.access", b.getStringAttr("read"));
      }
      SymbolTable(module).insert(fn);
    }
    func::CallOp::create(b, loc, fn, inputs);
    auto result =
        bufferization::ToTensorOp::create(b, loc, ty, dest, true, true);
    out.replaceAllUsesWith(result.getResult());
  }

  Value mean(Value v, int64_t width) {
    auto scale = src<tosa::ReciprocalOp>(reshape(src<tosa::MulOp>(v)));
    if (!splat(scale, width))
      return {};
    return reduce<tosa::ReduceSumOp>(src<tosa::MulOp>(v, 1), 2);
  }
  bool norm(Value out, int64_t len, int64_t width) {
    auto sum = narrowInput(out);
    auto affine = src<tosa::AddOp>(sum);
    auto beta = narrowInput(reshape(src<tosa::AddOp>(sum, 1)));
    auto gamma = narrowInput(reshape(src<tosa::MulOp>(affine, 1)));
    auto norm = src<tosa::MulOp>(affine);
    auto diff = src<tosa::MulOp>(norm);
    auto wide = src<tosa::SubOp>(diff);
    auto avg = src<tosa::SubOp>(diff, 1);
    auto x = narrowInput(wide);
    auto varEps = src<tosa::RsqrtOp>(src<tosa::MulOp>(norm, 1));
    auto sq = mean(src<tosa::AddOp>(varEps), width);
    auto center = src<tosa::MulOp>(sq);
    auto half = b.getF16Type();
    if (!shape(x, {1, len, width}, half) ||
        !shape(wide, {1, len, width}, b.getF32Type()) ||
        !shape(beta, {width}, half) || !shape(gamma, {width}, half) ||
        !splat(src<tosa::AddOp>(varEps, 1), 1.e-5f) ||
        mean(avg, width) != wide || src<tosa::MulOp>(sq, 1) != center ||
        src<tosa::SubOp>(center) != wide || src<tosa::SubOp>(center, 1) != avg)
      return false;
    auto lhs = src<tosa::AddOp>(x), rhs = src<tosa::AddOp>(x, 1);
    auto proj = src<tosa::AddOp>(reshape(lhs), 1);
    auto bias = reshape(src<tosa::AddOp>(reshape(lhs)));
    if (shape(proj, {len, width}, half) && shape(bias, {width}, half) &&
        shape(rhs, {1, len, width}, half)) {
      outline(out, "residual_layer_norm", {proj, rhs, gamma, beta, bias});
      return true;
    }
    auto word = src<tosa::AddOp>(lhs), segment = src<tosa::AddOp>(lhs, 1);
    auto table = [](Value v) { return reshape(src<tosa::GatherOp>(v)); };
    auto ids = [](Value v) { return narrowInput(src<tosa::GatherOp>(v, 1)); };
    auto valid = [&](Value v) {
      auto t = table(v) ? dyn_cast<RankedTensorType>(table(v).getType())
                        : RankedTensorType();
      return t && t.hasStaticShape() && t.getRank() == 2 &&
             t.getDimSize(1) == width && t.getElementType() == half &&
             shape(ids(v), {1, len}, b.getI64Type());
    };
    if (!valid(word) || !valid(segment) || !valid(rhs) ||
        !shape(table(segment), {1, width}, half))
      return false;
    auto zero = ids(segment).getDefiningOp<arith::ConstantOp>();
    auto attr = zero ? dyn_cast<DenseIntElementsAttr>(zero.getValue())
                     : DenseIntElementsAttr();
    if (!attr || !attr.isSplat() || !attr.getSplatValue<APInt>().isZero())
      return false;
    outline(out, "embedding_layer_norm",
            {ids(word), ids(rhs), table(word), table(segment), table(rhs),
             gamma, beta});
    return true;
  }
  bool attention(Value out, int64_t len, int64_t width) {
    if (len % 64)
      return false;
    auto heads = width / 64;
    auto half = b.getF16Type();
    auto split = transpose(reshape(out), {0, 2, 1, 3});
    auto pv = reshape(split);
    auto prob = narrowInput(reshape(src<tosa::MatMulOp>(pv)));
    auto exp = src<tosa::MulOp>(prob);
    auto denom = src<tosa::ReciprocalOp>(src<tosa::MulOp>(prob, 1));
    auto shifted = src<tosa::ExpOp>(exp);
    auto scores = src<tosa::SubOp>(shifted);
    auto masked = narrowInput(scores);
    auto mask = src<tosa::AddOp>(masked, 1);
    auto scaled = src<tosa::AddOp>(masked);
    auto qk = reshape(src<tosa::MulOp>(scaled));
    if (!shape(split, {1, heads, len, 64}, half) ||
        !shape(pv, {heads, len, 64}, half) ||
        !shape(scores, {1, heads, len, len}, b.getF32Type()) ||
        reduce<tosa::ReduceSumOp>(denom, 3) != exp ||
        reduce<tosa::ReduceMaxOp>(src<tosa::SubOp>(shifted, 1), 3) != scores ||
        !shape(mask, {1, 1, 1, len}, half) ||
        !splat(reshape(src<tosa::MulOp>(scaled, 1)), 0.125f) ||
        !shape(qk, {heads, len, len}, half))
      return false;
    for (auto mm : {pv, qk})
      if (!splat(src<tosa::MatMulOp>(mm, 2), 0) ||
          !splat(src<tosa::MatMulOp>(mm, 3), 0))
        return false;
    SmallVector<Value> args(7);
    args[3] = mask;
    Value projections[] = {src<tosa::MatMulOp>(qk), src<tosa::MatMulOp>(qk, 1),
                           src<tosa::MatMulOp>(pv, 1)};
    for (auto [i, v] : llvm::enumerate(projections)) {
      auto t = reshape(v);
      if (i == 1)
        t = transpose(t, {0, 1, 3, 2});
      auto headsView = transpose(t, {0, 2, 1, 3});
      if (!shape(headsView, {1, len, heads, 64}, half))
        return false;
      auto add = reshape(reshape(headsView));
      auto matrix = src<tosa::AddOp>(add, 1),
           bias = reshape(src<tosa::AddOp>(add));
      if (!shape(matrix, {len, width}, half) ||
          !shape(src<tosa::AddOp>(add), {1, width}, half) ||
          !shape(bias, {width}, half))
        return false;
      args[i] = matrix;
      args[i + 4] = bias;
    }
    outline(out, "flash_attention", args);
    return true;
  }

  // Sink the two inverse batch-one reshapes through the pointwise GELU.
  // Keeping the chain rank two lets the existing IME packing pass absorb it.
  bool gelu(Value out, RankedTensorType ty) {
    auto product = narrowInput(reshape(out));
    auto left = src<tosa::MulOp>(product), right = src<tosa::MulOp>(product, 1);
    auto x = src<tosa::MulOp>(left);
    auto erf = src<tosa::AddOp>(right);
    auto arg = src<math::ErfOp>(erf);
    auto ones = src<tosa::AddOp>(right, 1);
    auto base = reshape(narrowInput(x));
    auto biasView = src<tosa::AddOp>(base);
    auto bias = reshape(biasView);
    if (!base || base.getType() != ty ||
        !shape(biasView, {1, ty.getDimSize(1)}, b.getF16Type()) ||
        !shape(bias, {ty.getDimSize(1)}, b.getF16Type()) ||
        !shape(x, {1, ty.getDimSize(0), ty.getDimSize(1)}, b.getF32Type()) ||
        src<tosa::MulOp>(arg) != x || !src<linalg::FillOp>(ones) ||
        !src<linalg::FillOp>(ones, 1).getDefiningOp<tensor::EmptyOp>())
      return false;
    auto one = src<linalg::FillOp>(ones).getDefiningOp<arith::ConstantOp>();
    if (!one || one.getValue() != b.getF32FloatAttr(1.0f))
      return false;
    auto loc = out.getLoc();
    b.setInsertionPoint(out.getDefiningOp());
    IRMapping map;
    auto clone = [&](Value old, Type newType) {
      auto result = b.clone(*old.getDefiningOp(), map)->getResult(0);
      result.setType(newType);
      return result;
    };
    auto f32 = ty.clone(b.getF32Type());
    for (Value v : {left, arg}) {
      auto scale = src<tosa::MulOp>(v, 1);
      if (!shape(scale, {1, 1, 1}, b.getF32Type()) ||
          !splat(reshape(scale), v == left ? 0.5f : 0.707106769f))
        return false;
    }
    // The IME packer loads the bias vector from a contiguous buffer.
    // Materialize only this one-dimensional operand, never the activation.
    auto copy = bufferization::AllocTensorOp::create(
        b, loc, cast<RankedTensorType>(bias.getType()), ValueRange{}, bias);
    map.map(bias, copy.getResult());
    clone(biasView, biasView.getType());
    map.map(narrowInput(x), clone(base, ty));
    clone(x, f32);
    for (Value v : {left, arg}) {
      auto scale = src<tosa::MulOp>(v, 1);
      auto c = arith::ConstantOp::create(
          b, loc,
          DenseElementsAttr::get(
              RankedTensorType::get({1, 1}, b.getF32Type()),
              b.getF32FloatAttr(v == left ? 0.5f : 0.707106769f)));
      map.map(scale, c.getResult());
      clone(v, f32);
    }
    clone(erf, f32);
    clone(src<linalg::FillOp>(ones, 1), f32);
    clone(ones, f32);
    clone(right, f32);
    clone(product, f32);
    out.replaceAllUsesWith(clone(reshape(out), ty));
    return true;
  }
};

struct FuseEncoderPass : PassWrapper<FuseEncoderPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseEncoderPass)
  FuseEncoderPass() = default;
  FuseEncoderPass(const FuseEncoderPass &p) : PassWrapper(p) {}
  StringRef getArgument() const override { return "fuse-encoder"; }
  StringRef getDescription() const override {
    return "Fuse FP16 encoder attention, layer normalization and flatten GELU";
  }
  Option<int> layers{
      *this, "layers",
      llvm::cl::desc(
          "Require this many complete encoder layers (0 for partial graphs)"),
      llvm::cl::init(0)};
  Option<bool> gelu{*this, "gelu", llvm::cl::init(true)};
  Option<bool> attention{*this, "attention", llvm::cl::init(true)};
  Option<bool> norms{*this, "layer-norm", llvm::cl::init(true)};
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<bufferization::BufferizationDialect, memref::MemRefDialect,
             arith::ArithDialect, func::FuncDialect>();
  }
  void runOnOperation() override {
    auto module = getOperation();
    EncoderFusion fusion(module);
    int n = 0, a = 0, g = 0;
    SmallVector<Operation *> candidates;
    module.walk([&](Operation *op) {
      if (isa<tosa::CastOp, tosa::ReshapeOp>(op))
        candidates.push_back(op);
    });
    for (auto *op : candidates) {
      auto out = op->getResult(0);
      auto ty = dyn_cast<RankedTensorType>(out.getType());
      if (!ty || !ty.hasStaticShape() || !ty.getElementType().isF16())
        continue;
      if (ty.getRank() == 2 && gelu && isa<tosa::ReshapeOp>(op))
        g += fusion.gelu(out, ty);
      if (ty.getRank() != 3 || ty.getDimSize(0) != 1 || ty.getDimSize(2) % 64)
        continue;
      if (norms && isa<tosa::CastOp>(op))
        n += fusion.norm(out, ty.getDimSize(1), ty.getDimSize(2));
      if (attention && isa<tosa::ReshapeOp>(op))
        a += fusion.attention(out, ty.getDimSize(1), ty.getDimSize(2));
    }
    if (layers && ((norms && n != 2 * layers + 1) ||
                   (attention && a != layers) || (gelu && g != layers))) {
      module.emitError("Incomplete encoder fusion: ")
          << n << " norms, " << a << " attention, " << g << " GELU";
      signalPassFailure();
      return;
    }
    for (auto fn : module.getOps<func::FuncOp>())
      for (auto &block : fn.getBody())
        for (auto &op : llvm::make_early_inc_range(llvm::reverse(block)))
          if (isOpTriviallyDead(&op))
            op.erase();
  }
};
} // namespace
namespace mlir::buddy {
void registerFuseEncoderPass() { PassRegistration<FuseEncoderPass>(); }
} // namespace mlir::buddy

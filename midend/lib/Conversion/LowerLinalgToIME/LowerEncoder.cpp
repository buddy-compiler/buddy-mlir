//===- LowerEncoder.cpp - FP16 encoder transformations ----------------*- C++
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
#include "Dialect/IME/IMEDialect.h"
#include "Dialect/IME/IMEOps.h"
#include "PanelScratch.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "llvm/ADT/STLExtras.h"
#include <limits>

#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {
// Emit structured loops before the normal OpenMP and LLVM conversions.
// One 8x8 IME tile occupies 4 register groups at VLEN=1024.
struct EncoderBuilder {
  func::FuncOp fn;
  Location l;
  OpBuilder b;
  Type f16, f32;
  VectorType half, wide;
  SmallVector<Value> args;
  int64_t length, width;
  Value zero, one, tile, block;
  explicit EncoderBuilder(func::FuncOp fn)
      : fn(fn), l(fn.getLoc()), b(fn), f16(b.getF16Type()), f32(b.getF32Type()),
        half(VectorType::get({64}, f16)), wide(VectorType::get({64}, f32)) {
    auto *entry = fn.addEntryBlock();
    b.setInsertionPointToStart(entry);
    llvm::append_range(args, entry->getArguments());
    auto out = cast<MemRefType>(args.front().getType());
    length = out.getDimSize(1);
    width = out.getDimSize(2);
    zero = idx(0);
    one = idx(1);
    tile = idx(64);
    block = idx(8);
  }
  Value idx(int64_t n) { return arith::ConstantIndexOp::create(b, l, n); }
  Value add(Value x, Value y) { return arith::AddIOp::create(b, l, x, y); }
  Value mul(Value x, Value y) { return arith::MulIOp::create(b, l, x, y); }
  Value div(Value x, Value y) { return arith::DivUIOp::create(b, l, x, y); }
  Value plus(Value x, Value y) { return arith::AddFOp::create(b, l, x, y); }
  Value sub(Value x, Value y) { return arith::SubFOp::create(b, l, x, y); }
  Value times(Value x, Value y) { return arith::MulFOp::create(b, l, x, y); }
  Value divide(Value x, Value y) { return arith::DivFOp::create(b, l, x, y); }
  Value max(Value x, Value y) { return arith::MaxNumFOp::create(b, l, x, y); }
  Value ext(Value x) {
    return arith::ExtFOp::create(b, l, wide, x, arith::FastMathFlagsAttr{});
  }
  Value trunc(Value x) { return arith::TruncFOp::create(b, l, half, x); }
  Value constant(Type type, float x) {
    return arith::ConstantOp::create(b, l, b.getFloatAttr(type, x));
  }
  Value splat(VectorType t, Attribute a) {
    return arith::ConstantOp::create(b, l, DenseElementsAttr::get(t, a));
  }
  Value fp(float x) { return splat(wide, b.getF32FloatAttr(x)); }
  Value stack(int64_t n, Type t) {
    return memref::AllocaOp::create(b, l, MemRefType::get({n}, t),
                                    b.getI64IntegerAttr(128));
  }
  Value load(VectorType t, Value buf, ValueRange at) {
    return vector::LoadOp::create(b, l, t, buf, at);
  }
  void store(Value x, Value buf, ValueRange at) {
    vector::StoreOp::create(b, l, x, buf, at);
  }
  void loop(Value lb, Value ub, Value step,
            llvm::function_ref<void(Value)> body) {
    auto op = scf::ForOp::create(b, l, lb, ub, step);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(op.getBody());
    body(op.getInductionVar());
  }
  Value fold(Value end, Value step, Value init,
             llvm::function_ref<Value(Value, Value)> body) {
    auto op = scf::ForOp::create(b, l, zero, end, step, ValueRange{init});
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(op.getBody());
    auto result = body(op.getInductionVar(), op.getRegionIterArgs()[0]);
    scf::YieldOp::create(b, l, result);
    return op.getResult(0);
  }
  void parallel(int64_t ub, llvm::function_ref<void(Value)> body) {
    auto op = scf::ParallelOp::create(b, l, ValueRange{zero},
                                      ValueRange{idx(ub)}, ValueRange{one});
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(op.getBody());
    body(op.getInductionVars()[0]);
  }
  void norm(bool embedding) {
    Value n = idx(width), size = constant(f32, width), init = constant(f32, 0);
    parallel(length, [&](Value row) {
      Value temp = stack(width, f32);
      auto lookup = [&](Value ids) -> Value {
        auto id = memref::LoadOp::create(b, l, ids, ValueRange{zero, row});
        return arith::IndexCastOp::create(b, l, b.getIndexType(), id);
      };
      Value token = embedding ? lookup(args[1]) : row;
      Value pos = embedding ? lookup(args[2]) : row;
      auto sum = [&](Value x, Value accum) -> Value {
        return vector::ReductionOp::create(b, l, vector::CombiningKind::ADD, x,
                                           accum);
      };
      auto total = fold(n, tile, init, [&](Value j, Value acc) {
        auto x = embedding ? plus(plus(load(half, args[3], {token, j}),
                                       load(half, args[4], {zero, j})),
                                  load(half, args[5], {pos, j}))
                           : plus(plus(load(half, args[1], {row, j}),
                                       load(half, args[5], {j})),
                                  load(half, args[2], {zero, row, j}));
        auto v = ext(x);
        store(v, temp, {j});
        return sum(v, acc);
      });
      Value mean = vector::BroadcastOp::create(b, l, wide, divide(total, size));
      auto squares = fold(n, tile, init, [&](Value j, Value acc) {
        auto v = sub(load(wide, temp, {j}), mean);
        store(v, temp, {j});
        return sum(times(v, v), acc);
      });
      auto stddev = math::SqrtOp::create(
          b, l, plus(divide(squares, size), constant(f32, 1.e-5f)));
      Value inv = vector::BroadcastOp::create(b, l, wide,
                                              divide(constant(f32, 1), stddev));
      loop(zero, n, tile, [&](Value j) {
        auto gamma = ext(load(half, args[embedding ? 6 : 3], {j}));
        auto beta = ext(load(half, args[embedding ? 7 : 4], {j}));
        auto x = times(load(wide, temp, {j}), inv);
        store(trunc(plus(times(x, gamma), beta)), args[0], {zero, row, j});
      });
    });
  }

  // Shared by QK and PV. Accumulate all eight columns before spilling.
  void dot(Value a, Value rhs, Value start, Value out, Value dest,
           Value count) {
    auto accTy = VectorType::get({4}, f32, {true});
    auto tileTy = VectorType::get({4}, f16, {true});
    auto panelTy = VectorType::get({32}, f16, {true});
    SmallVector<Value> init(8, splat(accTy, b.getF32FloatAttr(0)));
    auto op = scf::ForOp::create(b, l, zero, count, one, init);
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(op.getBody());
      auto k = op.getInductionVar();
      auto x = load(tileTy, a, {mul(k, tile)});
      auto y = load(panelTy, rhs, {add(start, mul(k, idx(512)))});
      SmallVector<Value> acc;
      for (auto [i, c] : llvm::enumerate(op.getRegionIterArgs())) {
        Value part = vector::ScalableExtractOp::create(b, l, tileTy, y, 4 * i);
        acc.push_back(
            buddy::ime::Vfmadot_IntrOp::create(b, l, accTy, c, x, part));
      }
      scf::YieldOp::create(b, l, acc);
    }
    for (auto [i, v] : llvm::enumerate(op.getResults()))
      store(v, out, {add(dest, idx(64 * i))});
  }
  // After subtracting the maximum the argument is non-positive. Round
  // log2(e)*x using unit FP32 spacing in [2^23,2^24), then reconstruct 2^n.
  Value softmaxExp(Value x) {
    auto vi = VectorType::get({64}, b.getI32Type());
    auto y = times(max(x, fp(-87)), fp(1.4426950408889634f));
    auto offset = fp(12582912);
    auto rounded = plus(y, offset);
    auto n = arith::BitcastOp::create(b, l, vi, rounded);
    auto r = times(sub(y, sub(rounded, offset)), fp(0.6931471805599453f));
    auto p = fp(1.f / 120);
    for (float c : {1.f / 24, 1.f / 6, 0.5f, 1.f, 1.f})
      p = math::FmaOp::create(b, l, p, r, fp(c));
    auto bits =
        arith::ShLIOp::create(b, l, add(n, splat(vi, b.getI32IntegerAttr(127))),
                              splat(vi, b.getI32IntegerAttr(23)));
    return times(p, arith::BitcastOp::create(b, l, wide, bits));
  }
  Value reduceRows(Value x, bool maximum) {
    for (int k : {1, 2, 4}) {
      SmallVector<int64_t> perm;
      for (int i = 0; i < 64; ++i)
        perm.push_back(i ^ k);
      Value peer = vector::ShuffleOp::create(b, l, x, x, perm);
      x = maximum ? max(x, peer) : plus(x, peer);
    }
    return x;
  }
  Value softmax(Value scores, Value probs, Value end, Value unmasked) {
    auto branch = scf::IfOp::create(b, l, TypeRange{wide}, unmasked, true);
    for (bool masked : {false, true}) {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(masked ? branch.elseBlock()
                                        : branch.thenBlock());
      auto maximum = fold(
          end, block, fp(-std::numeric_limits<float>::infinity()),
          [&](Value col, Value acc) {
            auto at = mul(col, block);
            auto x = times(load(wide, scores, {at}), fp(0.125f));
            if (masked) {
              auto bias = load(VectorType::get({8}, f16), args[4],
                               {zero, zero, zero, col});
              SmallVector<int64_t> perm;
              for (int i = 0; i < 64; ++i)
                perm.push_back(i % 8);
              x = plus(x,
                       ext(vector::ShuffleOp::create(b, l, bias, bias, perm)));
            }
            store(x, scores, {at});
            return max(acc, x);
          });
      scf::YieldOp::create(b, l, maximum);
    }
    auto mx = reduceRows(branch.getResult(0), true);
    auto denom = fold(end, idx(16), fp(0), [&](Value col, Value total) {
      for (int off : {0, 64}) {
        auto at = add(mul(col, block), idx(off));
        auto p = softmaxExp(sub(load(wide, scores, {at}), mx));
        total = plus(total, p);
        store(trunc(p), probs, {at});
      }
      return total;
    });
    return divide(fp(1), reduceRows(denom, false));
  }
  Value kvBuffer(Value worker, Value size, bool tcm) {
    auto buf = MemRefType::get({ShapedType::kDynamic}, f16);
    auto alloc = [&](Value cap) -> Value {
      return memref::AllocaOp::create(b, l, buf, ValueRange{cap},
                                      b.getI64IntegerAttr(128));
    };
    if (!tcm)
      return alloc(size);
    auto panel = ime_detail::getPanelScratch(
        b, l, fn->getParentOfType<ModuleOp>(), worker, size);
    auto n = memref::DimOp::create(b, l, panel, zero);
    auto ok = arith::CmpIOp::create(b, l, arith::CmpIPredicate::eq, n, size);
    auto local = alloc(arith::SelectOp::create(b, l, ok, one, size));
    return arith::SelectOp::create(b, l, ok, panel, local);
  }
  void scatter(Value x, Value buf, ValueRange at, Value indices) {
    auto lanes = cast<VectorType>(x.getType()).getNumElements();
    auto mask =
        splat(VectorType::get({lanes}, b.getI1Type()), b.getBoolAttr(true));
    vector::ScatterOp::create(b, l, Type(), buf, at, indices, mask, x);
  }
  Value offsets(int lanes, int group, int stride) {
    SmallVector<int32_t> values;
    for (int i = 0; i < lanes; ++i)
      values.push_back(i / group * stride + i % group);
    return arith::ConstantOp::create(
        b, l,
        DenseIntElementsAttr::get(VectorType::get({lanes}, b.getI32Type()),
                                  ArrayRef<int32_t>(values)));
  }
  void attention(int workers, bool tcm) {
    auto len = idx(length);
    int heads = width / 64;
    workers = std::min(heads, workers);
    // Drop only whole, trailing padding tiles. All-masked inputs still use
    // the full mask, as do partial tiles and masks with interior holes.
    auto maskAt = [&](Value i) {
      return memref::LoadOp::create(b, l, args[4],
                                    ValueRange{zero, zero, zero, i});
    };
    auto n = fold(len, one, zero, [&](Value i, Value last) -> Value {
      auto pad = arith::CmpFOp::create(b, l, arith::CmpFPredicate::OEQ,
                                       maskAt(i), constant(f16, -65504));
      return arith::SelectOp::create(b, l, pad, last, add(i, one));
    });
    auto empty = arith::CmpIOp::create(b, l, arith::CmpIPredicate::eq, n, zero);
    Value end = arith::SelectOp::create(b, l, empty, len,
                                        mul(div(add(n, idx(63)), tile), tile));
    auto unmasked =
        fold(end, one, arith::ConstantOp::create(b, l, b.getBoolAttr(true)),
             [&](Value i, Value prev) -> Value {
               auto valid =
                   arith::CmpFOp::create(b, l, arith::CmpFPredicate::OEQ,
                                         maskAt(i), constant(f16, 0));
               return arith::AndIOp::create(b, l, valid, prev);
             });
    auto kvSize = mul(end, tile);
    auto ki = offsets(64, 8, 512), vi = offsets(64, 1, 8),
         oi = offsets(64, 8, width), qi = offsets(16, 2, 16);
    parallel(workers, [&](Value worker) {
      auto kv = kvBuffer(worker, mul(kvSize, idx(2)), tcm);
      auto storage = stack(1024, b.getI8Type());
      auto q = memref::ViewOp::create(b, l, MemRefType::get({512}, f16),
                                      storage, zero, ValueRange{});
      auto scores = stack(8 * length, f32), probs = stack(8 * length, f16),
           result = stack(512, f32);
      auto qWords =
          memref::ViewOp::create(b, l, MemRefType::get({128}, b.getI64Type()),
                                 storage, zero, ValueRange{});
      loop(worker, idx(heads), idx(workers), [&](Value h) {
        auto head = mul(h, tile);
        auto bq = load(half, args[5], {head}), bk = load(half, args[6], {head}),
             bv = load(half, args[7], {head});
        // Pack K and V once per head, reuse them for all query blocks.
        loop(zero, end, tile, [&](Value base) {
          loop(zero, tile, one, [&](Value i) {
            auto r = add(base, i);
            auto key = plus(load(half, args[2], {r, head}), bk);
            auto value = plus(load(half, args[3], {r, head}), bv);
            scatter(key, kv, {add(mul(base, tile), mul(i, block))}, ki);
            auto offset = add(mul(div(r, block), idx(512)),
                              arith::RemUIOp::create(b, l, i, block));
            scatter(value, kv, {add(kvSize, offset)}, vi);
          });
        });
        loop(zero, len, block, [&](Value row) {
          loop(zero, block, one, [&](Value i) {
            auto x = plus(load(half, args[1], {add(row, i), head}), bq);
            auto words = vector::BitCastOp::create(
                b, l, VectorType::get({16}, b.getI64Type()), x);
            scatter(words, qWords, {mul(i, idx(2))}, qi);
          });
          loop(zero, end, tile, [&](Value base) {
            dot(q, kv, mul(base, tile), scores, mul(base, block), block);
          });
          auto inv = softmax(scores, probs, end, unmasked);
          dot(probs, kv, kvSize, result, zero, div(end, block));
          loop(zero, tile, block, [&](Value j) {
            auto x = times(load(wide, result, {mul(j, block)}), inv);
            scatter(trunc(x), args[0], {zero, row, add(head, j)}, oi);
          });
        });
      });
    });
  }
};

// Reject malformed or stale declarations before emitting fixed-width loads.
static bool validSignature(func::FuncOp fn, bool attention, bool embedding) {
  auto types = fn.getArgumentTypes();
  auto out = cast<MemRefType>(types[0]);
  if (!out.hasStaticShape() || out.getRank() != 3 ||
      !out.getElementType().isF16() || out.getDimSize(0) != 1 ||
      !out.getLayout().isIdentity())
    return false;
  int64_t len = out.getDimSize(1), width = out.getDimSize(2);
  if (len <= 0 || width <= 0 || width % 64)
    return false;
  auto matches = [&](unsigned i, ArrayRef<int64_t> shape, bool ids = false) {
    auto t = cast<MemRefType>(types[i]);
    return t.getShape() == shape && (ids ? t.getElementType().isInteger(64)
                                         : t.getElementType().isF16());
  };
  if (attention)
    return len % 64 == 0 && matches(1, {len, width}) &&
           matches(2, {len, width}) && matches(3, {len, width}) &&
           matches(4, {1, 1, 1, len}) && matches(5, {width}) &&
           matches(6, {width}) && matches(7, {width});
  if (!embedding)
    return matches(1, {len, width}) && matches(2, {1, len, width}) &&
           matches(3, {width}) && matches(4, {width}) && matches(5, {width});
  auto table = [&](unsigned i) {
    auto t = cast<MemRefType>(types[i]);
    return t.getRank() == 2 && t.getDimSize(0) > 0 &&
           matches(i, {t.getDimSize(0), width});
  };
  return matches(1, {1, len}, true) && matches(2, {1, len}, true) && table(3) &&
         matches(4, {1, width}) && table(5) && matches(6, {width}) &&
         matches(7, {width});
}

// Refine the private ABI only after one-shot bufferization. Vector loads
// need unit minor strides, but parameter slices can have arbitrary offsets.
// Cast at the call site so canonicalization cannot fold the cast into a load.
static LogicalResult refineLayout(func::FuncOp fn) {
  SmallVector<Type> types;
  for (Type t : fn.getArgumentTypes()) {
    auto m = cast<MemRefType>(t);
    if (!m.hasStaticShape() || m.getRank() == 0 || !m.isStrided())
      return failure();
    auto [strides, offset] = m.getStridesAndOffset();
    if (strides.back() != 1) {
      if (strides.back() != ShapedType::kDynamic)
        return failure();
      strides.back() = 1;
      m = MemRefType::get(
          m.getShape(), m.getElementType(),
          StridedLayoutAttr::get(fn.getContext(), offset, strides),
          m.getMemorySpace());
    }
    types.push_back(m);
  }
  fn.setType(FunctionType::get(fn.getContext(), types, {}));
  fn->getParentOfType<ModuleOp>().walk([&](func::CallOp call) {
    if (call.getCallee() != fn.getSymName())
      return;
    OpBuilder b(call);
    for (auto [i, ty] : llvm::enumerate(types)) {
      auto v = call.getOperand(i);
      if (v.getType() != ty)
        call.setOperand(i, memref::CastOp::create(b, call.getLoc(), ty, v));
    }
  });
  return success();
}

struct LowerEncoderPass
    : PassWrapper<LowerEncoderPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerEncoderPass)
  LowerEncoderPass() = default;
  LowerEncoderPass(const LowerEncoderPass &p) : PassWrapper(p) {}
  StringRef getArgument() const override { return "lower-encoder"; }
  StringRef getDescription() const override {
    return "Lower fused FP16 encoder operations to RVV and K3 IME";
  }
  Option<int> workers{*this, "workers", llvm::cl::init(8)};
  Option<bool> tcm{*this, "tcm", llvm::cl::init(false)};
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<LLVM::LLVMDialect, arith::ArithDialect, math::MathDialect,
             vector::VectorDialect, memref::MemRefDialect, scf::SCFDialect,
             buddy::ime::IMEDialect>();
  }
  void runOnOperation() override {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      auto attr = fn->getAttrOfType<StringAttr>("buddy.encoder");
      if (!attr) {
        if (fn.isPublic() && !fn.isExternal())
          fn->setAttr("llvm.emit_c_interface", UnitAttr::get(fn.getContext()));
        continue;
      }
      auto kind = attr.getValue();
      bool attn = kind == "flash_attention",
           embedding = kind == "embedding_layer_norm";
      if (fn.getNumResults() != 0 || !fn.isExternal() || !fn.isPrivate() ||
          workers <= 0 ||
          (!attn && !embedding && kind != "residual_layer_norm") ||
          fn.getNumArguments() != (attn || embedding ? 8 : 6) ||
          !llvm::all_of(fn.getArgumentTypes(),
                        [](Type ty) { return isa<MemRefType>(ty); })) {
        fn.emitError("Expected a bufferized encoder declaration");
        signalPassFailure();
        return;
      }
      if (!validSignature(fn, attn, embedding) || failed(refineLayout(fn))) {
        fn.emitError("Expected strided encoder operands with contiguous lanes");
        signalPassFailure();
        return;
      }
      EncoderBuilder builder(fn);
      if (attn)
        builder.attention(workers, tcm);
      else
        builder.norm(embedding);
      func::ReturnOp::create(builder.b, fn.getLoc());
      fn->removeAttr("buddy.encoder");
      fn->setAttr(
          "llvm.linkage",
          LLVM::LinkageAttr::get(fn.getContext(), LLVM::Linkage::Internal));
    }
  }
};
} // namespace
namespace mlir::buddy {
void registerLowerEncoderPass() { PassRegistration<LowerEncoderPass>(); }
} // namespace mlir::buddy

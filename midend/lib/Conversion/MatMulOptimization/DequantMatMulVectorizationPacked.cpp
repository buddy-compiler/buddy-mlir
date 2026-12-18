//===- DequantMatMulVectorizationPacked.cpp -------------------------------===//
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
// Packed INT8 GEMM for W8A16. Panels use [N / panel, K, panel].
//
//===----------------------------------------------------------------------===//

#include "DequantMatMulUtils.h"
#include "Dialect/IME/IMEDialect.h"
#include "Dialect/IME/IMEOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace {
class PackedPattern : public OpRewritePattern<linalg::MatmulOp> {
public:
  PackedPattern(MLIRContext *ctx, int64_t rows, int64_t width, bool a100)
      : OpRewritePattern(ctx), rows(rows), width(width), a100(a100) {}
  LogicalResult matchAndRewrite(linalg::MatmulOp op,
                                PatternRewriter &r) const override {
    auto panelAttr = op->getAttrOfType<IntegerAttr>("buddy.packed_panel");
    if (!panelAttr)
      return failure();
    int64_t panel = panelAttr.getInt();
    auto chain = findDequantChain(op.getInputs()[1], true);
    if (!chain || !hasExclusivePackedDequant(*chain, op))
      return failure();
    Value a = op.getInputs()[0], c = op.getOutputs()[0];
    auto at = dyn_cast<MemRefType>(a.getType());
    auto ct = dyn_cast<MemRefType>(c.getType());
    auto wt = dyn_cast<MemRefType>(chain->i8Weight.getType());
    auto st = dyn_cast<MemRefType>(chain->scale.getType());
    if (!at || !ct || !wt || !st || !at.hasStaticShape() ||
        !ct.hasStaticShape() || !wt.hasStaticShape() || at.getRank() != 2 ||
        ct.getRank() != 2 || wt.getRank() != 2 || st.getRank() != 2 ||
        st.getDimSize(0) != 1 || !at.getElementType().isF16() ||
        ct.getElementType() != at.getElementType() ||
        st.getElementType() != at.getElementType())
      return failure();
    int64_t m = at.getDimSize(0), k = at.getDimSize(1), n = ct.getDimSize(1);
    if (panel <= 0 || panel % width || n % panel ||
        wt.getShape() != ArrayRef<int64_t>({k, n}) || ct.getDimSize(0) != m ||
        st.getDimSize(1) != n || k % (a100 ? 8 : 128))
      return failure();
    if (a100 && m != 1 &&
        (m < 8 || m % 8 || panel % 32 || !at.getLayout().isIdentity() ||
         !ct.getLayout().isIdentity()))
      return failure();
    // This path preserves the existing prefill kernel's 128-term FP16 blocks.
    auto loc = op.getLoc();
    auto type = VectorType::get({width}, r.getF16Type());
    auto itype = VectorType::get({width}, r.getI8Type());
    auto meta =
        memref::ExtractStridedMetadataOp::create(r, loc, chain->i8Weight);
    auto flatType = MemRefType::get(
        {k * n}, r.getI8Type(),
        StridedLayoutAttr::get(r.getContext(), ShapedType::kDynamic, {1}));
    Value flat = memref::ReinterpretCastOp::create(
        r, loc, flatType, meta.getBaseBuffer(), meta.getOffset(),
        ArrayRef<OpFoldResult>{r.getIndexAttr(k * n)},
        ArrayRef<OpFoldResult>{r.getIndexAttr(1)});
    if (a100 && m == 1) {
      emitA100Head(r, loc, a, c, flat, chain->scale, k, n, panel, width);
    } else if (a100) {
      emitA100(r, loc, a, c, flat, chain->scale, m, k, n, panel);
    } else {
      auto idx = [&](int64_t v) -> Value {
        return arith::ConstantIndexOp::create(r, loc, v);
      };
      Value zero = idx(0), one = idx(1), pn = idx(panel), kn = idx(k),
            nn = idx(n), mn = idx(m), rs = idx(rows), vs = idx(width),
            kb = idx(128);
      Value z = arith::ConstantOp::create(r, loc, type, r.getZeroAttr(type));
      scf::ParallelOp::create(
          r, loc, ValueRange{zero}, ValueRange{nn}, ValueRange{pn},
          [&](OpBuilder &b, Location l, ValueRange ivs) {
            Value col = ivs[0];
            Value base = arith::MulIOp::create(b, l, col, kn);
            scf::ForOp::create(
                b, l, zero, kn, kb, ValueRange{},
                [&](OpBuilder &b, Location l, Value start, ValueRange) {
                  Value end = arith::AddIOp::create(b, l, start, kb);
                  scf::ForOp::create(
                      b, l, zero, mn, rs, ValueRange{},
                      [&](OpBuilder &b, Location l, Value row, ValueRange) {
                        scf::ForOp::create(
                            b, l, zero, pn, vs, ValueRange{},
                            [&](OpBuilder &b, Location l, Value sub,
                                ValueRange) {
                              Value outcol =
                                  arith::AddIOp::create(b, l, col, sub);
                              Value scale = vector::LoadOp::create(
                                  b, l, type, chain->scale,
                                  ValueRange{zero, outcol});
                              auto emitRows = [&](OpBuilder &b, int64_t count,
                                                  bool fused) {
                                SmallVector<Value> rr, init(count, z);
                                for (int64_t i = 0; i < count; i++) {
                                  Value ci =
                                      arith::ConstantIndexOp::create(b, l, i);
                                  rr.push_back(
                                      arith::AddIOp::create(b, l, row, ci));
                                }
                                auto sums = scf::ForOp::create(
                                    b, l, start, end, one, init,
                                    [&](OpBuilder &b, Location l, Value ki,
                                        ValueRange acc) {
                                      Value off =
                                          arith::MulIOp::create(b, l, ki, pn);
                                      off = arith::AddIOp::create(b, l, off,
                                                                  base);
                                      off =
                                          arith::AddIOp::create(b, l, off, sub);
                                      Value w = vector::LoadOp::create(
                                          b, l, itype, flat, ValueRange{off});
                                      w = arith::SIToFPOp::create(b, l, type,
                                                                  w);
                                      w = arith::MulFOp::create(b, l, w, scale);
                                      SmallVector<Value> next;
                                      for (int64_t i = 0; i < count; i++) {
                                        Value x = memref::LoadOp::create(
                                            b, l, a, ValueRange{rr[i], ki});
                                        x = vector::BroadcastOp::create(
                                            b, l, type, x);
                                        if (fused)
                                          next.push_back(vector::FMAOp::create(
                                              b, l, x, w, acc[i]));
                                        else {
                                          Value prod =
                                              arith::MulFOp::create(b, l, x, w);
                                          next.push_back(arith::AddFOp::create(
                                              b, l, acc[i], prod));
                                        }
                                      }
                                      scf::YieldOp::create(b, l, next);
                                    });
                                for (int64_t i = 0; i < count; i++) {
                                  Value old = vector::LoadOp::create(
                                      b, l, type, c, ValueRange{rr[i], outcol});
                                  Value sum = arith::AddFOp::create(
                                      b, l, old, sums.getResult(i));
                                  vector::StoreOp::create(
                                      b, l, sum, c, ValueRange{rr[i], outcol});
                                }
                              };
                              auto emitGroup = [&](OpBuilder &b,
                                                   int64_t count) {
                                if (m % 8) {
                                  Value boundary =
                                      arith::ConstantIndexOp::create(b, l,
                                                                     m - m % 8);
                                  Value full = arith::CmpIOp::create(
                                      b, l, arith::CmpIPredicate::ult, row,
                                      boundary);
                                  scf::IfOp::create(
                                      b, l, full,
                                      [&](OpBuilder &b, Location l) {
                                        emitRows(b, count, true);
                                        scf::YieldOp::create(b, l);
                                      },
                                      [&](OpBuilder &b, Location l) {
                                        emitRows(b, count, false);
                                        scf::YieldOp::create(b, l);
                                      });
                                } else
                                  emitRows(b, count, true);
                              };
                              // Static M allows a full microkernel plus a
                              // smaller final group.
                              if (m % rows) {
                                Value fullEnd = arith::ConstantIndexOp::create(
                                    b, l, m - m % rows);
                                Value full = arith::CmpIOp::create(
                                    b, l, arith::CmpIPredicate::ult, row,
                                    fullEnd);
                                scf::IfOp::create(
                                    b, l, full,
                                    [&](OpBuilder &b, Location l) {
                                      emitGroup(b, rows);
                                      scf::YieldOp::create(b, l);
                                    },
                                    [&](OpBuilder &b, Location l) {
                                      emitGroup(b, m % rows);
                                      scf::YieldOp::create(b, l);
                                    });
                              } else
                                emitGroup(b, rows);
                              scf::YieldOp::create(b, l);
                            });
                        scf::YieldOp::create(b, l);
                      });
                  scf::YieldOp::create(b, l);
                });
          });
    }
    r.eraseOp(op);
    auto eraseDead = [&](Value buffer, Operation *producer) {
      for (Operation *user : buffer.getUsers())
        if (user != producer && !isa<memref::DeallocOp>(user))
          return;
      SmallVector<Operation *> deallocs;
      for (Operation *user : buffer.getUsers())
        if (isa<memref::DeallocOp>(user))
          deallocs.push_back(user);
      for (auto *user : deallocs)
        r.eraseOp(user);
      r.eraseOp(producer);
      if (auto alloc = buffer.getDefiningOp<memref::AllocOp>())
        r.eraseOp(alloc);
    };
    eraseDead(chain->dequantBuf, chain->mulOp);
    if (chain->castOp)
      eraseDead(chain->castBuf, chain->castOp);
    return success();
  }

private:
  // K3's prefill pipeline uses the ordinary FP16 GEMV for a fused
  // dequant producer feeding a one-row head. Preserve its full-K FMA order.
  static void emitA100Head(PatternRewriter &r, Location loc, Value a, Value c,
                           Value weights, Value scales, int64_t k, int64_t n,
                           int64_t panel, int64_t width) {
    auto idx = [&](int64_t v) -> Value {
      return arith::ConstantIndexOp::create(r, loc, v);
    };
    Value zero = idx(0), one = idx(1), kn = idx(k), nn = idx(n);
    Value pn = idx(panel), step = idx(width);
    auto fv = VectorType::get({width}, r.getF16Type());
    auto iv = VectorType::get({width}, r.getI8Type());
    scf::ParallelOp::create(
        r, loc, ValueRange{zero}, ValueRange{nn}, ValueRange{step},
        [&](OpBuilder &b, Location l, ValueRange ivs) {
          Value col = ivs[0];
          Value base = arith::DivUIOp::create(b, l, col, pn);
          base = arith::MulIOp::create(b, l, base, kn);
          base = arith::MulIOp::create(b, l, base, pn);
          Value sub = arith::RemUIOp::create(b, l, col, pn);
          base = arith::AddIOp::create(b, l, base, sub);
          Value scale =
              vector::LoadOp::create(b, l, fv, scales, ValueRange{zero, col});
          Value initial =
              vector::LoadOp::create(b, l, fv, c, ValueRange{zero, col});
          auto sum = scf::ForOp::create(
              b, l, zero, kn, one, ValueRange{initial},
              [&](OpBuilder &b, Location l, Value ki, ValueRange acc) {
                Value off = arith::MulIOp::create(b, l, ki, pn);
                off = arith::AddIOp::create(b, l, off, base);
                Value w =
                    vector::LoadOp::create(b, l, iv, weights, ValueRange{off});
                w = arith::SIToFPOp::create(b, l, fv, w);
                w = arith::MulFOp::create(b, l, w, scale);
                Value x = memref::LoadOp::create(b, l, a, ValueRange{zero, ki});
                x = vector::BroadcastOp::create(b, l, fv, x);
                Value next = vector::FMAOp::create(b, l, x, w, acc[0]);
                scf::YieldOp::create(b, l, next);
              });
          vector::StoreOp::create(b, l, sum.getResult(0), c,
                                  ValueRange{zero, col});
        });
  }

  // Reuse the existing A100 FP32-accumulating GEMM. Only dequantize a
  // Kx32 panel per worker, rather than materializing full FP16 matrices.
  static void emitA100(PatternRewriter &r, Location loc, Value a, Value c,
                       Value weights, Value scales, int64_t m, int64_t k,
                       int64_t n, int64_t panel) {
    using namespace buddy::ime;
    auto idx = [&](int64_t v) -> Value {
      return arith::ConstantIndexOp::create(r, loc, v);
    };
    Value zero = idx(0), one = idx(1), eight = idx(8), thirtyTwo = idx(32);
    Value mn = idx(m), kn = idx(k), nn = idx(n), pn = idx(panel);
    auto f16 = r.getF16Type();
    Value packedA =
        memref::AllocOp::create(r, loc, MemRefType::get({m * k}, f16));
    scf::ParallelOp::create(
        r, loc, ValueRange{zero}, ValueRange{mn}, ValueRange{eight},
        [&](OpBuilder &b, Location l, ValueRange ivs) {
          Value row = ivs[0];
          Value rowBase = arith::MulIOp::create(b, l, row, kn);
          scf::ForOp::create(
              b, l, zero, kn, eight, ValueRange{},
              [&](OpBuilder &b, Location l, Value kb, ValueRange) {
                Value block = arith::MulIOp::create(b, l, kb, eight);
                block = arith::AddIOp::create(b, l, block, rowBase);
                scf::ForOp::create(
                    b, l, zero, eight, one, ValueRange{},
                    [&](OpBuilder &b, Location l, Value ri, ValueRange) {
                      Value sourceRow = arith::AddIOp::create(b, l, row, ri);
                      Value off = arith::MulIOp::create(b, l, ri, eight);
                      off = arith::AddIOp::create(b, l, off, block);
                      Value v = vector::LoadOp::create(
                          b, l, VectorType::get({8}, f16), a,
                          ValueRange{sourceRow, kb});
                      vector::StoreOp::create(b, l, v, packedA,
                                              ValueRange{off});
                      scf::YieldOp::create(b, l);
                    });
                scf::YieldOp::create(b, l);
              });
        });
    scf::ParallelOp::create(
        r, loc, ValueRange{zero}, ValueRange{nn}, ValueRange{thirtyTwo},
        [&](OpBuilder &b, Location l, ValueRange ivs) {
          Value column = ivs[0];
          Value panelIndex = arith::DivUIOp::create(b, l, column, pn);
          Value sub = arith::RemUIOp::create(b, l, column, pn);
          Value base = arith::MulIOp::create(b, l, panelIndex, kn);
          base = arith::MulIOp::create(b, l, base, pn);
          base = arith::AddIOp::create(b, l, base, sub);
          Value dequant =
              memref::AllocOp::create(b, l, MemRefType::get({k, 32}, f16));
          Value packedB =
              memref::AllocOp::create(b, l, MemRefType::get({k * 32}, f16));
          auto fv = VectorType::get({32}, f16);
          auto iv = VectorType::get({32}, b.getI8Type());
          Value scale = vector::LoadOp::create(b, l, fv, scales,
                                               ValueRange{zero, column});
          scf::ForOp::create(
              b, l, zero, kn, one, ValueRange{},
              [&](OpBuilder &b, Location l, Value ki, ValueRange) {
                Value off = arith::MulIOp::create(b, l, ki, pn);
                off = arith::AddIOp::create(b, l, off, base);
                Value w =
                    vector::LoadOp::create(b, l, iv, weights, ValueRange{off});
                w = arith::SIToFPOp::create(b, l, fv, w);
                w = arith::MulFOp::create(b, l, w, scale);
                vector::StoreOp::create(b, l, w, dequant, ValueRange{ki, zero});
                scf::YieldOp::create(b, l);
              });
          PackBF16Op::create(b, l, packedB, dequant, zero,
                             b.getI64IntegerAttr(k));
          scf::ForOp::create(
              b, l, zero, mn, eight, ValueRange{},
              [&](OpBuilder &b, Location l, Value row, ValueRange) {
                GemmF16Op::create(b, l, c, packedA, packedB, row, column,
                                  b.getI64IntegerAttr(k),
                                  b.getI64IntegerAttr(n));
                scf::YieldOp::create(b, l);
              });
          memref::DeallocOp::create(b, l, packedB);
          memref::DeallocOp::create(b, l, dequant);
        });
    memref::DeallocOp::create(r, loc, packedA);
  }
  int64_t rows, width;
  bool a100;
};
class PackedPass : public PassWrapper<PackedPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PackedPass)
  PackedPass() = default;
  PackedPass(const PackedPass &other) : PassWrapper(other) {}
  StringRef getArgument() const final {
    return "dequant-matmul-vectorization-packed";
  }
  StringRef getDescription() const final {
    return "W8A16 GEMM consuming offline N-panel INT8 weights";
  }
  void getDependentDialects(DialectRegistry &reg) const override {
    reg.insert<arith::ArithDialect, memref::MemRefDialect, scf::SCFDialect,
               vector::VectorDialect, buddy::ime::IMEDialect>();
  }
  void runOnOperation() override {
    if ((rows != 1 && rows != 2 && rows != 4 && rows != 8) || width < 1) {
      signalPassFailure();
      return;
    }
    RewritePatternSet patterns(&getContext());
    patterns.add<PackedPattern>(&getContext(), rows, width, a100);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
      return;
    }
    getOperation().walk([&](linalg::MatmulOp op) {
      if (op->hasAttr("buddy.packed_panel")) {
        op.emitError("unsupported packed W8A16 GEMM");
        signalPassFailure();
      }
    });
  }
  Option<bool> a100{
      *this, "a100-ime", llvm::cl::init(false),
      llvm::cl::desc("Use A100 panel dequantization and FP32 IME GEMM")};
  Option<int64_t> rows{*this, "rows", llvm::cl::init(4)};
  Option<int64_t> width{*this, "vector-size", llvm::cl::init(16)};
};
} // namespace
namespace mlir::buddy {
void registerDequantMatMulVectorizationPackedPass() {
  PassRegistration<PackedPass>();
}
} // namespace mlir::buddy

//===- MatMulToCBlas.cpp - Lower contiguous f32 GEMM to CBLAS -------------===//
//
// Licensed under the Apache License, Version 2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include <climits>

using namespace mlir;
namespace {
struct MatMulToCBlas : PassWrapper<MatMulToCBlas, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MatMulToCBlas)
  StringRef getArgument() const final { return "matmul-to-cblas"; }
  StringRef getDescription() const final {
    return "Lower host row-major bufferized f32 matrix multiplies to CBLAS";
  }
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<func::FuncDialect, memref::MemRefDialect>();
  }

  void runOnOperation() override {
    if (failed(lower<linalg::MatmulOp>(2, "buddy_cblas_sgemm")) ||
        failed(lower<linalg::BatchMatmulOp>(3, "buddy_cblas_batch_sgemm")))
      signalPassFailure();
  }

  template <typename Op> LogicalResult lower(int rank, StringRef name) {
    ModuleOp mod = getOperation();
    OpBuilder b(mod.getContext());
    const int64_t dyn = ShapedType::kDynamic;
    SmallVector<int64_t> dims(rank, dyn);
    auto desc =
        MemRefType::get(dims, b.getF32Type(),
                        StridedLayoutAttr::get(b.getContext(), dyn, dims));
    auto type = b.getFunctionType({desc, desc, desc}, {});
    auto fn = mod.lookupSymbol<func::FuncOp>(name);
    if (fn && fn.getFunctionType() != type) {
      fn.emitError("incompatible CBLAS runtime declaration");
      return failure();
    }
    mod.walk([&](Op op) {
      if (op.getNumResults() || op.hasUserDefinedMaps())
        return;
      for (Value operand : op->getOperands()) {
        auto t = dyn_cast<MemRefType>(operand.getType());
        if (!t || !t.hasStaticShape() || t.getRank() != rank ||
            !t.getElementType().isF32() || t.getMemorySpace())
          return;
        auto [strides, offset] = t.getStridesAndOffset();
        if ((!ShapedType::isDynamic(strides[rank - 1]) &&
             strides[rank - 1] != 1) ||
            (!ShapedType::isDynamic(strides[rank - 2]) &&
             strides[rank - 2] < t.getDimSize(rank - 1)) ||
            strides[rank - 2] > INT_MAX || t.getDimSize(rank - 2) > INT_MAX ||
            t.getDimSize(rank - 2) == 0 || t.getDimSize(rank - 1) == 0)
          return;
      }
      if (!fn) {
        b.setInsertionPointToStart(mod.getBody());
        fn = func::FuncOp::create(b, op.getLoc(), name, type);
        fn.setPrivate();
        fn->setAttr("llvm.emit_c_interface", b.getUnitAttr());
      }
      b.setInsertionPoint(op);
      SmallVector<Value> args;
      for (Value operand : op->getOperands())
        args.push_back(memref::CastOp::create(b, op.getLoc(), desc, operand));
      func::CallOp::create(b, op.getLoc(), fn, args);
      op.erase();
    });
    return success();
  }
};
} // namespace

namespace mlir::buddy {
void registerMatMulToCBlasPass() { PassRegistration<MatMulToCBlas>(); }
} // namespace mlir::buddy

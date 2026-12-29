//===- GemmSchedule.cpp - Schedule packed RVV GEMM ------------------------===//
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
// Emits panel packing and microkernel calls for serial and parallel GEMM.
//
//===----------------------------------------------------------------------===//

#include "RVUK/RVUK.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include <limits>

using namespace mlir;
using namespace buddy::rvuk;

namespace {
// Emit ordinary calls to the public packers and GEMM named by variant
// selection. The optional libgomp team partitions independent output
// rectangles.
struct DenseGemmSchedule {
  OpBuilder b;
  Location loc;
  ModuleOp module;
  Type elem, ptr;
  int64_t m, k, n;
  bool transposeB, parallel;
  std::string variant;
  DenseGemmSchedule(GemmOp op, bool transposed, bool parallel)
      : b(op), loc(op.getLoc()), module(op->getParentOfType<ModuleOp>()),
        elem(op.getD().getType().getElementType()),
        ptr(LLVM::LLVMPointerType::get(op.getContext())),
        m(op.getD().getType().getDimSize(0)),
        k(cast<MemRefType>(op.getA().getType()).getDimSize(1)),
        n(op.getD().getType().getDimSize(1)), transposeB(transposed),
        parallel(parallel), variant(op.getVariant()->str()) {}
  Value constant(int64_t v) {
    return arith::ConstantIntOp::create(b, loc, v, 64);
  }
  Value add(Value x, Value y) { return arith::AddIOp::create(b, loc, x, y); }
  Value sub(Value x, Value y) { return arith::SubIOp::create(b, loc, x, y); }
  Value mul(Value x, Value y) { return arith::MulIOp::create(b, loc, x, y); }
  Value div(Value x, Value y) { return arith::DivUIOp::create(b, loc, x, y); }
  Value ceilDiv(Value x, Value y) {
    return div(add(x, sub(y, constant(1))), y);
  }
  Value min(Value x, Value y) { return arith::MinUIOp::create(b, loc, x, y); }
  Value offset(Value p, Value i, Type t) {
    return LLVM::GEPOp::create(b, loc, ptr, t, p, ArrayRef<LLVM::GEPArg>{i});
  }
  Value address(Value v) {
    auto meta = memref::ExtractStridedMetadataOp::create(b, loc, v);
    Value addr = memref::ExtractAlignedPointerAsIndexOp::create(b, loc, v);
    Value integer = arith::IndexCastOp::create(b, loc, b.getI64Type(), addr);
    Value raw = LLVM::IntToPtrOp::create(b, loc, ptr, integer);
    return offset(
        raw,
        arith::IndexCastOp::create(b, loc, b.getI64Type(), meta.getOffset()),
        elem);
  }
  func::CallOp call(StringRef name, TypeRange result, ValueRange args) {
    if (!module.lookupSymbol(name)) {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(module.getBody());
      func::FuncOp::create(b, loc, name,
                           b.getFunctionType(args.getTypes(), result))
          .setPrivate();
    }
    return func::CallOp::create(b, loc, name, result, args);
  }
  void loop(Value lo, Value hi, Value step, function_ref<void(Value)> body) {
    OpBuilder::InsertionGuard guard(b);
    auto op = scf::ForOp::create(b, loc, lo, hi, step);
    b.setInsertionPointToStart(op.getBody());
    body(op.getInductionVar());
  }
  void partition(Value count, Value id, Value threads,
                 function_ref<void(Value)> body) {
    loop(div(mul(count, id), threads),
         div(mul(count, add(id, constant(1))), threads), constant(1), body);
  }
  void compute(Value rows, Value cols, Value depth, Value a, Value lda,
               Value bptr, Value ldb, Value out, Value outputStride) {
    const double inf = std::numeric_limits<double>::infinity();
    Value low = arith::ConstantOp::create(b, loc, b.getFloatAttr(elem, -inf));
    Value high = arith::ConstantOp::create(b, loc, b.getFloatAttr(elem, inf));
    Value zero = constant(0), null = LLVM::ZeroOp::create(b, loc, ptr);
    call("tqt_run_" + variant, {},
         {rows, cols, depth, a, lda, zero, bptr, ldb, zero, null, zero, out,
          outputStride, null, low, high});
  }
  void singleRow(Value a, Value rhs, Value out, Value id, Value threads) {
    // Contiguous output bands avoid interleaved stores between workers.
    // Each worker issues a single GEMM for its band. Row grouping also
    // keeps a short vector tail from being paid once per output tile.
    Value block = constant(8);
    Value groups = ceilDiv(constant(n), block);
    Value first = min(constant(n), mul(div(mul(groups, id), threads), block));
    Value end =
        min(constant(n),
            mul(div(mul(groups, add(id, constant(1))), threads), block));
    Value width = sub(end, first);
    Value band = offset(rhs, mul(first, constant(transposeB ? k : 1)), elem);
    if (transposeB && elem.isF32()) {
      // (A B^T)^T = B A^T. Both inputs are contiguous along K and
      // the public NN kernel processes eight independent rows at once.
      compute(width, constant(1), constant(k), band, constant(k), a,
              constant(1), offset(out, first, elem), constant(1));
    } else {
      compute(constant(1), width, constant(k), a, constant(k), band,
              constant(transposeB ? k : n), offset(out, first, elem),
              constant(n));
    }
  }
  void body(ArrayRef<Value> args, Value id, Value threads) {
    Value a = args[0], rhs = args[1], out = args[2];
    if (m == 1)
      return singleRow(a, rhs, out, id, threads);
    Value packedA = args[3], packedB = args[4];
    Value colStep =
        call("tqt_get_n_step_" + variant, b.getI64Type(), {}).getResult(0);
    Value rowPanels = constant((m + 7) / 8),
          colPanels = ceilDiv(constant(n), colStep);
    partition(rowPanels, id, threads, [&](Value i) {
      Value row = mul(i, constant(8));
      call("tqt_run_a_pack_" + variant, {},
           {min(constant(8), sub(constant(m), row)), constant(k), constant(k),
            constant(k), constant(0), offset(a, mul(row, constant(k)), elem),
            offset(packedA, mul(row, constant(k)), elem)});
    });
    partition(colPanels, id, threads, [&](Value j) {
      Value col = mul(j, colStep);
      call((transposeB ? "tqt_run_bt_pack_" : "tqt_run_b_pack_") + variant, {},
           {min(colStep, sub(constant(n), col)), constant(k),
            constant(transposeB ? k : n), constant(k), constant(0),
            offset(rhs, mul(col, constant(transposeB ? k : 1)), elem),
            offset(packedB, mul(col, constant(k)), elem)});
    });
    if (parallel)
      call("GOMP_barrier", {}, {});
    // Start with cache-sized rectangles, then split them for small matrices.
    Value rowBlock = constant(32), colBlock = mul(colStep, constant(8));
    Value splitTiles = arith::CmpIOp::create(
        b, loc, arith::CmpIPredicate::ult,
        mul(constant((m + 31) / 32), ceilDiv(constant(n), colBlock)), threads);
    rowBlock =
        arith::SelectOp::create(b, loc, splitTiles, constant(8), rowBlock);
    colBlock = arith::SelectOp::create(
        b, loc, splitTiles,
        mul(ceilDiv(colPanels, ceilDiv(threads, rowPanels)), colStep),
        colBlock);
    Value multithreaded = arith::CmpIOp::create(
        b, loc, arith::CmpIPredicate::ugt, threads, constant(1));
    if (elem.isF32()) {
      Value rem = arith::RemUIOp::create(b, loc, rowPanels, threads);
      Value evenRows = arith::AndIOp::create(
          b, loc, multithreaded,
          arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, rem,
                                constant(0)));
      rowBlock = arith::SelectOp::create(
          b, loc, evenRows, mul(div(rowPanels, threads), constant(8)),
          rowBlock);
      colBlock = arith::SelectOp::create(b, loc, evenRows,
                                         mul(colStep, constant(8)), colBlock);
    }
    Value colTiles = ceilDiv(constant(n), colBlock);
    partition(
        mul(ceilDiv(constant(m), rowBlock), colTiles), id, threads,
        [&](Value tile) {
          Value rowTile = div(tile, colTiles),
                colTile = arith::RemUIOp::create(b, loc, tile, colTiles);
          // Stagger neighboring row tiles to avoid contending for the same B
          // panel.
          if (elem.isF16() && m >= 512 && k >= 512)
            colTile = arith::SelectOp::create(
                b, loc, multithreaded,
                arith::RemUIOp::create(b, loc, add(colTile, rowTile), colTiles),
                colTile);
          Value row = mul(rowTile, rowBlock), col = mul(colTile, colBlock);
          compute(min(rowBlock, sub(constant(m), row)),
                  min(colBlock, sub(constant(n), col)), constant(k),
                  offset(packedA, mul(row, constant(k)), elem), constant(k),
                  offset(packedB, mul(col, constant(k)), elem), constant(k),
                  offset(out, add(mul(row, constant(n)), col), elem),
                  constant(n));
        });
  }
  void emit(GemmOp op) {
    SmallVector<Value> buffers,
        args{address(op.getA()), address(op.getB()), address(op.getD())};
    auto alloc = [&](int64_t count) {
      auto ty = MemRefType::get({count}, elem);
      auto v = memref::AllocOp::create(b, loc, ty, ValueRange{},
                                       b.getI64IntegerAttr(64));
      buffers.push_back(v);
      return address(v);
    };
    Value dest = args[2];
    // The output may alias either input. Packed panels already take a snapshot.
    if (m == 1)
      args[2] = alloc(n);
    else {
      args.push_back(alloc(m * k));
      args.push_back(alloc(n * k));
    }
    if (!parallel)
      body(args, constant(0), constant(1));
    else {
      auto ty = b.getFunctionType({ptr}, {});
      func::FuncOp worker;
      {
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToEnd(module.getBody());
        unsigned suffix = 0;
        auto name = SymbolTable::generateSymbolName<32>(
            "torq_gemm_worker",
            [&](StringRef s) { return module.lookupSymbol(s) != nullptr; },
            suffix);
        worker = func::FuncOp::create(b, loc, name, ty);
        worker.setPrivate();
        auto *block = worker.addEntryBlock();
        b.setInsertionPointToStart(block);
        SmallVector<Value> params;
        for (unsigned i = 0; i < args.size(); ++i)
          params.push_back(LLVM::LoadOp::create(
              b, loc, ptr, offset(block->getArgument(0), constant(i), ptr)));
        auto team = [&](StringRef name) -> Value {
          auto v = call(name, b.getI32Type(), {}).getResult(0);
          return arith::ExtUIOp::create(b, loc, b.getI64Type(), v);
        };
        Value id = team("omp_get_thread_num"),
              threads = team("omp_get_num_threads");
        body(params, id, threads);
        func::ReturnOp::create(b, loc);
      }
      Value ctx =
          LLVM::AllocaOp::create(b, loc, ptr, ptr, constant(args.size()), 0);
      for (auto [i, v] : llvm::enumerate(args))
        LLVM::StoreOp::create(b, loc, v, offset(ctx, constant(i), ptr));
      Value fn = func::ConstantOp::create(b, loc, ty, worker.getSymName());
      Value fp = UnrealizedConversionCastOp::create(b, loc, TypeRange{ptr},
                                                    ValueRange{fn})
                     .getResult(0);
      Value zero = arith::ConstantIntOp::create(b, loc, 0, 32);
      call("GOMP_parallel", {}, {fp, ctx, zero, zero});
    }
    if (m == 1)
      LLVM::MemcpyOp::create(b, loc, dest, args[2],
                             constant(n * (elem.getIntOrFloatBitWidth() / 8)),
                             false);
    for (Value v : buffers)
      memref::DeallocOp::create(b, loc, v);
    op.erase();
  }
};
} // namespace
namespace buddy::rvuk {
void emitDenseSchedule(GemmOp op, bool transposed, bool parallel) {
  DenseGemmSchedule(op, transposed, parallel).emit(op);
}
} // namespace buddy::rvuk

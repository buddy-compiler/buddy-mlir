//===- EliminateMemRefCopy.cpp - Eliminate redundant memref.copy ----------===//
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
// This pass eliminates redundant memref.copy operations that copy from function
// arguments to newly allocated memrefs. Instead, it replaces all uses of the
// allocated memref with the original argument, enabling in-place modifications.
//
// Pattern matched:
//   %alloc = memref.alloc() : memref<...>
//   memref.copy %arg, %alloc : memref<...> to memref<...>
//   // ... uses of %alloc ...
//
// Transformed to:
//   // ... uses of %arg (replacing %alloc) ...
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;

namespace {

static bool isFunctionArgument(Value value) {
  auto arg = dyn_cast<BlockArgument>(value);
  if (!arg)
    return false;
  return isa<func::FuncOp>(arg.getOwner()->getParentOp());
}

static Value getFunctionArgumentRoot(Value value) {
  if (isFunctionArgument(value))
    return value;

  if (auto castOp = value.getDefiningOp<memref::CastOp>())
    return getFunctionArgumentRoot(castOp.getSource());

  if (auto reinterpretOp = value.getDefiningOp<memref::ReinterpretCastOp>())
    return getFunctionArgumentRoot(reinterpretOp.getSource());

  if (auto result = dyn_cast<OpResult>(value)) {
    if (auto metadataOp =
            dyn_cast<memref::ExtractStridedMetadataOp>(result.getOwner()))
      return getFunctionArgumentRoot(metadataOp.getSource());
  }

  return {};
}

static bool isAliasOfFunctionArgument(Value value) {
  return static_cast<bool>(getFunctionArgumentRoot(value));
}

static bool areAllUsesDominatedBy(Value value, Operation *dominator,
                                  DominanceInfo &dominance) {
  for (OpOperand &use : value.getUses()) {
    if (!dominance.dominates(dominator, use.getOwner()))
      return false;
  }
  return true;
}

// The access the callee of `use` (an argument of a call) declares for that
// argument with bufferization.access ("read", "write", "read-write"), or ""
// if it declares none or the callee is unknown.
static StringRef calleeAccess(OpOperand &use) {
  auto call = dyn_cast<CallOpInterface>(use.getOwner());
  if (!call)
    return "";
  auto callee =
      dyn_cast_if_present<FunctionOpInterface>(call.resolveCallable());
  OperandRange args = call.getArgOperands();
  unsigned index = use.getOperandNumber();
  if (!callee || args.empty() || index < args.getBeginOperandIndex() ||
      index - args.getBeginOperandIndex() >= callee.getNumArguments())
    return "";
  auto access = callee.getArgAttrOfType<StringAttr>(
      index - args.getBeginOperandIndex(), "bufferization.access");
  return access ? access.getValue() : "";
}

// Whether the memory of `value` may be written by an operation other than
// `ignored`: through a write effect on it or on a view of it, by an operation
// whose effects are unknown (a terminator that yields it out of a region
// included), or by a callee it is passed to (unless the callee declares the
// argument read only). Returning it from the function is not a write.
static bool mayBeWritten(Value value, Operation *ignored) {
  for (OpOperand &use : value.getUses()) {
    Operation *user = use.getOwner();
    if (user == ignored || isa<memref::DeallocOp, func::ReturnOp>(user))
      continue;
    if (isa<CallOpInterface>(user)) {
      if (calleeAccess(use) != "read")
        return true;
      continue;
    }
    if (isa<ViewLikeOpInterface, memref::CastOp,
            memref::ExtractStridedMetadataOp>(user)) {
      for (Value result : user->getResults())
        if (isa<BaseMemRefType>(result.getType()) &&
            mayBeWritten(result, ignored))
          return true;
      continue;
    }
    auto effects = dyn_cast<MemoryEffectOpInterface>(user);
    if (!effects)
      return true;
    SmallVector<MemoryEffects::EffectInstance> instances;
    effects.getEffectsOnValue(value, instances);
    if (llvm::any_of(instances, [](const MemoryEffects::EffectInstance &e) {
          return isa<MemoryEffects::Write>(e.getEffect());
        }))
      return true;
  }
  return false;
}

// Whether `value`, or a view or cast of it, is returned by the function
// (func.return; not a terminator of a nested region, such as scf.yield).
static bool isReturned(Value value) {
  for (OpOperand &use : value.getUses()) {
    Operation *user = use.getOwner();
    if (isa<func::ReturnOp>(user))
      return true;
    if (isa<ViewLikeOpInterface, memref::CastOp>(user))
      for (Value result : user->getResults())
        if (isa<BaseMemRefType>(result.getType()) && isReturned(result))
          return true;
  }
  return false;
}

// Whether the function hands `value` (or a view or cast of it) back to its
// caller as an updated buffer: it returns it, or gives it to a kernel that
// updates it in place and hands it back, which is the ABI of the K3 attention
// kernel: the callee declares the argument "write" or "read-write"
// (bufferization.access) and the call returns a buffer of the argument's
// shape and element type, which the function returns.
static bool isHandedBack(Value value) {
  for (OpOperand &use : value.getUses()) {
    Operation *user = use.getOwner();
    if (isa<func::ReturnOp>(user))
      return true;
    StringRef access = calleeAccess(use);
    if (access == "write" || access == "read-write") {
      auto type = cast<ShapedType>(value.getType());
      for (Value result : user->getResults()) {
        auto resultType = dyn_cast<ShapedType>(result.getType());
        if (resultType && resultType.getShape() == type.getShape() &&
            resultType.getElementType() == type.getElementType() &&
            isReturned(result))
          return true;
      }
      continue;
    }
    if (isa<ViewLikeOpInterface, memref::CastOp>(user))
      for (Value result : user->getResults())
        if (isa<BaseMemRefType>(result.getType()) && isHandedBack(result))
          return true;
  }
  return false;
}

// A copy of an argument into an allocation that is only copied on, once, by
// a later copy of the same block, with nothing between the two that may
// write memory:
//   memref.copy %arg, %a
//   %b = memref.alloc()
//   memref.copy %a, %b
//   memref.dealloc %a
// (bufferization's snapshot of a KV cache before its update), where %b is an
// allocation. The second copy reads the argument instead, and %a and the
// first copy go: the second copy is then an argument-to-allocation copy the
// pattern eliminates if %b is updated and handed back. Exact for any layout of
// the argument.
static LogicalResult forwardReadOnlyCopy(memref::CopyOp copyOp,
                                         memref::AllocOp allocOp,
                                         PatternRewriter &rewriter) {
  memref::CopyOp next;
  SmallVector<memref::DeallocOp> deallocs;
  for (OpOperand &use : allocOp->getUses()) {
    Operation *user = use.getOwner();
    if (user == copyOp.getOperation())
      continue;
    if (auto dealloc = dyn_cast<memref::DeallocOp>(user)) {
      deallocs.push_back(dealloc);
      continue;
    }
    auto copy = dyn_cast<memref::CopyOp>(user);
    if (!copy || copy.getSource() != allocOp.getResult() || next)
      return failure();
    next = copy;
  }
  // The second copy's target must be a fresh allocation, so that it cannot
  // overlap the argument it is going to read.
  if (!next || !next.getTarget().getDefiningOp<memref::AllocOp>() ||
      next->getBlock() != copyOp->getBlock() || !copyOp->isBeforeInBlock(next))
    return failure();
  for (Operation *op = copyOp->getNextNode(); op != next.getOperation();
       op = op->getNextNode())
    if (!isa<memref::AllocOp>(op) && !isMemoryEffectFree(op))
      return failure();

  rewriter.modifyOpInPlace(
      next, [&] { next.getSourceMutable().assign(copyOp.getSource()); });
  for (memref::DeallocOp dealloc : deallocs)
    rewriter.eraseOp(dealloc);
  rewriter.eraseOp(copyOp);
  rewriter.eraseOp(allocOp);
  return success();
}

// Whether the memory of the function argument `root` is used, through
// `root` or a view, cast or metadata of it, by an operation after `copyOp`
// other than `copyOp` itself.
static bool isUsedAfter(Value root, Operation *copyOp, DominanceInfo &dom) {
  SmallVector<Value> worklist = {root};
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    for (Operation *user : value.getUsers()) {
      if (user == copyOp)
        continue;
      if (isa<ViewLikeOpInterface, memref::CastOp,
              memref::ExtractStridedMetadataOp>(user)) {
        for (Value result : user->getResults())
          if (isa<BaseMemRefType>(result.getType()))
            worklist.push_back(result);
        continue;
      }
      if (dom.properlyDominates(copyOp, user))
        return true;
    }
  }
  return false;
}

// Pattern to eliminate memref.copy from function arguments to allocations
struct EliminateMemRefCopyPattern : public OpRewritePattern<memref::CopyOp> {
  using OpRewritePattern<memref::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CopyOp copyOp,
                                PatternRewriter &rewriter) const override {
    // Check if the source is a function argument
    Value source = copyOp.getSource();
    Value dest = copyOp.getTarget();

    // Check if the source is a function argument or an alias rooted at one.
    if (!isAliasOfFunctionArgument(source))
      return failure();

    // Replacing the snapshot allocation with the source argument is unsafe if
    // the original source is also modified elsewhere. In particular, a swap
    // lowers to two argument-to-allocation snapshots followed by copies back
    // to both arguments. Eliminating the snapshots makes the second copy read
    // the value written by the first one.
    Value sourceRoot = getFunctionArgumentRoot(source);
    func::FuncOp func = copyOp->getParentOfType<func::FuncOp>();
    bool sourceIsExternallyModified = false;
    func.walk([&](Operation *operation) {
      if (operation == copyOp.getOperation())
        return WalkResult::advance();

      if (auto otherCopy = dyn_cast<memref::CopyOp>(operation)) {
        if (getFunctionArgumentRoot(otherCopy.getTarget()) == sourceRoot) {
          sourceIsExternallyModified = true;
          return WalkResult::interrupt();
        }
      } else if (auto store = dyn_cast<memref::StoreOp>(operation)) {
        if (getFunctionArgumentRoot(store.getMemRef()) == sourceRoot) {
          sourceIsExternallyModified = true;
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    });
    if (sourceIsExternallyModified)
      return failure();

    // Check if destination is an allocation
    memref::AllocOp allocOp = dest.getDefiningOp<memref::AllocOp>();
    if (!allocOp)
      return failure();

    // The copy is replaced by the argument itself only for a buffer the
    // function updates in place and hands back: the allocation is written and
    // returned, or given to a kernel that updates it in place (a KV cache; the
    // session passes those whole, at offset 0, and takes results that alias
    // its inputs). The replacement casts the
    // argument to the allocation's identity layout, which holds only at
    // offset 0: a parameter, a view of the packed parameter buffer at its own
    // offset, is never returned. Otherwise the copy stays: a copy only read
    // reads the argument at its true offset (unless it only feeds another
    // copy: forwardReadOnlyCopy), and a copy modified but not returned keeps
    // the argument intact.
    Value allocResult = allocOp.getResult();
    if (!mayBeWritten(allocResult, copyOp.getOperation()))
      return forwardReadOnlyCopy(copyOp, allocOp, rewriter);
    if (!isHandedBack(allocResult))
      return failure();
    // Writing the allocation's updates into the argument would also change
    // what is read from the argument after the copy (the old state of an
    // in-place kernel, still read by the caller's graph): keep the copy.
    {
      DominanceInfo argDominance(copyOp->getParentOp());
      if (isUsedAfter(sourceRoot, copyOp.getOperation(), argDominance))
        return failure();
    }

    // Verify that the types are compatible (same shape and element type)
    auto sourceType = dyn_cast<MemRefType>(source.getType());
    auto destType = dyn_cast<MemRefType>(dest.getType());
    if (!sourceType || !destType)
      return failure();

    // Check element types match
    if (sourceType.getElementType() != destType.getElementType())
      return failure();

    // Check shapes match (allowing for different layouts)
    if (sourceType.getShape() != destType.getShape())
      return failure();

    // Collect all uses of the allocation. A few bufferization patterns create
    // a cast of the allocation before the copy and only use that cast after
    // the copy. Rebuild those casts from the replacement value so the copy can
    // still be eliminated without violating dominance.
    SmallVector<OpOperand *> dominatedUses;
    SmallVector<memref::CastOp> preCopyCasts;
    SmallVector<memref::DeallocOp> deallocs;
    DominanceInfo dominance(allocOp->getParentOp());
    for (OpOperand &use : allocOp->getUses()) {
      // Skip the copy operation itself
      if (use.getOwner() == copyOp.getOperation())
        continue;
      // The allocation will be removed, so its dealloc should be removed too.
      // Retargeting it to a function argument alias is invalid.
      if (auto deallocOp = dyn_cast<memref::DeallocOp>(use.getOwner())) {
        deallocs.push_back(deallocOp);
        continue;
      }

      if (dominance.dominates(copyOp.getOperation(), use.getOwner())) {
        dominatedUses.push_back(&use);
        continue;
      }

      auto castOp = dyn_cast<memref::CastOp>(use.getOwner());
      if (!castOp || use.getOperandNumber() != 0 ||
          !areAllUsesDominatedBy(castOp.getResult(), copyOp.getOperation(),
                                 dominance))
        return failure();

      preCopyCasts.push_back(castOp);
    }

    // Check if source has strided layout and needs conversion
    // We need to ensure the most minor dimension has unit stride for
    // vector.load
    Value replacementValue = source;

    // Check if source has a strided layout
    if (auto stridedLayout =
            dyn_cast<StridedLayoutAttr>(sourceType.getLayout())) {
      ArrayRef<int64_t> strides = stridedLayout.getStrides();
      if (!strides.empty()) {
        // Check if the most minor dimension (last stride) is not 1
        int64_t lastStride = strides.back();
        if (ShapedType::isDynamic(lastStride) || lastStride != 1) {
          // Use ExtractStridedMetadataOp to get actual stride values
          // This ensures we preserve the correct strides from the source
          Location loc = copyOp.getLoc();
          OpBuilder builder(rewriter);
          builder.setInsertionPoint(copyOp);

          // Extract metadata to get actual stride values
          auto metadata =
              memref::ExtractStridedMetadataOp::create(builder, loc, source);

          // Get the rank
          int64_t rank = sourceType.getRank();

          // Build sizes from shape
          SmallVector<OpFoldResult> sizes;
          sizes.reserve(rank);
          auto metadataSizes = metadata.getSizes();
          for (auto [idx, dim] : llvm::enumerate(sourceType.getShape())) {
            if (ShapedType::isDynamic(dim))
              sizes.push_back(metadataSizes[idx]);
            else
              sizes.push_back(builder.getIndexAttr(dim));
          }

          // Build strides: preserve all strides except the last one (set to 1)
          SmallVector<OpFoldResult> stridesOfr;
          stridesOfr.reserve(rank);
          auto metadataStrides = metadata.getStrides();
          for (auto [idx, stride] : llvm::enumerate(strides)) {
            if (static_cast<int64_t>(idx) == rank - 1) {
              // Last stride: set to 1
              stridesOfr.push_back(builder.getIndexAttr(1));
              continue;
            }
            // Preserve original stride
            if (ShapedType::isDynamic(stride))
              stridesOfr.push_back(metadataStrides[idx]);
            else
              stridesOfr.push_back(builder.getIndexAttr(stride));
          }

          // Get offset
          OpFoldResult offset;
          if (ShapedType::isDynamic(stridedLayout.getOffset()))
            offset = metadata.getOffset();
          else
            offset = builder.getIndexAttr(stridedLayout.getOffset());

          // Create tightened layout with last stride = 1
          SmallVector<int64_t> tightenedStrides(strides.begin(), strides.end());
          tightenedStrides.back() = 1;
          auto tightenedLayout = StridedLayoutAttr::get(
              sourceType.getContext(), stridedLayout.getOffset(),
              tightenedStrides);
          auto tightenedType = MemRefType::get(
              sourceType.getShape(), sourceType.getElementType(),
              tightenedLayout, sourceType.getMemorySpace());

          // Create reinterpret_cast with tightened layout
          Value tightened = memref::ReinterpretCastOp::create(
              builder, loc, tightenedType, metadata.getBaseBuffer(), offset,
              sizes, stridesOfr);

          // Then cast to static layout type (no layout information)
          // This ensures compatibility with function signatures
          MemRefType finalType = MemRefType::get(
              sourceType.getShape(), sourceType.getElementType(),
              MemRefLayoutAttrInterface(), // No layout = static layout
              sourceType.getMemorySpace());

          replacementValue =
              memref::CastOp::create(builder, loc, finalType, tightened);
        }
      }
    }

    // Rebuild pre-copy casts at the copy position using the replacement value.
    rewriter.setInsertionPoint(copyOp);
    SmallVector<Operation *> aliasOpsToErase;
    for (memref::CastOp castOp : preCopyCasts) {
      Value aliasReplacement = replacementValue;
      Type aliasType = castOp.getResult().getType();
      if (aliasReplacement.getType() != aliasType)
        aliasReplacement = memref::CastOp::create(rewriter, castOp.getLoc(),
                                                  aliasType, aliasReplacement);
      castOp.getResult().replaceAllUsesWith(aliasReplacement);
      aliasOpsToErase.push_back(castOp.getOperation());
    }

    // Replace all uses of the allocation with the replacement value
    for (OpOperand *use : dominatedUses) {
      use->set(replacementValue);
    }

    // Erase the copy operation
    rewriter.eraseOp(copyOp);

    for (Operation *aliasOp : aliasOpsToErase) {
      if (aliasOp->use_empty())
        rewriter.eraseOp(aliasOp);
    }

    for (memref::DeallocOp deallocOp : deallocs)
      rewriter.eraseOp(deallocOp);

    // Erase the allocation if it has no more uses
    if (allocOp->use_empty()) {
      rewriter.eraseOp(allocOp);
    }

    return success();
  }
};

class EliminateMemRefCopyPass
    : public PassWrapper<EliminateMemRefCopyPass, OperationPass<func::FuncOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EliminateMemRefCopyPass)
  StringRef getArgument() const final { return "eliminate-memref-copy"; }
  StringRef getDescription() const final {
    return "Eliminate redundant memref.copy operations from function arguments "
           "to allocations.";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    MLIRContext *ctx = func.getContext();
    RewritePatternSet patterns(ctx);
    patterns.add<EliminateMemRefCopyPattern>(ctx);

    GreedyRewriteConfig config;
    config.setStrictness(GreedyRewriteStrictness::AnyOp);
    (void)applyPatternsGreedily(func, std::move(patterns), config);
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<memref::MemRefDialect>();
  }
};
// The operations that access the memory of `value`, or of a view of it, with
// the operand they access it through. Fails on operations through which the
// memory may be reached later under another name: calls, terminators and
// everything that returns a memref and is not a view.
static LogicalResult collectAccesses(Value value,
                                     SmallVectorImpl<OpOperand *> &accesses) {
  for (OpOperand &use : value.getUses()) {
    Operation *user = use.getOwner();
    if (isa<ViewLikeOpInterface, memref::CastOp>(user)) {
      for (Value result : user->getResults())
        if (failed(collectAccesses(result, accesses)))
          return failure();
      continue;
    }
    if (isa<CallOpInterface>(user) || user->hasTrait<OpTrait::IsTerminator>() ||
        !isa<MemoryEffectOpInterface>(user) ||
        llvm::any_of(user->getResultTypes(), llvm::IsaPred<BaseMemRefType>))
      return failure();
    accesses.push_back(&use);
  }
  return success();
}

// Whether `copy` copies a part of `from` to the same part of `to`.
static bool copiesSamePart(memref::CopyOp copy, Value from, Value to) {
  auto source = copy.getSource().getDefiningOp<memref::SubViewOp>();
  auto target = copy.getTarget().getDefiningOp<memref::SubViewOp>();
  return source && target && source.getSource() == from &&
         target.getSource() == to && source.getType() == target.getType() &&
         source.getMixedOffsets() == target.getMixedOffsets() &&
         source.getMixedSizes() == target.getMixedSizes() &&
         source.getMixedStrides() == target.getMixedStrides();
}

// A copy of a whole allocation into another one, where the first is dead
// afterwards:
//   memref.copy %a, %b
//   memref.copy %a[part], %b[part]    (any number, none included)
//   ... uses of %b ...
// %b becomes %a and the copies go. Bufferization writes concatenations this
// way when they are passed to external functions, whose results it has to
// assume to alias their arguments. Runs before the deallocations are inserted.
struct ReuseCopiedAllocPattern : public OpRewritePattern<memref::CopyOp> {
  using OpRewritePattern<memref::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CopyOp copyOp,
                                PatternRewriter &rewriter) const override {
    auto from = copyOp.getSource().getDefiningOp<memref::AllocOp>();
    auto to = copyOp.getTarget().getDefiningOp<memref::AllocOp>();
    Block *block = copyOp->getBlock();
    if (!from || !to || from == to || from.getType() != to.getType() ||
        from.getAlignment() != to.getAlignment() || from->getBlock() != block ||
        to->getBlock() != block ||
        !llvm::equal(from->getOperands(), to->getOperands()))
      return failure();

    SmallVector<OpOperand *> accesses;
    if (failed(collectAccesses(from, accesses)))
      return failure();
    // After the copy `from` is only read, by copies of its parts.
    SetVector<Operation *> parts;
    Operation *last = copyOp;
    for (OpOperand *use : accesses) {
      Operation *user = use->getOwner();
      Operation *ancestor = block->findAncestorOpInBlock(*user);
      if (!ancestor)
        return failure();
      if (user == copyOp || ancestor->isBeforeInBlock(copyOp))
        continue;
      auto part = dyn_cast<memref::CopyOp>(user);
      if (!part || user != ancestor || !copiesSamePart(part, from, to))
        return failure();
      parts.insert(part);
      if (last->isBeforeInBlock(part))
        last = part;
    }
    // `to` has the content of `from` until the last of these copies.
    SmallVector<Value> views = {to.getResult()};
    while (!views.empty()) {
      Value view = views.pop_back_val();
      for (Operation *user : view.getUsers()) {
        Operation *ancestor = block->findAncestorOpInBlock(*user);
        if (!ancestor || (user != copyOp && ancestor->isBeforeInBlock(copyOp)))
          return failure();
        if (isa<ViewLikeOpInterface, memref::CastOp>(user)) {
          llvm::append_range(views, user->getResults());
          continue;
        }
        if (user != copyOp && !parts.contains(user) &&
            !last->isBeforeInBlock(ancestor))
          return failure();
      }
    }

    for (Operation *part : parts)
      rewriter.eraseOp(part);
    rewriter.eraseOp(copyOp);
    rewriter.replaceOp(to, from.getResult());
    return success();
  }
};

class ReuseCopiedAllocPass
    : public PassWrapper<ReuseCopiedAllocPass, OperationPass<func::FuncOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ReuseCopiedAllocPass)
  StringRef getArgument() const final { return "reuse-copied-alloc"; }
  StringRef getDescription() const final {
    return "Use an allocation that is dead after it was copied to another one "
           "in place of the copy.";
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<ReuseCopiedAllocPattern>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace

namespace mlir {
namespace buddy {
void registerEliminateMemRefCopyPass() {
  PassRegistration<EliminateMemRefCopyPass>();
  PassRegistration<ReuseCopiedAllocPass>();
}
} // namespace buddy
} // namespace mlir

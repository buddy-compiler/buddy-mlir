// RUN: buddy-opt %s -linalg-to-xsai-ame | FileCheck %s

// A result-free static matmul loop may become an SSA accumulator loop, but all
// C traffic must remain inside a nonempty-loop guard. %count may be zero.
// CHECK-LABEL: func.func @guarded_accumulator
// CHECK-SAME: %[[COUNT:[a-zA-Z0-9_]+]]: index, %[[C:[a-zA-Z0-9_]+]]: memref<128x128xi32>
// CHECK: %[[GUARD:.*]] = arith.cmpi sgt, %[[COUNT]], %{{.*}} : index
// CHECK-NOT: xsai_ame.load %[[C]]
// CHECK: scf.if %[[GUARD]] {
// CHECK: %[[INITIAL:.*]] = xsai_ame.load %[[C]] : memref<128x128xi32> -> !xsai_ame.tile<c, 128x128, i32>
// CHECK: %[[RESULT:.*]] = scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[INITIAL]])
// CHECK-NOT: xsai_ame.load %[[C]]
// CHECK: %[[NEXT:.*]] = xsai_ame.mma {{.*}}, {{.*}}, %[[ACC]]
// CHECK-NOT: xsai_ame.store
// CHECK: scf.yield %[[NEXT]]
// CHECK: xsai_ame.store %[[RESULT]], %[[C]] : !xsai_ame.tile<c, 128x128, i32>, memref<128x128xi32>{{$}}
// CHECK-NOT: xsai_ame.
// CHECK: return
func.func @guarded_accumulator(%count: index, %c: memref<128x128xi32>) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %a = memref.alloc() : memref<128x64xi8>
  %b = memref.alloc() : memref<64x128xi8>
  scf.for %i = %zero to %count step %one {
    linalg.matmul ins(%a, %b : memref<128x64xi8>, memref<64x128xi8>)
                 outs(%c : memref<128x128xi32>)
  }
  return
}

// The initial C load has another observable use, not just the MMA accumulator.
// CHECK-LABEL: func.func @extra_c_use
// CHECK-NOT: iter_args
// CHECK: scf.for {{.*}} {
// CHECK: %[[EXTRA_C:.*]] = xsai_ame.load {{.*}} -> !xsai_ame.tile<c, 128x128, i32>
// CHECK: %[[EXTRA_R:.*]] = xsai_ame.mma {{.*}}, {{.*}}, %[[EXTRA_C]]
// CHECK: xsai_ame.store %[[EXTRA_C]],
// CHECK: xsai_ame.store %[[EXTRA_R]],
// CHECK-NOT: iter_args
// CHECK: return
func.func @extra_c_use(%count: index) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %a = memref.alloc() : memref<128x64xi8>
  %b = memref.alloc() : memref<64x128xi8>
  %c = memref.alloc() : memref<128x128xi32>
  %snapshot = memref.alloc() : memref<128x128xi32>
  scf.for %i = %zero to %count step %one {
    %ta = xsai_ame.load %a : memref<128x64xi8> -> !xsai_ame.tile<a, 128x64, i8>
    %tb = xsai_ame.load %b <{transpose = true}> : memref<64x128xi8> -> !xsai_ame.tile<b, 128x64, i8>
    %tc = xsai_ame.load %c : memref<128x128xi32> -> !xsai_ame.tile<c, 128x128, i32>
    %r = xsai_ame.mma %ta, %tb, %tc : !xsai_ame.tile<a, 128x64, i8>, !xsai_ame.tile<b, 128x64, i8>, !xsai_ame.tile<c, 128x128, i32>
    xsai_ame.store %tc, %snapshot : !xsai_ame.tile<c, 128x128, i32>, memref<128x128xi32>
    xsai_ame.store %r, %c : !xsai_ame.tile<c, 128x128, i32>, memref<128x128xi32>
  }
  return
}

// A read through an alias of C remains observable in the choice of A view. It
// must not see stale memory after a previous iteration's store is promoted.
// CHECK-LABEL: func.func @aliasing_read
// CHECK-NOT: iter_args
// CHECK: scf.for {{.*}} {
// CHECK: memref.load
// CHECK: xsai_ame.load {{.*}} -> !xsai_ame.tile<c, 128x128, i32>
// CHECK: xsai_ame.mma
// CHECK: xsai_ame.store
// CHECK-NOT: iter_args
// CHECK: return
func.func @aliasing_read(%count: index, %rows: index) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %a_base = memref.alloc(%rows) : memref<?x64xi8>
  %b = memref.alloc() : memref<64x128xi8>
  %c = memref.alloc() : memref<128x128xi32>
  %alias = memref.cast %c : memref<128x128xi32> to memref<?x?xi32>
  scf.for %i = %zero to %count step %one {
    %read = memref.load %alias[%zero, %zero] : memref<?x?xi32>
    %row = arith.index_cast %read : i32 to index
    %a = memref.subview %a_base[%row, 0] [128, 64] [1, 1]
        : memref<?x64xi8> to memref<128x64xi8, strided<[64, 1], offset: ?>>
    linalg.matmul
        ins(%a, %b : memref<128x64xi8, strided<[64, 1], offset: ?>>, memref<64x128xi8>)
        outs(%c : memref<128x128xi32>)
  }
  return
}

func.func private @opaque()

// Unknown calls are barriers, even without explicit memref operands.
// CHECK-LABEL: func.func @call_in_loop
// CHECK-NOT: iter_args
// CHECK: scf.for {{.*}} {
// CHECK: xsai_ame.load {{.*}} -> !xsai_ame.tile<c, 128x128, i32>
// CHECK: xsai_ame.mma
// CHECK: xsai_ame.store
// CHECK: call @opaque()
// CHECK-NOT: iter_args
// CHECK: return
func.func @call_in_loop(%count: index) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %a = memref.alloc() : memref<128x64xi8>
  %b = memref.alloc() : memref<64x128xi8>
  %c = memref.alloc() : memref<128x128xi32>
  scf.for %i = %zero to %count step %one {
    linalg.matmul ins(%a, %b : memref<128x64xi8>, memref<64x128xi8>)
                 outs(%c : memref<128x128xi32>)
    func.call @opaque() : () -> ()
  }
  return
}

// Even a store proven disjoint from C makes this more than the recognized
// single-write kernel; do not broaden the promotion across unrelated effects.
// CHECK-LABEL: func.func @other_store
// CHECK-NOT: iter_args
// CHECK: scf.for {{.*}} {
// CHECK: xsai_ame.load {{.*}} -> !xsai_ame.tile<c, 128x128, i32>
// CHECK: xsai_ame.mma
// CHECK: xsai_ame.store
// CHECK: memref.store
// CHECK-NOT: iter_args
// CHECK: return
func.func @other_store(%count: index, %out: memref<1xi32>) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %value = arith.constant 7 : i32
  %a = memref.alloc() : memref<128x64xi8>
  %b = memref.alloc() : memref<64x128xi8>
  %c = memref.alloc() : memref<128x128xi32>
  scf.for %i = %zero to %count step %one {
    linalg.matmul ins(%a, %b : memref<128x64xi8>, memref<64x128xi8>)
                 outs(%c : memref<128x128xi32>)
    memref.store %value, %out[%zero] : memref<1xi32>
  }
  return
}

// A static C shape does not make an induction-dependent C subview invariant.
// CHECK-LABEL: func.func @varying_c_view
// CHECK-NOT: iter_args
// CHECK: scf.for %[[IV:.*]] = {{.*}} {
// CHECK: %[[VARY_C:.*]] = memref.subview {{.*}}[%[[IV]], 0] [128, 128] [1, 1]
// CHECK: xsai_ame.load %[[VARY_C]] : {{.*}} -> !xsai_ame.tile<c, 128x128, i32>
// CHECK: xsai_ame.mma
// CHECK: xsai_ame.store {{.*}}, %[[VARY_C]]
// CHECK-NOT: iter_args
// CHECK: return
func.func @varying_c_view(%count: index, %rows: index) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %a = memref.alloc() : memref<128x64xi8>
  %b = memref.alloc() : memref<64x128xi8>
  %c_base = memref.alloc(%rows) : memref<?x128xi32>
  scf.for %i = %zero to %count step %one {
    %c = memref.subview %c_base[%i, 0] [128, 128] [1, 1]
        : memref<?x128xi32> to memref<128x128xi32, strided<[128, 1], offset: ?>>
    linalg.matmul ins(%a, %b : memref<128x64xi8>, memref<64x128xi8>)
                 outs(%c : memref<128x128xi32, strided<[128, 1], offset: ?>>)
  }
  return
}

// The MMA result must have exactly its matching C store as a user.
// CHECK-LABEL: func.func @extra_result_use
// CHECK-NOT: iter_args
// CHECK: scf.for {{.*}} {
// CHECK: xsai_ame.load {{.*}} -> !xsai_ame.tile<c, 128x128, i32>
// CHECK: %[[MULTI_R:.*]] = xsai_ame.mma
// CHECK: xsai_ame.store %[[MULTI_R]],
// CHECK: xsai_ame.store %[[MULTI_R]],
// CHECK-NOT: iter_args
// CHECK: return
func.func @extra_result_use(%count: index) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %a = memref.alloc() : memref<128x64xi8>
  %b = memref.alloc() : memref<64x128xi8>
  %c = memref.alloc() : memref<128x128xi32>
  %snapshot = memref.alloc() : memref<128x128xi32>
  scf.for %i = %zero to %count step %one {
    %ta = xsai_ame.load %a : memref<128x64xi8> -> !xsai_ame.tile<a, 128x64, i8>
    %tb = xsai_ame.load %b <{transpose = true}> : memref<64x128xi8> -> !xsai_ame.tile<b, 128x64, i8>
    %tc = xsai_ame.load %c : memref<128x128xi32> -> !xsai_ame.tile<c, 128x128, i32>
    %r = xsai_ame.mma %ta, %tb, %tc : !xsai_ame.tile<a, 128x64, i8>, !xsai_ame.tile<b, 128x64, i8>, !xsai_ame.tile<c, 128x128, i32>
    xsai_ame.store %r, %c : !xsai_ame.tile<c, 128x128, i32>, memref<128x128xi32>
    xsai_ame.store %r, %snapshot : !xsai_ame.tile<c, 128x128, i32>, memref<128x128xi32>
  }
  return
}

// A nested region is outside the recognized straight-line kernel even when
// it is side-effect-free; its result keeps the region live in the loop.
// CHECK-LABEL: func.func @nested_region
// CHECK-NOT: iter_args
// CHECK: scf.for {{.*}} {
// CHECK: scf.if
// CHECK: xsai_ame.load {{.*}} -> !xsai_ame.tile<c, 128x128, i32>
// CHECK: xsai_ame.mma
// CHECK: xsai_ame.store
// CHECK-NOT: iter_args
// CHECK: return
func.func @nested_region(%count: index, %rows: index, %cond: i1) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %two = arith.constant 2 : index
  %a_base = memref.alloc(%rows) : memref<?x64xi8>
  %b = memref.alloc() : memref<64x128xi8>
  %c = memref.alloc() : memref<128x128xi32>
  scf.for %i = %zero to %count step %one {
    %row = scf.if %cond -> (index) {
      scf.yield %one : index
    } else {
      scf.yield %two : index
    }
    %a = memref.subview %a_base[%row, 0] [128, 64] [1, 1]
        : memref<?x64xi8> to memref<128x64xi8, strided<[64, 1], offset: ?>>
    linalg.matmul
        ins(%a, %b : memref<128x64xi8, strided<[64, 1], offset: ?>>, memref<64x128xi8>)
        outs(%c : memref<128x128xi32>)
  }
  return
}

// Unsigned loops require an unsigned nonempty guard. Signed comparison would
// skip valid ranges crossing the signed index boundary.
// CHECK-LABEL: func.func @unsigned_guard
// CHECK-SAME: %[[LB:[a-zA-Z0-9_]+]]: index, %[[UB:[a-zA-Z0-9_]+]]: index, %[[UC:[a-zA-Z0-9_]+]]: memref<128x128xi32>
// CHECK: %[[UGUARD:.*]] = arith.cmpi ult, %[[LB]], %[[UB]] : index
// CHECK-NOT: xsai_ame.load
// CHECK: scf.if %[[UGUARD]] {
// CHECK: %[[UACC:.*]] = xsai_ame.load %[[UC]]
// CHECK: %[[UR:.*]] = scf.for unsigned {{.*}} = %[[LB]] to %[[UB]] {{.*}} iter_args({{.*}} = %[[UACC]])
// CHECK: xsai_ame.mma
// CHECK: xsai_ame.store %[[UR]], %[[UC]]
func.func @unsigned_guard(%lb: index, %ub: index, %c: memref<128x128xi32>) {
  %one = arith.constant 1 : index
  %a = memref.alloc() : memref<128x64xi8>
  %b = memref.alloc() : memref<64x128xi8>
  scf.for unsigned %i = %lb to %ub step %one {
    linalg.matmul ins(%a, %b : memref<128x64xi8>, memref<64x128xi8>)
                 outs(%c : memref<128x128xi32>)
  }
  return
}

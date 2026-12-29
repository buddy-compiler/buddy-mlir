// RUN: buddy-opt %s -eliminate-memref-copy | FileCheck %s

module {
  // Test basic case: copy from function argument to allocation
  func.func @test_basic(%arg0: memref<10xf32, strided<[?], offset: ?>>) -> memref<10xf32> {
    %alloc = memref.alloc() : memref<10xf32>
    memref.copy %arg0, %alloc : memref<10xf32, strided<[?], offset: ?>> to memref<10xf32>
    // Use the allocated memref
    %c0 = arith.constant 0 : index
    %val = memref.load %alloc[%c0] : memref<10xf32>
    memref.store %val, %alloc[%c0] : memref<10xf32>
    return %alloc : memref<10xf32>
  }

  // Test multi-dimensional case with strided layout
  func.func @test_multidim(%arg0: memref<1x2x1024x128xf32, strided<[?, ?, ?, ?], offset: ?>>) -> memref<1x2x1024x128xf32> {
    %alloc = memref.alloc() alignment = 64 : memref<1x2x1024x128xf32>
    memref.copy %arg0, %alloc : memref<1x2x1024x128xf32, strided<[?, ?, ?, ?], offset: ?>> to memref<1x2x1024x128xf32>
    // Use the allocated memref
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %val = memref.load %alloc[%c0, %c0, %c0, %c0] : memref<1x2x1024x128xf32>
    memref.store %val, %alloc[%c0, %c0, %c0, %c0] : memref<1x2x1024x128xf32>
    return %alloc : memref<1x2x1024x128xf32>
  }

  // Test case where copy is followed by operations
  func.func @test_with_ops(%arg0: memref<5xf32, strided<[?], offset: ?>>) -> memref<5xf32> {
    %alloc = memref.alloc() : memref<5xf32>
    memref.copy %arg0, %alloc : memref<5xf32, strided<[?], offset: ?>> to memref<5xf32>
    // Some operations using the allocated memref
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %val0 = memref.load %alloc[%c0] : memref<5xf32>
    %val1 = memref.load %alloc[%c1] : memref<5xf32>
    %sum = arith.addf %val0, %val1 : f32
    memref.store %sum, %alloc[%c0] : memref<5xf32>
    return %alloc : memref<5xf32>
  }

  // Test a copy whose source is an alias of a function argument. This mirrors
  // the cache update shape produced after a previous copy is eliminated.
  func.func @test_alias_chain(%arg0: memref<1x2x1024x128xf32, strided<[?, ?, ?, ?], offset: ?>>) -> memref<1x2x1024x128xf32> {
    %base, %offset, %sizes:4, %strides:4 = memref.extract_strided_metadata %arg0 : memref<1x2x1024x128xf32, strided<[?, ?, ?, ?], offset: ?>> -> memref<f32>, index, index, index, index, index, index, index, index, index
    %reinterpret_cast = memref.reinterpret_cast %base to offset: [%offset], sizes: [1, 2, 1024, 128], strides: [%strides#0, %strides#1, %strides#2, 1] : memref<f32> to memref<1x2x1024x128xf32, strided<[?, ?, ?, 1], offset: ?>>
    %cast = memref.cast %reinterpret_cast : memref<1x2x1024x128xf32, strided<[?, ?, ?, 1], offset: ?>> to memref<1x2x1024x128xf32>
    %alloc = memref.alloc() : memref<1x2x1024x128xf32>
    memref.copy %cast, %alloc : memref<1x2x1024x128xf32> to memref<1x2x1024x128xf32>
    %c0 = arith.constant 0 : index
    %val = memref.load %alloc[%c0, %c0, %c0, %c0] : memref<1x2x1024x128xf32>
    memref.store %val, %alloc[%c0, %c0, %c0, %c0] : memref<1x2x1024x128xf32>
    return %alloc : memref<1x2x1024x128xf32>
  }

  // A copy that is modified but not returned is kept: replacing it would
  // write into the argument (e.g. a parameter).
  func.func @test_local_modification_kept(%arg0: memref<10xf32, strided<[?], offset: ?>>) {
    %alloc = memref.alloc() : memref<10xf32>
    memref.copy %arg0, %alloc : memref<10xf32, strided<[?], offset: ?>> to memref<10xf32>
    %c0 = arith.constant 0 : index
    %val = memref.load %alloc[%c0] : memref<10xf32>
    memref.store %val, %alloc[%c0] : memref<10xf32>
    memref.dealloc %alloc : memref<10xf32>
    return
  }

  // Test that a pre-copy cast alias can be rebuilt at the copy point and the
  // copy can still be eliminated.
  func.func @test_use_before_copy(%arg0: memref<10xf32, strided<[?], offset: ?>>) -> memref<10xf32, strided<[?], offset: ?>> {
    %alloc = memref.alloc() : memref<10xf32>
    %cast = memref.cast %alloc : memref<10xf32> to memref<10xf32, strided<[?], offset: ?>>
    memref.copy %arg0, %alloc : memref<10xf32, strided<[?], offset: ?>> to memref<10xf32>
    %c0 = arith.constant 0 : index
    %cst = arith.constant 1.0 : f32
    memref.store %cst, %cast[%c0] : memref<10xf32, strided<[?], offset: ?>>
    return %cast : memref<10xf32, strided<[?], offset: ?>>
  }

  // A copy that is returned but not modified is kept: the result would alias
  // the argument through the identity layout.
  func.func @test_returned_unmodified_kept(%arg0: memref<10xf32, strided<[?], offset: ?>>) -> memref<10xf32> {
    %alloc = memref.alloc() : memref<10xf32>
    memref.copy %arg0, %alloc : memref<10xf32, strided<[?], offset: ?>> to memref<10xf32>
    return %alloc : memref<10xf32>
  }

  // A snapshot copied on into another argument is not forwarded: the two
  // arguments may overlap, and only a fresh allocation cannot.
  func.func @test_snapshot_into_argument_kept(%arg0: memref<4xf32, strided<[?], offset: ?>>, %arg1: memref<4xf32, strided<[?], offset: ?>>) {
    %snapshot = memref.alloc() : memref<4xf32>
    memref.copy %arg0, %snapshot : memref<4xf32, strided<[?], offset: ?>> to memref<4xf32>
    memref.copy %snapshot, %arg1 : memref<4xf32> to memref<4xf32, strided<[?], offset: ?>>
    memref.dealloc %snapshot : memref<4xf32>
    return
  }

  // Test that the copy is preserved when the pre-copy alias is actually read
  // before the copy.
  func.func @test_real_use_before_copy(%arg0: memref<10xf32, strided<[?], offset: ?>>) -> f32 {
    %alloc = memref.alloc() : memref<10xf32>
    %cast = memref.cast %alloc : memref<10xf32> to memref<10xf32, strided<[?], offset: ?>>
    %c0 = arith.constant 0 : index
    %val = memref.load %cast[%c0] : memref<10xf32, strided<[?], offset: ?>>
    memref.copy %arg0, %alloc : memref<10xf32, strided<[?], offset: ?>> to memref<10xf32>
    return %val : f32
  }

  // A copy that is only read is kept: replacing it would cast the argument
  // to the allocation's identity layout, which drops a nonzero offset (a
  // parameter is a view at its offset in the packed parameter buffer).
  func.func @test_read_only_copy_kept(%arg0: memref<4x1x2xf32, strided<[?, ?, ?], offset: ?>>) -> f32 {
    %alloc = memref.alloc() : memref<4x1x2xf32>
    memref.copy %arg0, %alloc : memref<4x1x2xf32, strided<[?, ?, ?], offset: ?>> to memref<4x1x2xf32>
    %rc = memref.reinterpret_cast %alloc to offset: [0], sizes: [4, 1], strides: [2, 1] : memref<4x1x2xf32> to memref<4x1xf32, strided<[2, 1]>>
    %c0 = arith.constant 0 : index
    %val = memref.load %rc[%c0, %c0] : memref<4x1xf32, strided<[2, 1]>>
    memref.dealloc %alloc : memref<4x1x2xf32>
    return %val : f32
  }

  // A snapshot of the argument that is only copied on into the buffer the
  // function updates (bufferization's snapshot of a KV cache): the second
  // copy reads the argument, and then the updated buffer is the argument.
  func.func @test_snapshot_chain_forwarded(%arg0: memref<4xf32, strided<[?], offset: ?>>) -> memref<4xf32> {
    %c0 = arith.constant 0 : index
    %cst = arith.constant 1.0 : f32
    %snapshot = memref.alloc() : memref<4xf32>
    memref.copy %arg0, %snapshot : memref<4xf32, strided<[?], offset: ?>> to memref<4xf32>
    %updated = memref.alloc() : memref<4xf32>
    memref.copy %snapshot, %updated : memref<4xf32> to memref<4xf32>
    memref.dealloc %snapshot : memref<4xf32>
    memref.store %cst, %updated[%c0] : memref<4xf32>
    return %updated : memref<4xf32>
  }

  // A copy yielded out of a region (scf.yield) and not returned by the
  // function is kept: scf.yield is not func.return.
  func.func @test_yield_not_return(%arg0: memref<4xf32, strided<[?], offset: ?>>, %cond: i1) -> f32 {
    %c0 = arith.constant 0 : index
    %cst = arith.constant 1.0 : f32
    %alloc = memref.alloc() : memref<4xf32>
    memref.copy %arg0, %alloc : memref<4xf32, strided<[?], offset: ?>> to memref<4xf32>
    %r = scf.if %cond -> (memref<4xf32>) {
      memref.store %cst, %alloc[%c0] : memref<4xf32>
      scf.yield %alloc : memref<4xf32>
    } else {
      scf.yield %alloc : memref<4xf32>
    }
    %v = memref.load %r[%c0] : memref<4xf32>
    return %v : f32
  }

  func.func private @update_in_place(memref<4xf32> {bufferization.access = "read-write"}) -> memref<4xf32>

  // A copy given to a kernel that updates it in place and returns it, which
  // the function returns (the K3 attention kernel and a KV cache): replaced.
  func.func @test_in_place_call_returned(%arg0: memref<4xf32, strided<[?], offset: ?>>) -> memref<4xf32> {
    %alloc = memref.alloc() : memref<4xf32>
    memref.copy %arg0, %alloc : memref<4xf32, strided<[?], offset: ?>> to memref<4xf32>
    %r = call @update_in_place(%alloc) : (memref<4xf32>) -> memref<4xf32>
    return %r : memref<4xf32>
  }

  // The same kernel, but the function does not return its result: the copy
  // is a local scratch and is kept.
  func.func @test_in_place_call_not_returned(%arg0: memref<4xf32, strided<[?], offset: ?>>) -> f32 {
    %c0 = arith.constant 0 : index
    %alloc = memref.alloc() : memref<4xf32>
    memref.copy %arg0, %alloc : memref<4xf32, strided<[?], offset: ?>> to memref<4xf32>
    %r = call @update_in_place(%alloc) : (memref<4xf32>) -> memref<4xf32>
    %v = memref.load %r[%c0] : memref<4xf32>
    return %v : f32
  }

  // The argument is read after the copy: replacing the updated and returned
  // allocation by it would make that read see the update. The copy stays.
  func.func @test_argument_read_after_kept(%arg0: memref<4xf32, strided<[?], offset: ?>>) -> (memref<4xf32>, f32) {
    %c0 = arith.constant 0 : index
    %cst = arith.constant 1.0 : f32
    %alloc = memref.alloc() : memref<4xf32>
    memref.copy %arg0, %alloc : memref<4xf32, strided<[?], offset: ?>> to memref<4xf32>
    memref.store %cst, %alloc[%c0] : memref<4xf32>
    %old = memref.load %arg0[%c0] : memref<4xf32, strided<[?], offset: ?>>
    return %alloc, %old : memref<4xf32>, f32
  }

  // Both allocations are snapshots. Replacing them with the function
  // arguments would turn the second write into a read of the already modified
  // first argument and break swap semantics.
  func.func @test_swap_preserves_snapshots(
      %arg0: memref<10xf32>, %arg1: memref<10xf32>) {
    %lhs = memref.alloc() : memref<10xf32>
    %rhs = memref.alloc() : memref<10xf32>
    memref.copy %arg0, %lhs : memref<10xf32> to memref<10xf32>
    memref.copy %arg1, %rhs : memref<10xf32> to memref<10xf32>
    memref.copy %rhs, %arg0 : memref<10xf32> to memref<10xf32>
    memref.copy %lhs, %arg1 : memref<10xf32> to memref<10xf32>
    memref.dealloc %rhs : memref<10xf32>
    memref.dealloc %lhs : memref<10xf32>
    return
  }
}

// CHECK-LABEL: func.func @test_basic
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.copy
// CHECK: memref.extract_strided_metadata
// CHECK: memref.reinterpret_cast
// CHECK-SAME: strided<[1]
// CHECK: memref.cast
// CHECK-SAME: memref<10xf32>
// CHECK: memref.load
// CHECK: memref.store
// CHECK: return

// CHECK-LABEL: func.func @test_multidim
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.copy
// CHECK: memref.extract_strided_metadata
// CHECK: memref.reinterpret_cast
// CHECK-SAME: strided<[?, ?, ?, 1]
// CHECK: memref.cast
// CHECK-SAME: memref<1x2x1024x128xf32>
// CHECK: memref.load
// CHECK: memref.store
// CHECK: return

// CHECK-LABEL: func.func @test_with_ops
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.copy
// CHECK: memref.extract_strided_metadata
// CHECK: memref.reinterpret_cast
// CHECK-SAME: strided<[1]
// CHECK: memref.cast
// CHECK-SAME: memref<5xf32>
// CHECK: memref.load
// CHECK: memref.load
// CHECK: arith.addf
// CHECK: memref.store
// CHECK: return

// CHECK-LABEL: func.func @test_alias_chain
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.copy
// CHECK: memref.extract_strided_metadata
// CHECK: memref.reinterpret_cast
// CHECK-SAME: strided<[?, ?, ?, 1]
// CHECK: memref.cast
// CHECK-SAME: memref<1x2x1024x128xf32>
// CHECK: memref.load
// CHECK: memref.store
// CHECK: return

// CHECK-LABEL: func.func @test_local_modification_kept
// CHECK: memref.alloc
// CHECK: memref.copy %arg0
// CHECK: memref.store
// CHECK: memref.dealloc
// CHECK: return

// CHECK-LABEL: func.func @test_use_before_copy
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.copy
// CHECK: memref.extract_strided_metadata
// CHECK: memref.reinterpret_cast
// CHECK: memref.cast
// CHECK-NOT: memref.copy
// CHECK: return

// CHECK-LABEL: func.func @test_returned_unmodified_kept
// CHECK: memref.alloc
// CHECK: memref.copy %arg0
// CHECK: return

// CHECK-LABEL: func.func @test_snapshot_into_argument_kept
// CHECK: memref.alloc
// CHECK: memref.copy %arg0
// CHECK: memref.copy %{{.*}}, %arg1
// CHECK: return

// CHECK-LABEL: func.func @test_real_use_before_copy
// CHECK: memref.alloc
// CHECK: memref.load
// CHECK: memref.copy
// CHECK: return

// CHECK-LABEL: func.func @test_read_only_copy_kept
// CHECK: memref.alloc
// CHECK: memref.copy
// CHECK: memref.reinterpret_cast %{{.*}} to offset: [0]
// CHECK: memref.load
// CHECK: return

// CHECK-LABEL: func.func @test_snapshot_chain_forwarded
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.copy
// CHECK: memref.store
// CHECK: return

// CHECK-LABEL: func.func @test_yield_not_return
// CHECK: memref.alloc
// CHECK: memref.copy %arg0
// CHECK: scf.if

// CHECK-LABEL: func.func @test_in_place_call_returned
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.copy
// CHECK: call @update_in_place
// CHECK: return

// CHECK-LABEL: func.func @test_in_place_call_not_returned
// CHECK: memref.alloc
// CHECK: memref.copy %arg0
// CHECK: call @update_in_place
// CHECK: return

// CHECK-LABEL: func.func @test_argument_read_after_kept
// CHECK: memref.alloc
// CHECK: memref.copy %arg0
// CHECK: memref.store
// CHECK: memref.load %arg0
// CHECK: return

// CHECK-LABEL: func.func @test_swap_preserves_snapshots
// CHECK-COUNT-2: memref.alloc
// CHECK-COUNT-4: memref.copy
// CHECK-COUNT-2: memref.dealloc
// CHECK: return

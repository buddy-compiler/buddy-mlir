// RUN: buddy-opt %s -reuse-copied-alloc | FileCheck %s

func.func private @use(memref<8xf32>)

// The two halves of %a are written before and after %a is copied to %b.
// CHECK-LABEL: func.func @concat
// CHECK: %[[A:.*]] = memref.alloc() : memref<8xf32>
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.copy
// CHECK: call @use(%[[A]])
func.func @concat(%x: f32) {
  %a = memref.alloc() : memref<8xf32>
  %h = memref.subview %a[4] [4] [1] : memref<8xf32> to memref<4xf32, strided<[1], offset: 4>>
  linalg.fill ins(%x : f32) outs(%h : memref<4xf32, strided<[1], offset: 4>>)
  %b = memref.alloc() : memref<8xf32>
  memref.copy %a, %b : memref<8xf32> to memref<8xf32>
  %t = memref.subview %b[4] [4] [1] : memref<8xf32> to memref<4xf32, strided<[1], offset: 4>>
  memref.copy %h, %t : memref<4xf32, strided<[1], offset: 4>> to memref<4xf32, strided<[1], offset: 4>>
  call @use(%b) : (memref<8xf32>) -> ()
  return
}

// %a is read after %b changed.
// CHECK-LABEL: func.func @source_read_later
// CHECK: memref.copy
func.func @source_read_later(%x: f32, %i: index) -> f32 {
  %a = memref.alloc() : memref<8xf32>
  linalg.fill ins(%x : f32) outs(%a : memref<8xf32>)
  %b = memref.alloc() : memref<8xf32>
  memref.copy %a, %b : memref<8xf32> to memref<8xf32>
  memref.store %x, %b[%i] : memref<8xf32>
  %r = memref.load %a[%i] : memref<8xf32>
  call @use(%b) : (memref<8xf32>) -> ()
  return %r : f32
}

// The second copy restores a part of %b that was written in between.
// CHECK-LABEL: func.func @target_written_between
// CHECK-COUNT-2: memref.copy
func.func @target_written_between(%x: f32, %i: index) {
  %a = memref.alloc() : memref<8xf32>
  linalg.fill ins(%x : f32) outs(%a : memref<8xf32>)
  %h = memref.subview %a[4] [4] [1] : memref<8xf32> to memref<4xf32, strided<[1], offset: 4>>
  %b = memref.alloc() : memref<8xf32>
  memref.copy %a, %b : memref<8xf32> to memref<8xf32>
  memref.store %x, %b[%i] : memref<8xf32>
  %t = memref.subview %b[4] [4] [1] : memref<8xf32> to memref<4xf32, strided<[1], offset: 4>>
  memref.copy %h, %t : memref<4xf32, strided<[1], offset: 4>> to memref<4xf32, strided<[1], offset: 4>>
  call @use(%b) : (memref<8xf32>) -> ()
  return
}

// Another part: not a copy of %a onto itself.
// CHECK-LABEL: func.func @other_part
// CHECK-COUNT-2: memref.copy
func.func @other_part(%x: f32) {
  %a = memref.alloc() : memref<8xf32>
  linalg.fill ins(%x : f32) outs(%a : memref<8xf32>)
  %h = memref.subview %a[4] [4] [1] : memref<8xf32> to memref<4xf32, strided<[1], offset: 4>>
  %b = memref.alloc() : memref<8xf32>
  memref.copy %a, %b : memref<8xf32> to memref<8xf32>
  %t = memref.subview %b[0] [4] [1] : memref<8xf32> to memref<4xf32, strided<[1]>>
  memref.copy %h, %t : memref<4xf32, strided<[1], offset: 4>> to memref<4xf32, strided<[1]>>
  call @use(%b) : (memref<8xf32>) -> ()
  return
}

// The callee may keep %a.
// CHECK-LABEL: func.func @source_passed_to_call
// CHECK: memref.copy
func.func @source_passed_to_call() {
  %a = memref.alloc() : memref<8xf32>
  call @use(%a) : (memref<8xf32>) -> ()
  %b = memref.alloc() : memref<8xf32>
  memref.copy %a, %b : memref<8xf32> to memref<8xf32>
  call @use(%b) : (memref<8xf32>) -> ()
  return
}

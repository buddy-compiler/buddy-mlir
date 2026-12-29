// RUN: buddy-opt %s -one-shot-bufferize="bufferize-function-boundaries" | FileCheck %s
// RUN: buddy-opt %s -one-shot-bufferize="bufferize-function-boundaries" -eliminate-memref-copy | FileCheck %s --check-prefix=ELIM

// The K3 kernels that update an argument in place (the KV caches of the
// attention, the states of the gated delta rule and of the causal
// convolution: CallExternalOp.written_args) are declared with
// bufferization.access = "read-write" on it. One-shot bufferization then
// writes the caller's buffer only where the old value is dead: a value that
// is read after the call is copied first. The decode pipelines then run
// -eliminate-memref-copy (compile_pipeline.py), which keeps that copy (ELIM):
// replacing it by the argument would let the read see the updated state.

func.func private @kernel(tensor<4xf32> {bufferization.access = "read-write"}) -> tensor<4xf32>

// CHECK-LABEL: func.func @read_after
// CHECK: memref.alloc
// CHECK: memref.copy %arg0
// CHECK: call @kernel
// ELIM-LABEL: func.func @read_after
// ELIM: memref.alloc
// ELIM: memref.copy %arg0
// ELIM: call @kernel
// ELIM: memref.load %arg0
func.func @read_after(%state: tensor<4xf32>) -> (tensor<4xf32>, f32) {
  %new = call @kernel(%state) : (tensor<4xf32>) -> tensor<4xf32>
  %c0 = arith.constant 0 : index
  %old = tensor.extract %state[%c0] : tensor<4xf32>
  return %new, %old : tensor<4xf32>, f32
}

// CHECK-LABEL: func.func @last_use
// CHECK-NOT: memref.copy
// CHECK: call @kernel(%arg0)
// ELIM-LABEL: func.func @last_use
// ELIM-NOT: memref.copy
// ELIM: call @kernel(%arg0)
func.func @last_use(%state: tensor<4xf32>) -> tensor<4xf32> {
  %new = call @kernel(%state) : (tensor<4xf32>) -> tensor<4xf32>
  return %new : tensor<4xf32>
}

// RUN: buddy-opt %s -lower-linalg-to-vir -vir-schedule \
// RUN:     -lower-vir-to-vector="vector-width=4" -convert-vector-to-scf \
// RUN:     -expand-strided-metadata -lower-affine -convert-scf-to-cf \
// RUN:     -convert-cf-to-llvm -convert-vector-to-llvm \
// RUN:     -finalize-memref-to-llvm -convert-arith-to-llvm \
// RUN:     -convert-func-to-llvm -reconcile-unrealized-casts \
// RUN: | mlir-runner -O0 -e main -entry-point-result=void \
// RUN:     -shared-libs=%mlir_runner_utils_dir/libmlir_runner_utils%shlibext \
// RUN:     -shared-libs=%mlir_runner_utils_dir/libmlir_c_runner_utils%shlibext \
// RUN: | FileCheck %s
// RUN: buddy-opt %s -lower-linalg-to-vir -vir-schedule \
// RUN:     -lower-vir-to-vector="vector-width=4" \
// RUN: | FileCheck %s --check-prefix=FIXED
// RUN: buddy-opt %s -lower-linalg-to-vir -vir-schedule \
// RUN:     -lower-vir-to-vector="use-scalable=true rvv-vlen=128" \
// RUN: | FileCheck %s --check-prefix=SCALABLE

// linalg.generic ops that reduce their innermost loop, down to vectors, and
// their results. x[.., j] = (5 i + 3 j) mod 7 - 3 with i the row.

#id = affine_map<(i, j) -> (i, j)>
#row = affine_map<(i, j) -> (i)>
#id3 = affine_map<(i, j, k) -> (i, j, k)>
#rows3 = affine_map<(i, j, k) -> (i, j)>

func.func private @printMemrefF32(memref<*xf32>)

// 17 elements: 4 vectors and a tail.
// FIXED-LABEL: func.func @length17
// FIXED: vector.reduction <add>, %{{.*}} : vector<4xf32> into f32
// SCALABLE-LABEL: func.func @length17
// SCALABLE: vector<[{{[0-9]+}}]xf32>
// SCALABLE: vector.reduction <add>, %{{.*}} : vector<[{{[0-9]+}}]xf32> into f32
func.func @length17(%x: memref<3x17xf32>, %o: memref<3xf32>) {
  linalg.generic {indexing_maps = [#id, #row],
                  iterator_types = ["parallel", "reduction"]}
      ins(%x : memref<3x17xf32>) outs(%o : memref<3xf32>) {
  ^bb0(%a: f32, %acc: f32):
    %0 = arith.mulf %a, %a : f32
    %1 = arith.addf %acc, %0 : f32
    linalg.yield %1 : f32
  }
  return
}

func.func @length1(%x: memref<3x1xf32>, %o: memref<3xf32>) {
  linalg.generic {indexing_maps = [#id, #row],
                  iterator_types = ["parallel", "reduction"]}
      ins(%x : memref<3x1xf32>) outs(%o : memref<3xf32>) {
  ^bb0(%a: f32, %acc: f32):
    %0 = arith.mulf %a, %a : f32
    %1 = arith.addf %acc, %0 : f32
    linalg.yield %1 : f32
  }
  return
}

// The sum may be reordered.
// FIXED-LABEL: func.func @reassociated
// FIXED: vector.reduction <add>, %{{.*}} fastmath<reassoc>
// SCALABLE-LABEL: func.func @reassociated
// SCALABLE: vector.reduction <add>, %{{.*}} fastmath<reassoc>
func.func @reassociated(%x: memref<3x17xf32>, %o: memref<3xf32>) {
  linalg.generic {indexing_maps = [#id, #row],
                  iterator_types = ["parallel", "reduction"]}
      ins(%x : memref<3x17xf32>) outs(%o : memref<3xf32>) {
  ^bb0(%a: f32, %acc: f32):
    %0 = arith.mulf %a, %a : f32
    %1 = arith.addf %acc, %0 fastmath<reassoc> : f32
    linalg.yield %1 : f32
  }
  return
}

// f16 elements up to 300, whose squares overflow f16, summed in f32.
// SCALABLE-LABEL: func.func @mixed_precision
// SCALABLE: arith.extf %{{.*}} : vector<[[N:.*]]xf16> to vector<[[N]]xf32>
func.func @mixed_precision(%x: memref<3x17xf16>, %o: memref<3xf32>) {
  linalg.generic {indexing_maps = [#id, #row],
                  iterator_types = ["parallel", "reduction"]}
      ins(%x : memref<3x17xf16>) outs(%o : memref<3xf32>) {
  ^bb0(%a: f16, %acc: f32):
    %0 = arith.extf %a : f16 to f32
    %1 = arith.mulf %0, %0 : f32
    %2 = arith.addf %acc, %1 : f32
    linalg.yield %2 : f32
  }
  return
}

// Every second element of the rows.
func.func @strided(%x: memref<3x8xf32, strided<[17, 2], offset: 1>>,
                   %o: memref<3xf32>) {
  linalg.generic {indexing_maps = [#id, #row],
                  iterator_types = ["parallel", "reduction"]}
      ins(%x : memref<3x8xf32, strided<[17, 2], offset: 1>>)
      outs(%o : memref<3xf32>) {
  ^bb0(%a: f32, %acc: f32):
    %0 = arith.mulf %a, %a : f32
    %1 = arith.addf %acc, %0 : f32
    linalg.yield %1 : f32
  }
  return
}

func.func @three_dims(%x: memref<3x2x8xf32>, %o: memref<3x2xf32>) {
  linalg.generic {indexing_maps = [#id3, #rows3],
                  iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x : memref<3x2x8xf32>) outs(%o : memref<3x2xf32>) {
  ^bb0(%a: f32, %acc: f32):
    %0 = arith.mulf %a, %a : f32
    %1 = arith.addf %acc, %0 : f32
    linalg.yield %1 : f32
  }
  return
}

memref.global "private" constant @order : memref<1x8xf32> =
    dense<[[1.0e8, 1.0, 1.0, 1.0, -1.0e8, 1.0, 1.0, 1.0]]>

func.func @ordered(%x: memref<1x8xf32>, %o: memref<1xf32>) {
  linalg.generic {indexing_maps = [#id, #row],
                  iterator_types = ["parallel", "reduction"]}
      ins(%x : memref<1x8xf32>) outs(%o : memref<1xf32>) {
  ^bb0(%a: f32, %acc: f32):
    %0 = arith.addf %acc, %a : f32
    linalg.yield %0 : f32
  }
  return
}

func.func @reset(%o: memref<3xf32>) {
  affine.for %i = 0 to 3 {
    %0 = arith.addi %i, %i : index
    %1 = arith.index_cast %0 : index to i32
    %2 = arith.sitofp %1 : i32 to f32
    %c100 = arith.constant 100.0 : f32
    %3 = arith.addf %2, %c100 : f32
    affine.store %3, %o[%i] : memref<3xf32>
  }
  return
}

func.func @main() {
  %c0 = arith.constant 0 : index
  %x = memref.alloc() : memref<3x17xf32>
  %h = memref.alloc() : memref<3x17xf16>
  %k = arith.constant 100.0 : f16
  affine.for %i = 0 to 3 {
    affine.for %j = 0 to 17 {
      %0 = affine.apply affine_map<(i, j) -> ((5 * i + 3 * j) mod 7 - 3)>(%i, %j)
      %1 = arith.index_cast %0 : index to i32
      %2 = arith.sitofp %1 : i32 to f32
      affine.store %2, %x[%i, %j] : memref<3x17xf32>
      %3 = arith.sitofp %1 : i32 to f16
      %4 = arith.mulf %3, %k : f16
      affine.store %4, %h[%i, %j] : memref<3x17xf16>
    }
  }
  %o = memref.alloc() : memref<3xf32>
  %p = memref.cast %o : memref<3xf32> to memref<*xf32>

  // The initial values 100, 102 and 104 are added once.
  // CHECK{LITERAL}: [174, 167, 170]
  call @reset(%o) : (memref<3xf32>) -> ()
  call @length17(%x, %o) : (memref<3x17xf32>, memref<3xf32>) -> ()
  call @printMemrefF32(%p) : (memref<*xf32>) -> ()

  // CHECK{LITERAL}: [100, 106, 113]
  %x1 = memref.alloc() : memref<3x1xf32>
  affine.for %i = 0 to 3 {
    %0 = affine.load %x[%i, 1] : memref<3x17xf32>
    affine.store %0, %x1[%i, 0] : memref<3x1xf32>
  }
  call @reset(%o) : (memref<3xf32>) -> ()
  call @length1(%x1, %o) : (memref<3x1xf32>, memref<3xf32>) -> ()
  call @printMemrefF32(%p) : (memref<*xf32>) -> ()

  // CHECK{LITERAL}: [174, 167, 170]
  call @reset(%o) : (memref<3xf32>) -> ()
  call @reassociated(%x, %o) : (memref<3x17xf32>, memref<3xf32>) -> ()
  call @printMemrefF32(%p) : (memref<*xf32>) -> ()

  // CHECK{LITERAL}: [740100, 650102, 660104]
  call @reset(%o) : (memref<3xf32>) -> ()
  call @mixed_precision(%h, %o) : (memref<3x17xf16>, memref<3xf32>) -> ()
  call @printMemrefF32(%p) : (memref<*xf32>) -> ()

  // CHECK{LITERAL}: [128, 134, 141]
  %s = memref.subview %x[0, 1] [3, 8] [1, 2] : memref<3x17xf32>
      to memref<3x8xf32, strided<[17, 2], offset: 1>>
  call @reset(%o) : (memref<3xf32>) -> ()
  call @strided(%s, %o)
      : (memref<3x8xf32, strided<[17, 2], offset: 1>>, memref<3xf32>) -> ()
  call @printMemrefF32(%p) : (memref<*xf32>) -> ()

  // CHECK{LITERAL}: [[38, 29],
  // CHECK-NEXT{LITERAL}: [33, 33],
  // CHECK-NEXT{LITERAL}: [29, 38]]
  %x3 = memref.alloc() : memref<3x2x8xf32>
  affine.for %i = 0 to 3 {
    affine.for %j = 0 to 2 {
      affine.for %l = 0 to 8 {
        %0 = affine.load %x[%i, 8 * %j + %l] : memref<3x17xf32>
        affine.store %0, %x3[%i, %j, %l] : memref<3x2x8xf32>
      }
    }
  }
  %o3 = memref.alloc() : memref<3x2xf32>
  %one = arith.constant 1.0 : f32
  linalg.fill ins(%one : f32) outs(%o3 : memref<3x2xf32>)
  call @three_dims(%x3, %o3) : (memref<3x2x8xf32>, memref<3x2xf32>) -> ()
  %p3 = memref.cast %o3 : memref<3x2xf32> to memref<*xf32>
  call @printMemrefF32(%p3) : (memref<*xf32>) -> ()

  // In order: the first three ones are lost in 1e8. Any other order of the
  // lanes gives another sum.
  // CHECK{LITERAL}: [3]
  %o1 = memref.alloc() : memref<1xf32>
  %zero = arith.constant 0.0 : f32
  memref.store %zero, %o1[%c0] : memref<1xf32>
  %y = memref.get_global @order : memref<1x8xf32>
  call @ordered(%y, %o1) : (memref<1x8xf32>, memref<1xf32>) -> ()
  %p1 = memref.cast %o1 : memref<1xf32> to memref<*xf32>
  call @printMemrefF32(%p1) : (memref<*xf32>) -> ()
  return
}

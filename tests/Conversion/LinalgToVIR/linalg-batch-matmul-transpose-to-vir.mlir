// RUN: buddy-opt %s -lower-linalg-to-vir -lower-vir-to-vector="vector-width=2" \
// RUN:   -cse -convert-vector-to-scf -lower-affine -expand-strided-metadata \
// RUN:   -convert-scf-to-cf -convert-cf-to-llvm -convert-vector-to-llvm \
// RUN:   -finalize-memref-to-llvm -convert-math-to-llvm -convert-arith-to-llvm \
// RUN:   -convert-func-to-llvm -reconcile-unrealized-casts \
// RUN: | mlir-runner -O0 -e main -entry-point-result=void \
// RUN:   -shared-libs=%mlir_runner_utils_dir/libmlir_c_runner_utils%shlibext | FileCheck %s

// Keep the shapes identical so only the indexing maps distinguish the products.
#A = affine_map<(b, m, n, k) -> (b, m, k)>
#AT = affine_map<(b, m, n, k) -> (b, k, m)>
#B = affine_map<(b, m, n, k) -> (b, k, n)>
#BT = affine_map<(b, m, n, k) -> (b, n, k)>
#C = affine_map<(b, m, n, k) -> (b, m, n)>

memref.global "private" constant @lhs : memref<2x2x2xf32> = dense<[[[1., 2.], [3., 4.]], [[0., 1.], [2., 2.]]]>
memref.global "private" constant @rhs : memref<2x2x2xf32> = dense<[[[2., 3.], [4., 5.]], [[2., 0.], [1., 3.]]]>

func.func @main() {
  %a = memref.get_global @lhs : memref<2x2x2xf32>
  %b = memref.get_global @rhs : memref<2x2x2xf32>
  %c = memref.alloca() : memref<2x2x2xf32>
  %flat = memref.collapse_shape %c [[0, 1, 2]] : memref<2x2x2xf32> into memref<8xf32>
  %zero = arith.constant 0 : index
  %init = arith.constant dense<1.> : vector<8xf32>

  vector.store %init, %flat[%zero] : memref<8xf32>, vector<8xf32>
  linalg.batch_matmul
      ins(%a, %b : memref<2x2x2xf32>, memref<2x2x2xf32>)
      outs(%c : memref<2x2x2xf32>)
  %ab = vector.load %flat[%zero] : memref<8xf32>, vector<8xf32>
  vector.print %ab : vector<8xf32>
  // CHECK: ( 11, 14, 23, 30, 2, 4, 7, 7 )

  vector.store %init, %flat[%zero] : memref<8xf32>, vector<8xf32>
  linalg.batch_matmul indexing_maps = [#AT, #B, #C]
      ins(%a, %b : memref<2x2x2xf32>, memref<2x2x2xf32>)
      outs(%c : memref<2x2x2xf32>)
  %atb = vector.load %flat[%zero] : memref<8xf32>, vector<8xf32>
  vector.print %atb : vector<8xf32>
  // CHECK: ( 15, 19, 21, 27, 3, 7, 5, 7 )

  vector.store %init, %flat[%zero] : memref<8xf32>, vector<8xf32>
  linalg.batch_matmul indexing_maps = [#A, #BT, #C]
      ins(%a, %b : memref<2x2x2xf32>, memref<2x2x2xf32>)
      outs(%c : memref<2x2x2xf32>)
  %abt = vector.load %flat[%zero] : memref<8xf32>, vector<8xf32>
  vector.print %abt : vector<8xf32>
  // CHECK: ( 9, 15, 19, 33, 1, 4, 5, 9 )

  vector.store %init, %flat[%zero] : memref<8xf32>, vector<8xf32>
  linalg.batch_matmul indexing_maps = [#AT, #BT, #C]
      ins(%a, %b : memref<2x2x2xf32>, memref<2x2x2xf32>)
      outs(%c : memref<2x2x2xf32>)
  %atbt = vector.load %flat[%zero] : memref<8xf32>, vector<8xf32>
  vector.print %atbt : vector<8xf32>
  // CHECK: ( 12, 20, 17, 29, 1, 7, 3, 8 )
  return
}

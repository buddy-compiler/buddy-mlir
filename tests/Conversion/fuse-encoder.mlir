// RUN: buddy-opt %s -fuse-encoder | FileCheck %s
// RUN: buddy-opt %s -fuse-encoder -one-shot-bufferize=bufferize-function-boundaries -lower-encoder=tcm=true | FileCheck %s --check-prefix=LOWER
// RUN: sed 's/1.250000e-01/2.500000e-01/g;s/9.99999974E-6/1.0E-4/g' %s | buddy-opt -fuse-encoder | FileCheck %s --check-prefix=SKIP

// CHECK-LABEL: func.func @attention
// CHECK-NOT: tosa.matmul
// CHECK: call @__buddy_flash_attention
// CHECK-LABEL: func.func @residual
// CHECK: call @__buddy_residual_layer_norm
// SKIP-NOT: buddy.encoder
// SKIP: tosa.matmul
// SKIP: tosa.rsqrt
// LOWER: func.func private @buddy_spacemit_tcm_worker_panel{{.*}}attributes {llvm.emit_c_interface}
// LOWER-LABEL: func.func private @__buddy_flash_attention
// LOWER-SAME: llvm.linkage = #llvm.linkage<internal>
// LOWER: scf.parallel
// LOWER: call @buddy_spacemit_tcm_worker_panel
// LOWER: vector.scatter
// LOWER: ime.intr.vfmadot
// LOWER: vector.shuffle
// LOWER: math.fma
// LOWER: ime.intr.vfmadot
// LOWER-LABEL: func.func private @__buddy_residual_layer_norm
// LOWER-SAME: strided<[1], offset: ?>
// LOWER: vector.reduction <add>
// LOWER: vector.reduction <add>
// LOWER: math.sqrt
// LOWER: arith.truncf

func.func @attention(%q: tensor<128x1024xf16>, %k: tensor<128x1024xf16>,
                     %v: tensor<128x1024xf16>, %mask: tensor<1x1x1x128xf16>,
                     %qb: tensor<1024xf16>, %kb: tensor<1024xf16>,
                     %vb: tensor<1024xf16>) -> tensor<1x128x1024xf16> {
    %73 = tosa.const_shape values(dense<[1, 1024]> : tensor<2xindex>) : () -> !tosa.shape<2>
    %74 = tosa.reshape %qb, %73 : (tensor<1024xf16>, !tosa.shape<2>) -> tensor<1x1024xf16>
    %75 = tosa.add %74, %q : (tensor<1x1024xf16>, tensor<128x1024xf16>) -> tensor<128x1024xf16>
    %76 = tosa.const_shape values(dense<[1, 128, 1024]> : tensor<3xindex>) : () -> !tosa.shape<3>
    %77 = tosa.reshape %75, %76 : (tensor<128x1024xf16>, !tosa.shape<3>) -> tensor<1x128x1024xf16>
    %78 = tosa.const_shape values(dense<[1, 128, 16, 64]> : tensor<4xindex>) : () -> !tosa.shape<4>
    %79 = tosa.reshape %77, %78 : (tensor<1x128x1024xf16>, !tosa.shape<4>) -> tensor<1x128x16x64xf16>
    %80 = tosa.transpose %79 perms([0, 2, 1, 3]) : (tensor<1x128x16x64xf16>) -> tensor<1x16x128x64xf16>
    %84 = tosa.const_shape values(dense<[1, 1024]> : tensor<2xindex>) : () -> !tosa.shape<2>
    %85 = tosa.reshape %kb, %84 : (tensor<1024xf16>, !tosa.shape<2>) -> tensor<1x1024xf16>
    %86 = tosa.add %85, %k : (tensor<1x1024xf16>, tensor<128x1024xf16>) -> tensor<128x1024xf16>
    %87 = tosa.const_shape values(dense<[1, 128, 1024]> : tensor<3xindex>) : () -> !tosa.shape<3>
    %88 = tosa.reshape %86, %87 : (tensor<128x1024xf16>, !tosa.shape<3>) -> tensor<1x128x1024xf16>
    %89 = tosa.const_shape values(dense<[1, 128, 16, 64]> : tensor<4xindex>) : () -> !tosa.shape<4>
    %90 = tosa.reshape %88, %89 : (tensor<1x128x1024xf16>, !tosa.shape<4>) -> tensor<1x128x16x64xf16>
    %91 = tosa.transpose %90 perms([0, 2, 1, 3]) : (tensor<1x128x16x64xf16>) -> tensor<1x16x128x64xf16>
    %95 = tosa.const_shape values(dense<[1, 1024]> : tensor<2xindex>) : () -> !tosa.shape<2>
    %96 = tosa.reshape %vb, %95 : (tensor<1024xf16>, !tosa.shape<2>) -> tensor<1x1024xf16>
    %97 = tosa.add %96, %v : (tensor<1x1024xf16>, tensor<128x1024xf16>) -> tensor<128x1024xf16>
    %98 = tosa.const_shape values(dense<[1, 128, 1024]> : tensor<3xindex>) : () -> !tosa.shape<3>
    %99 = tosa.reshape %97, %98 : (tensor<128x1024xf16>, !tosa.shape<3>) -> tensor<1x128x1024xf16>
    %100 = tosa.const_shape values(dense<[1, 128, 16, 64]> : tensor<4xindex>) : () -> !tosa.shape<4>
    %101 = tosa.reshape %99, %100 : (tensor<1x128x1024xf16>, !tosa.shape<4>) -> tensor<1x128x16x64xf16>
    %102 = tosa.transpose %101 perms([0, 2, 1, 3]) : (tensor<1x128x16x64xf16>) -> tensor<1x16x128x64xf16>
    %103 = tosa.transpose %91 perms([0, 1, 3, 2]) : (tensor<1x16x128x64xf16>) -> tensor<1x16x64x128xf16>
    %104 = tosa.const_shape values(dense<[16, 128, 64]> : tensor<3xindex>) : () -> !tosa.shape<3>
    %105 = tosa.reshape %80, %104 : (tensor<1x16x128x64xf16>, !tosa.shape<3>) -> tensor<16x128x64xf16>
    %106 = tosa.const_shape values(dense<[16, 64, 128]> : tensor<3xindex>) : () -> !tosa.shape<3>
    %107 = tosa.reshape %103, %106 : (tensor<1x16x64x128xf16>, !tosa.shape<3>) -> tensor<16x64x128xf16>
    %108 = tosa.const values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
    %109 = tosa.const values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
    %110 = tosa.matmul %105, %107, %108, %109 : (tensor<16x128x64xf16>, tensor<16x64x128xf16>, tensor<1xf16>, tensor<1xf16>) -> tensor<16x128x128xf16>
    %111 = tosa.const_shape values(dense<[1, 16, 128, 128]> : tensor<4xindex>) : () -> !tosa.shape<4>
    %112 = tosa.reshape %110, %111 : (tensor<16x128x128xf16>, !tosa.shape<4>) -> tensor<1x16x128x128xf16>
    %cst_9 = arith.constant dense<1.250000e-01> : tensor<1xf16>
    %113 = tosa.const_shape values(dense<1> : tensor<4xindex>) : () -> !tosa.shape<4>
    %114 = tosa.reshape %cst_9, %113 : (tensor<1xf16>, !tosa.shape<4>) -> tensor<1x1x1x1xf16>
    %115 = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
    %116 = tosa.mul %112, %114, %115 : (tensor<1x16x128x128xf16>, tensor<1x1x1x1xf16>, tensor<1xi8>) -> tensor<1x16x128x128xf16>
    %117 = tosa.add %116, %mask : (tensor<1x16x128x128xf16>, tensor<1x1x1x128xf16>) -> tensor<1x16x128x128xf16>
    %118 = tosa.cast %117 : (tensor<1x16x128x128xf16>) -> tensor<1x16x128x128xf32>
    %119 = tosa.reduce_max %118 axis(3) : (tensor<1x16x128x128xf32>) -> tensor<1x16x128x1xf32>
    %120 = tosa.sub %118, %119 : (tensor<1x16x128x128xf32>, tensor<1x16x128x1xf32>) -> tensor<1x16x128x128xf32>
    %121 = tosa.exp %120 : (tensor<1x16x128x128xf32>) -> tensor<1x16x128x128xf32>
    %122 = tosa.reduce_sum %121 axis(3) : (tensor<1x16x128x128xf32>) -> tensor<1x16x128x1xf32>
    %123 = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
    %124 = tosa.reciprocal %122 : (tensor<1x16x128x1xf32>) -> tensor<1x16x128x1xf32>
    %125 = tosa.mul %121, %124, %123 : (tensor<1x16x128x128xf32>, tensor<1x16x128x1xf32>, tensor<1xi8>) -> tensor<1x16x128x128xf32>
    %126 = tosa.cast %125 : (tensor<1x16x128x128xf32>) -> tensor<1x16x128x128xf16>
    %127 = tosa.const_shape values(dense<[16, 128, 128]> : tensor<3xindex>) : () -> !tosa.shape<3>
    %128 = tosa.reshape %126, %127 : (tensor<1x16x128x128xf16>, !tosa.shape<3>) -> tensor<16x128x128xf16>
    %129 = tosa.const_shape values(dense<[16, 128, 64]> : tensor<3xindex>) : () -> !tosa.shape<3>
    %130 = tosa.reshape %102, %129 : (tensor<1x16x128x64xf16>, !tosa.shape<3>) -> tensor<16x128x64xf16>
    %131 = tosa.const values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
    %132 = tosa.const values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
    %133 = tosa.matmul %128, %130, %131, %132 : (tensor<16x128x128xf16>, tensor<16x128x64xf16>, tensor<1xf16>, tensor<1xf16>) -> tensor<16x128x64xf16>
    %134 = tosa.const_shape values(dense<[1, 16, 128, 64]> : tensor<4xindex>) : () -> !tosa.shape<4>
    %135 = tosa.reshape %133, %134 : (tensor<16x128x64xf16>, !tosa.shape<4>) -> tensor<1x16x128x64xf16>
    %136 = tosa.transpose %135 perms([0, 2, 1, 3]) : (tensor<1x16x128x64xf16>) -> tensor<1x128x16x64xf16>
    %137 = tosa.const_shape values(dense<[1, 128, 1024]> : tensor<3xindex>) : () -> !tosa.shape<3>
    %138 = tosa.reshape %136, %137 : (tensor<1x128x16x64xf16>, !tosa.shape<3>) -> tensor<1x128x1024xf16>
    return %138 : tensor<1x128x1024xf16>
}

func.func @residual(%x: tensor<128x1024xf16>, %residual: tensor<1x128x1024xf16>,
                    %bias: tensor<1024xf16>, %gamma: tensor<1024xf16>,
                    %beta: tensor<1024xf16>) -> tensor<1x128x1024xf16> {
    %142 = tosa.const_shape values(dense<[1, 1024]> : tensor<2xindex>) : () -> !tosa.shape<2>
    %143 = tosa.reshape %bias, %142 : (tensor<1024xf16>, !tosa.shape<2>) -> tensor<1x1024xf16>
    %144 = tosa.add %143, %x : (tensor<1x1024xf16>, tensor<128x1024xf16>) -> tensor<128x1024xf16>
    %145 = tosa.const_shape values(dense<[1, 128, 1024]> : tensor<3xindex>) : () -> !tosa.shape<3>
    %146 = tosa.reshape %144, %145 : (tensor<128x1024xf16>, !tosa.shape<3>) -> tensor<1x128x1024xf16>
    %147 = tosa.add %146, %residual : (tensor<1x128x1024xf16>, tensor<1x128x1024xf16>) -> tensor<1x128x1024xf16>
    %148 = tosa.cast %147 : (tensor<1x128x1024xf16>) -> tensor<1x128x1024xf32>
    %149 = tosa.reduce_sum %148 axis(2) : (tensor<1x128x1024xf32>) -> tensor<1x128x1xf32>
    %150 = tosa.const values(dense<1.024000e+03> : tensor<1xf32>) : () -> tensor<1xf32>
    %151 = tosa.reciprocal %150 : (tensor<1xf32>) -> tensor<1xf32>
    %152 = tosa.const_shape values(dense<1> : tensor<3xindex>) : () -> !tosa.shape<3>
    %153 = tosa.reshape %151, %152 : (tensor<1xf32>, !tosa.shape<3>) -> tensor<1x1x1xf32>
    %154 = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
    %155 = tosa.mul %153, %149, %154 : (tensor<1x1x1xf32>, tensor<1x128x1xf32>, tensor<1xi8>) -> tensor<1x128x1xf32>
    %156 = tosa.sub %148, %155 : (tensor<1x128x1024xf32>, tensor<1x128x1xf32>) -> tensor<1x128x1024xf32>
    %157 = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
    %158 = tosa.mul %156, %156, %157 : (tensor<1x128x1024xf32>, tensor<1x128x1024xf32>, tensor<1xi8>) -> tensor<1x128x1024xf32>
    %159 = tosa.reduce_sum %158 axis(2) : (tensor<1x128x1024xf32>) -> tensor<1x128x1xf32>
    %160 = tosa.const values(dense<1.024000e+03> : tensor<1xf32>) : () -> tensor<1xf32>
    %161 = tosa.reciprocal %160 : (tensor<1xf32>) -> tensor<1xf32>
    %162 = tosa.const_shape values(dense<1> : tensor<3xindex>) : () -> !tosa.shape<3>
    %163 = tosa.reshape %161, %162 : (tensor<1xf32>, !tosa.shape<3>) -> tensor<1x1x1xf32>
    %164 = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
    %165 = tosa.mul %163, %159, %164 : (tensor<1x1x1xf32>, tensor<1x128x1xf32>, tensor<1xi8>) -> tensor<1x128x1xf32>
    %cst_11 = arith.constant dense<9.99999974E-6> : tensor<1x128x1xf32>
    %166 = tosa.add %165, %cst_11 : (tensor<1x128x1xf32>, tensor<1x128x1xf32>) -> tensor<1x128x1xf32>
    %167 = tosa.rsqrt %166 : (tensor<1x128x1xf32>) -> tensor<1x128x1xf32>
    %168 = tosa.sub %148, %155 : (tensor<1x128x1024xf32>, tensor<1x128x1xf32>) -> tensor<1x128x1024xf32>
    %169 = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
    %170 = tosa.mul %168, %167, %169 : (tensor<1x128x1024xf32>, tensor<1x128x1xf32>, tensor<1xi8>) -> tensor<1x128x1024xf32>
    %171 = tosa.cast %gamma : (tensor<1024xf16>) -> tensor<1024xf32>
    %172 = tosa.const_shape values(dense<[1, 1, 1024]> : tensor<3xindex>) : () -> !tosa.shape<3>
    %173 = tosa.reshape %171, %172 : (tensor<1024xf32>, !tosa.shape<3>) -> tensor<1x1x1024xf32>
    %174 = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
    %175 = tosa.mul %170, %173, %174 : (tensor<1x128x1024xf32>, tensor<1x1x1024xf32>, tensor<1xi8>) -> tensor<1x128x1024xf32>
    %176 = tosa.cast %beta : (tensor<1024xf16>) -> tensor<1024xf32>
    %177 = tosa.const_shape values(dense<[1, 1, 1024]> : tensor<3xindex>) : () -> !tosa.shape<3>
    %178 = tosa.reshape %176, %177 : (tensor<1024xf32>, !tosa.shape<3>) -> tensor<1x1x1024xf32>
    %179 = tosa.add %175, %178 : (tensor<1x128x1024xf32>, tensor<1x1x1024xf32>) -> tensor<1x128x1024xf32>
    %180 = tosa.cast %179 : (tensor<1x128x1024xf32>) -> tensor<1x128x1024xf16>
    return %180 : tensor<1x128x1024xf16>
}

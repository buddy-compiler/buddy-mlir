// RUN: buddy-opt %s -approximate-vector-exp | FileCheck %s --check-prefix=DEFAULT
// RUN: buddy-opt %s -approximate-vector-exp='erf=true vector-width=32' | FileCheck %s
// RUN: buddy-opt %s -approximate-vector-exp='erf=true vector-width=32 vectorize-div-rsqrt=true' | FileCheck %s --check-prefix=DIV
// RUN: not buddy-opt %s -approximate-vector-exp='vector-width=-1' 2>&1 | FileCheck %s --check-prefix=BAD
// BAD: vector-width must be non-negative

// DEFAULT-LABEL: func.func @mixed
// DEFAULT: math.erf
// DEFAULT: math.exp
// CHECK-LABEL: func.func @mixed
// CHECK: affine.for {{.*}} step 32
// CHECK: vector.transfer_read
// CHECK-NOT: math.erf
// CHECK: vector.transfer_write {{.*}} : vector<32xf32>
// CHECK: affine.for {{.*}} step 8
// CHECK: vector.transfer_read
// CHECK-NOT: math.exp
// CHECK: vector.transfer_write {{.*}} : vector<8xf32>
func.func @mixed(%x: memref<64xf32>, %y: memref<64xf32>,
                 %z: memref<24xf32>, %w: memref<24xf32>) {
  affine.for %i = 0 to 64 {
    %v = affine.load %x[%i] : memref<64xf32>
    %r = math.erf %v : f32
    affine.store %r, %y[%i] : memref<64xf32>
  }
  affine.for %i = 0 to 24 {
    %v = affine.load %z[%i] : memref<24xf32>
    %r = math.exp %v : f32
    affine.store %r, %w[%i] : memref<24xf32>
  }
  return
}

// CHECK-LABEL: func.func @fallback
// CHECK: math.exp {{.*}} : f32
// CHECK: math.erf {{.*}} : f32
// CHECK: math.erf {{.*}} : f32
func.func @fallback(%x: memref<64xf32>, %y: memref<64xf32>,
                    %s: memref<64xf32, strided<[2]>>) {
  affine.for %i = 0 to 33 {
    %v = affine.load %x[%i] : memref<64xf32>
    %r = math.exp %v : f32
    affine.store %r, %y[%i] : memref<64xf32>
  }
  affine.for %i = 0 to 64 {
    %v = affine.load %s[%i] : memref<64xf32, strided<[2]>>
    %r = math.erf %v : f32
    affine.store %r, %y[%i] : memref<64xf32>
  }
  affine.for %i = 0 to 32 {
    %v = affine.load %x[%i] : memref<64xf32>
    %r = math.erf %v : f32
    affine.store %r, %x[%i + 1] : memref<64xf32>
  }
  return
}

// DEFAULT-LABEL: func.func @existing
// DEFAULT: math.erf
// DEFAULT-NOT: math.exp
// DEFAULT: return
// CHECK-LABEL: func.func @existing
// CHECK-NOT: math.erf
// CHECK-NOT: math.exp
// CHECK: return
func.func @existing(%x: vector<8xf32>) -> vector<8xf32> {
  %a = math.erf %x : vector<8xf32>
  %b = math.exp %a : vector<8xf32>
  return %b : vector<8xf32>
}

// Keep row reductions scalar. Widen division and rsqrt without introducing
// a polynomial or reciprocal approximation.
// CHECK-LABEL: func.func @row_scale
// CHECK: math.rsqrt {{.*}} : f32
// CHECK: arith.divf {{.*}} : f32
// DIV-LABEL: func.func @row_scale
// DIV: affine.for {{.*}} step 8
// DIV: math.rsqrt {{.*}} : vector<8xf32>
// DIV: arith.divf {{.*}} : vector<8xf32>
// DIV: vector.transfer_write
// DIV: affine.for
// DIV-NOT: vector.transfer
// DIV: arith.divf {{.*}} : f32
// DIV: affine.store
func.func @row_scale(%x: memref<24xf32>, %out: memref<24xf32>,
                     %sum: memref<1xf32>, %scale: f32) {
  affine.for %i = 0 to 24 {
    %v = affine.load %x[%i] : memref<24xf32>
    %a = math.rsqrt %v : f32
    %b = arith.divf %a, %scale : f32
    affine.store %b, %out[%i] : memref<24xf32>
  }
  affine.for %j = 0 to 24 {
    %v = affine.load %out[%j] : memref<24xf32>
    %r = affine.load %sum[0] : memref<1xf32>
    %d = arith.divf %v, %scale : f32
    %s = arith.addf %r, %d : f32
    affine.store %s, %sum[0] : memref<1xf32>
  }
  return
}

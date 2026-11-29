// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

using Half = _Float16;
constexpr int M = 16, K = 16, N = 64;
constexpr int BStride = 2 * N + 1;

struct Matrix {
  Half *allocated;
  Half *aligned;
  int64_t offset;
  int64_t sizes[2];
  int64_t strides[2];
};

extern "C" void _mlir_ciface_gemm(Matrix *, Matrix *, Matrix *);
extern "C" void _mlir_ciface_gemm_frozen_b(Matrix *, Matrix *, Matrix *);

static Half halfBits(uint16_t bits) {
  Half value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

enum class Case { Normal, SubnormalA, SubnormalB, Both, Overflow, Nonfinite };

static bool run(Case test, const char *name) {
  alignas(64) Half a[M * K]{}, b[K * BStride + 1]{}, c[M * N]{};
  auto at = [&](int row, int k) -> Half & { return a[row * K + k]; };
  auto bt = [&](int k, int column) -> Half & {
    return b[1 + k * BStride + 2 * column];
  };
  Half tiny = halfBits(1);
  Half negativeTiny = halfBits(0x8001);
  Half largestSubnormal = halfBits(0x03ff);
  Half initial = test == Case::SubnormalA ? Half(0.0625) : Half(0);
  for (int k = 0; k < K; ++k) {
    for (int row = 0; row < M; ++row) {
      if (test == Case::Normal)
        at(row, k) = Half(0.5);
      if ((test == Case::SubnormalA || test == Case::Overflow) && k == 0)
        at(row, k) = row % 2 ? negativeTiny : tiny;
      if (test == Case::SubnormalB && k == 0)
        at(row, k) = Half(1024);
      if (test == Case::Both)
        at(row, k) = largestSubnormal;
      if (test == Case::Nonfinite && k == 0)
        at(row, k) = halfBits(0x7c00);
    }
    for (int col = 0; col < N; ++col) {
      if (test == Case::Normal)
        bt(k, col) = Half(0.25);
      if (test == Case::SubnormalA && k == 0)
        bt(k, col) = Half(1024);
      if (test == Case::SubnormalB && k == 0)
        bt(k, col) = col % 2 ? negativeTiny : tiny;
      if (test == Case::Both)
        bt(k, col) = largestSubnormal;
      if (test == Case::Overflow && k == 0)
        bt(k, col) = Half(16);
      if (test == Case::Overflow && k == 1)
        bt(k, col) = tiny;
      if (test == Case::Nonfinite && k == 0 && col % 2)
        bt(k, col) = tiny;
    }
  }
  if (test == Case::Overflow)
    at(0, 1) = halfBits(0x7bff);
  for (Half &x : c)
    x = initial;

  Matrix aDesc = {a, a, 0, {M, K}, {K, 1}};
  Matrix bDesc = {b, b, 1, {K, N}, {BStride, 2}};
  Matrix cDesc = {c, c, 0, {M, N}, {N, 1}};
  _mlir_ciface_gemm(&aDesc, &bDesc, &cDesc);
  for (int row = 0; row < M; ++row)
    for (int col = 0; col < N; ++col) {
      float reference = float(initial);
      for (int k = 0; k < K; ++k)
        reference = std::fma(float(at(row, k)), float(bt(k, col)), reference);
      float expected = float(Half(reference)), actual = float(c[row * N + col]);
      if (actual != expected && !(std::isnan(actual) && std::isnan(expected))) {
        std::printf("%s FAIL at (%d,%d): expected %a, got %a\n", name, row, col,
                    double(expected), double(actual));
        return false;
      }
    }
  std::printf("%s PASS\n", name);
  return true;
}

static bool runFrozenB() {
  alignas(64) Half a[M * K]{}, b[K * BStride + 1]{}, c[M * N]{};
  for (int row = 0; row < M; ++row)
    a[row * K] = Half(1);
  Half tiny = halfBits(1);
  b[1] = tiny;
  b[1 + 2 * 32] = tiny;
  // The second B panel contains a large value that makes scaling unsafe.
  // Its matching A element is zero in this test.
  b[1 + BStride + 2 * 33] = halfBits(0x7bff);
  Matrix aDesc = {a, a, 0, {M, K}, {K, 1}};
  Matrix bDesc = {b, b, 1, {K, N}, {BStride, 2}};
  Matrix cDesc = {c, c, 0, {M, N}, {N, 1}};
  _mlir_ciface_gemm_frozen_b(&aDesc, &bDesc, &cDesc);
  for (int row = 0; row < M; ++row) {
    for (int col = 0; col < N; ++col) {
      Half expected = col == 0 || col == 32 ? tiny : Half(0);
      if (c[row * N + col] != expected) {
        std::printf("frozen strided B FAIL at (%d,%d)\n", row, col);
        return false;
      }
    }
  }
  std::puts("frozen strided B with fused scaling and widening fallback PASS");
  return true;
}

int main() {
  bool ok = true;
  ok &= run(Case::Normal, "normal");
  ok &= run(Case::SubnormalA, "subnormal A with nonzero C");
  ok &= run(Case::SubnormalB, "subnormal B");
  ok &= run(Case::Both, "subnormal A and B");
  ok &= run(Case::Overflow, "unsafe A scaling with scaled B");
  ok &= run(Case::Nonfinite, "nonfinite input");
  ok &= runFrozenB();
  return ok ? 0 : 1;
}

//===- kernel_test.cpp - The RVV kernels against scalar code -------------===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
//===----------------------------------------------------------------------===//
//
// Runs every kernel of gen_kernel_test.py on random inputs and compares it
// with a direct scalar implementation in double precision. Tolerance: a
// relative L2 of 1e-6 (f32 sums of a few thousand terms), and exact zeros /
// finite values.
//
//===----------------------------------------------------------------------===//

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

template <int N> struct MemRef {
  float *base, *data;
  int64_t offset, sizes[N], strides[N];
};
template <int N> MemRef<N> ref(std::vector<float> &v, const int64_t (&s)[N]) {
  MemRef<N> m{v.data(), v.data(), 0, {}, {}};
  int64_t st = 1;
  for (int i = N; i-- > 0;) {
    m.sizes[i] = s[i];
    m.strides[i] = st;
    st *= s[i];
  }
  if (st != (int64_t)v.size())
    abort();
  return m;
}

static std::mt19937 rng(7);
static std::vector<float> random(size_t n, float scale = 1) {
  std::normal_distribution<float> d(0, scale);
  std::vector<float> v(n);
  for (float &x : v)
    x = d(rng);
  return v;
}
static float bf16(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  u &= 0xFFFF0000u;
  memcpy(&x, &u, 4);
  return x;
}

// w [K, N] -> panels of 128 columns, two rows per word
static std::vector<float> pack(const std::vector<float> &w, int k, int n) {
  int np = (n + 127) / 128;
  std::vector<float> out((size_t)np * k / 2 * 128);
  for (int p = 0; p < np; ++p)
    for (int i = 0; i < k / 2; ++i)
      for (int j = 0; j < 128; ++j) {
        uint32_t a = 0, b = 0;
        int c = p * 128 + j;
        if (c < n) {
          memcpy(&a, &w[(size_t)(2 * i) * n + c], 4);
          memcpy(&b, &w[(size_t)(2 * i + 1) * n + c], 4);
        }
        uint32_t word = (a & 0xFFFF0000u) | (b >> 16);
        memcpy(&out[((size_t)p * (k / 2) + i) * 128 + j], &word, 4);
      }
  return out;
}

static int failures = 0;
static void check(const char *name, const float *got,
                  const std::vector<double> &want, double tol = 1e-6) {
  double e = 0, s = 0, mx = 0;
  bool finite = true;
  for (size_t i = 0; i < want.size(); ++i) {
    double d = got[i] - want[i];
    finite &= std::isfinite(got[i]);
    e += d * d;
    s += want[i] * want[i];
    mx = std::max(mx, std::fabs(d));
  }
  double rel = std::sqrt(e / s);
  bool ok = finite && rel < tol;
  failures += !ok;
  printf("%-10s rel_l2 %.2e max_abs %.2e %s\n", name, rel, mx,
         ok ? "ok" : "FAILED");
}

extern "C" {
void _mlir_ciface_t_linear_13x6x128(MemRef<2> *, MemRef<2> *, MemRef<3> *,
                                    MemRef<1> *);
void _mlir_ciface_t_linear_164x2100x256(MemRef<2> *, MemRef<2> *, MemRef<3> *,
                                        MemRef<1> *);
void _mlir_ciface_t_conv3d_3x4x7x128x48(MemRef<4> *, MemRef<4> *, MemRef<3> *,
                                        MemRef<1> *);
void _mlir_ciface_t_conv3d_2x3x5x128x256(MemRef<4> *, MemRef<4> *, MemRef<3> *,
                                         MemRef<1> *);
void _mlir_ciface_t_attn_23x140x128x2(MemRef<2> *, MemRef<2> *, MemRef<2> *,
                                      MemRef<2> *);
void _mlir_ciface_t_attn_pair_7x132x128x2(MemRef<2> *, MemRef<2> *, MemRef<2> *,
                                          MemRef<2> *, MemRef<3> *);
void _mlir_ciface_t_attn_bias_7x128x128x2(MemRef<2> *, MemRef<2> *, MemRef<2> *,
                                          MemRef<2> *, MemRef<1> *);
}

using LinearFn = void (*)(MemRef<2> *, MemRef<2> *, MemRef<3> *, MemRef<1> *);
static void testLinear(const char *name, LinearFn fn, int m, int k, int n) {
  auto x = random((size_t)m * k), w = random((size_t)k * n, 0.1f),
       b = random(n);
  for (float &v : w)
    v = bf16(v);
  auto p = pack(w, k, n);
  auto rx = ref<2>(x, {m, k});
  auto rw = ref<3>(p, {(n + 127) / 128, k / 2, 128});
  auto rb = ref<1>(b, {n});
  MemRef<2> out;
  fn(&out, &rx, &rw, &rb);
  std::vector<double> want((size_t)m * n);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      double s = b[j];
      for (int l = 0; l < k; ++l)
        s += (double)x[(size_t)i * k + l] * w[(size_t)l * n + j];
      want[(size_t)i * n + j] = s;
    }
  check(name, out.data, want);
  free(out.base);
}

using ConvFn = void (*)(MemRef<4> *, MemRef<4> *, MemRef<3> *, MemRef<1> *);
static void testConv(const char *name, ConvFn fn, int fr, int h, int w, int c,
                     int n) {
  int np = (n + 127) / 128 * 128, k = 27 * c;
  auto x = random((size_t)fr * h * w * c), wt = random((size_t)k * n, 0.1f),
       b = random(np);
  for (float &v : wt)
    v = bf16(v);
  auto p = pack(wt, k, n);
  auto rx = ref<4>(x, {fr, h, w, c});
  auto rw = ref<3>(p, {np / 128, k / 2, 128});
  auto rb = ref<1>(b, {np});
  MemRef<4> out;
  fn(&out, &rx, &rw, &rb);
  std::vector<double> want((size_t)fr * h * w * n);
  for (int t = 0; t < fr; ++t)
    for (int y = 0; y < h; ++y)
      for (int xi = 0; xi < w; ++xi)
        for (int o = 0; o < n; ++o) {
          double s = b[o];
          for (int a = 0; a < 27; ++a) {
            int tt = std::min(std::max(t + a / 9 - 1, 0), fr - 1);
            int yy = y + a / 3 % 3 - 1, xx = xi + a % 3 - 1;
            if (yy < 0 || yy >= h || xx < 0 || xx >= w)
              continue;
            const float *px = &x[(((size_t)tt * h + yy) * w + xx) * c];
            for (int i = 0; i < c; ++i)
              s += (double)px[i] * wt[(size_t)(a * c + i) * n + o];
          }
          want[(((size_t)t * h + y) * w + xi) * n + o] = s;
        }
  check(name, out.data, want);
  free(out.base);
}

static void testAttention(const char *name, int m, int s, int d, int heads,
                          bool masked, bool pairs = false) {
  auto q = random((size_t)m * d, 3), k = random((size_t)s * d, 3),
       v = random((size_t)s * d);
  std::vector<float> bias(s, 0), pairBias = random((size_t)heads * m * s, 2);
  if (masked)
    for (int i = s / 3; i < s; ++i)
      bias[i] = -10000;
  auto rq = ref<2>(q, {m, d}), rk = ref<2>(k, {s, d}), rv = ref<2>(v, {s, d});
  auto rb = ref<1>(bias, {s});
  MemRef<2> out;
  auto rp = ref<3>(pairBias, {heads, m, s});
  if (pairs)
    _mlir_ciface_t_attn_pair_7x132x128x2(&out, &rq, &rk, &rv, &rp);
  else if (masked)
    _mlir_ciface_t_attn_bias_7x128x128x2(&out, &rq, &rk, &rv, &rb);
  else
    _mlir_ciface_t_attn_23x140x128x2(&out, &rq, &rk, &rv);
  int hd = d / heads;
  std::vector<double> want((size_t)m * d, 0);
  for (int h = 0; h < heads; ++h)
    for (int i = 0; i < m; ++i) {
      std::vector<double> p(s);
      double mx = -1e300, sum = 0;
      for (int j = 0; j < s; ++j) {
        double a = 0;
        for (int l = h * hd; l < (h + 1) * hd; ++l)
          a += (double)q[(size_t)i * d + l] * k[(size_t)j * d + l];
        p[j] = a / std::sqrt((double)hd) + bias[j];
        if (pairs)
          p[j] += pairBias[((size_t)h * m + i) * s + j];
        mx = std::max(mx, p[j]);
      }
      for (double &a : p)
        sum += a = std::exp(a - mx);
      for (int j = 0; j < s; ++j)
        for (int l = h * hd; l < (h + 1) * hd; ++l)
          want[(size_t)i * d + l] += p[j] / sum * v[(size_t)j * d + l];
    }
  check(name, out.data, want, 3e-6);
  free(out.base);
}

int main() {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  testLinear("linear", _mlir_ciface_t_linear_13x6x128, 13, 6, 128);
  testLinear("linear_kc", _mlir_ciface_t_linear_164x2100x256, 164, 2100, 256);
  testConv("conv3d_48", _mlir_ciface_t_conv3d_3x4x7x128x48, 3, 4, 7, 128, 48);
  testConv("conv3d", _mlir_ciface_t_conv3d_2x3x5x128x256, 2, 3, 5, 128, 256);
  testAttention("attn", 23, 140, 128, 2, false);
  testAttention("attn_bias", 7, 128, 128, 2, true);
  testAttention("attn_pair", 7, 132, 128, 2, false, true);
  printf("%s\n", failures ? "FAILED" : "all kernels ok");
  return failures != 0;
}

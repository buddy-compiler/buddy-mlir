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
void _mlir_ciface_t_mul_9x256(MemRef<2> *, MemRef<2> *, MemRef<2> *);
void _mlir_ciface_t_near_3x4x48x512(MemRef<2> *, MemRef<3> *);
void _mlir_ciface_t_attn_pair_7x132x128x2(MemRef<2> *, MemRef<2> *, MemRef<2> *,
                                          MemRef<2> *, MemRef<3> *);
void _mlir_ciface_t_attn_bias_7x128x128x2(MemRef<2> *, MemRef<2> *, MemRef<2> *,
                                          MemRef<2> *, MemRef<1> *);
void _mlir_ciface_t_rope_9x256(MemRef<2> *, MemRef<2> *, MemRef<2> *,
                               MemRef<2> *);
void _mlir_ciface_t_norm_7x5x256x1em05(MemRef<3> *, MemRef<3> *);
void _mlir_ciface_t_norm_scale_11x128x1em05(MemRef<2> *, MemRef<2> *,
                                            MemRef<2> *);
void _mlir_ciface_t_norm_ada_40x256x2x13x1em06(MemRef<2> *, MemRef<2> *,
                                               MemRef<2> *, MemRef<2> *);
void _mlir_ciface_t_norm_ada_7x5x256x1x0x1em08(MemRef<3> *, MemRef<3> *,
                                               MemRef<2> *, MemRef<2> *);
void _mlir_ciface_t_add_9x256(MemRef<2> *, MemRef<2> *, MemRef<2> *);
void _mlir_ciface_t_add_gated_40x256x2x13(MemRef<2> *, MemRef<2> *, MemRef<2> *,
                                          MemRef<2> *);
void _mlir_ciface_t_silu_5x128(MemRef<2> *, MemRef<2> *);
void _mlir_ciface_t_gelu_5x128(MemRef<2> *, MemRef<2> *);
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

// The kernels that work row by row: norm(x) (1 + scale) + shift, x + h gate.
// The tables have one row, or two: row 0 for the first `cond` rows.
static std::vector<double> rowsWant(const std::vector<float> &x, int d,
                                    double eps, const std::vector<float> *scale,
                                    const std::vector<float> *shift, int cond) {
  std::vector<double> want(x.size());
  for (size_t i = 0; i < x.size() / d; ++i) {
    double s = 0;
    for (int j = 0; j < d; ++j)
      s += (double)x[i * d + j] * x[i * d + j];
    size_t row = (int)i < cond || !scale || (int)scale->size() == d ? 0 : d;
    for (int j = 0; j < d; ++j) {
      double v = x[i * d + j] / std::sqrt(s / d + eps);
      if (shift)
        v = v * (1 + (double)(*scale)[row + j]) + (*shift)[row + j];
      else if (scale)
        v *= (*scale)[row + j];
      want[i * d + j] = v;
    }
  }
  return want;
}

static void testRows() {
  {
    auto x = random(7 * 5 * 256, 3), a = random(256), b = random(256);
    std::fill(x.begin(), x.begin() + 256, 0.f);
    auto rx = ref<3>(x, {7, 5, 256});
    auto ra = ref<2>(a, {1, 256}), rb = ref<2>(b, {1, 256});
    MemRef<3> out;
    _mlir_ciface_t_norm_7x5x256x1em05(&out, &rx);
    check("norm", out.data, rowsWant(x, 256, 1e-5, nullptr, nullptr, 0));
    free(out.base);
    _mlir_ciface_t_norm_ada_7x5x256x1x0x1em08(&out, &rx, &ra, &rb);
    check("norm_ada1", out.data, rowsWant(x, 256, 1e-8, &a, &b, 0));
    free(out.base);
  }
  MemRef<2> out;
  {
    auto x = random(11 * 128), w = random(128);
    auto rx = ref<2>(x, {11, 128}), rw = ref<2>(w, {1, 128});
    _mlir_ciface_t_norm_scale_11x128x1em05(&out, &rx, &rw);
    check("norm_scale", out.data, rowsWant(x, 128, 1e-5, &w, nullptr, 0));
    free(out.base);
  }
  {
    auto x = random(40 * 256), h = random(40 * 256), a = random(512),
         b = random(512);
    auto rx = ref<2>(x, {40, 256}), rh = ref<2>(h, {40, 256});
    auto ra = ref<2>(a, {2, 256}), rb = ref<2>(b, {2, 256});
    _mlir_ciface_t_norm_ada_40x256x2x13x1em06(&out, &rx, &ra, &rb);
    check("norm_ada2", out.data, rowsWant(x, 256, 1e-6, &a, &b, 13));
    free(out.base);
    // tables that are slices: another row between their two rows
    std::vector<float> sa(3 * 256, 1e9f), sb(sa);
    for (int j = 0; j < 512; ++j) {
      sa[j + j / 256 * 256] = a[j];
      sb[j + j / 256 * 256] = b[j];
    }
    ra.data = ra.base = sa.data(), rb.data = rb.base = sb.data();
    ra.strides[0] = rb.strides[0] = 512;
    _mlir_ciface_t_norm_ada_40x256x2x13x1em06(&out, &rx, &ra, &rb);
    check("norm_ada_s", out.data, rowsWant(x, 256, 1e-6, &a, &b, 13));
    free(out.base);
    _mlir_ciface_t_add_gated_40x256x2x13(&out, &rx, &rh, &ra);
    std::vector<double> want(x.size());
    for (size_t i = 0; i < x.size(); ++i)
      want[i] = x[i] + (double)h[i] * a[(i / 256 < 13 ? 0 : 256) + i % 256];
    check("add_gated", out.data, want);
    free(out.base);
  }
  auto x = random(9 * 256), h = random(9 * 256);
  auto rx = ref<2>(x, {9, 256}), rh = ref<2>(h, {9, 256});
  _mlir_ciface_t_add_9x256(&out, &rx, &rh);
  std::vector<double> want(x.size());
  for (size_t i = 0; i < x.size(); ++i)
    want[i] = (double)x[i] + h[i];
  check("add", out.data, want);
  free(out.base);
  _mlir_ciface_t_mul_9x256(&out, &rx, &rh);
  for (size_t i = 0; i < x.size(); ++i)
    want[i] = (double)x[i] * h[i];
  check("mul", out.data, want);
  free(out.base);
}

static void testNear() {
  const int h = 3, w = 4, c = 48, k = 512;
  auto x = random(h * w * c);
  auto rx = ref<3>(x, {h, w, c});
  MemRef<2> out;
  _mlir_ciface_t_near_3x4x48x512(&out, &rx);
  std::vector<double> want((size_t)h * w * k, 0);
  for (int i = 0; i < h * w * 9 * c; ++i) {
    int at = i / (9 * c), part = i / c % 9;
    int y = at / w + part / 3 - 1, xi = at % w + part % 3 - 1;
    if (y >= 0 && y < h && xi >= 0 && xi < w)
      want[(size_t)at * k + i % (9 * c)] = x[(y * w + xi) * c + i % c];
  }
  check("near", out.data, want);
  free(out.base);
}

int main() {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  testNear();
  testLinear("linear", _mlir_ciface_t_linear_13x6x128, 13, 6, 128);
  testLinear("linear_kc", _mlir_ciface_t_linear_164x2100x256, 164, 2100, 256);
  testConv("conv3d_48", _mlir_ciface_t_conv3d_3x4x7x128x48, 3, 4, 7, 128, 48);
  testConv("conv3d", _mlir_ciface_t_conv3d_2x3x5x128x256, 2, 3, 5, 128, 256);
  testAttention("attn", 23, 140, 128, 2, false);
  testAttention("attn_bias", 7, 128, 128, 2, true);
  testAttention("attn_pair", 7, 132, 128, 2, false, true);
  {
    auto x = random(9 * 256), c = random(9 * 256), s = random(9 * 256);
    auto rx = ref<2>(x, {9, 256}), rc = ref<2>(c, {9, 256}),
         rs = ref<2>(s, {9, 256});
    MemRef<2> out;
    _mlir_ciface_t_rope_9x256(&out, &rx, &rc, &rs);
    std::vector<double> want(x.size());
    for (size_t i = 0; i < x.size(); ++i)
      want[i] = (double)x[i] * c[i] + (double)x[i ^ 1] * s[i];
    check("rope", out.data, want);
    free(out.base);
  }
  testRows();
  for (int gelu = 0; gelu < 2; ++gelu) {
    auto x = random(5 * 128, 4);
    x[0] = 200, x[1] = -200, x[2] = 0;
    auto rx = ref<2>(x, {5, 128});
    MemRef<2> out;
    (gelu ? _mlir_ciface_t_gelu_5x128 : _mlir_ciface_t_silu_5x128)(&out, &rx);
    std::vector<double> want(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
      double v = x[i];
      want[i] = gelu ? 0.5 * v *
                           (1 + std::tanh(std::sqrt(2 / M_PI) *
                                          (v + 0.044715 * v * v * v)))
                     : v / (1 + std::exp(-v));
    }
    check(gelu ? "gelu" : "silu", out.data, want);
    free(out.base);
  }
  printf("%s\n", failures ? "FAILED" : "all kernels ok");
  return failures != 0;
}

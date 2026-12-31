//===- kernel_test.cpp - The kernels against scalar code ------------------===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// Runs every kernel of gen_kernel_test.py on random inputs and compares it
// with a direct scalar implementation in double precision. Tolerance: a
// relative L2 of 1e-6 (f32 sums of a few thousand terms), and exact zeros /
// finite values.
//
// Every buffer of the kernels, inputs included, ends at a page that cannot be
// accessed: reading or writing past the end is a crash.
//
// With LTX_IME the kernels are those for the matrix engine. `vfmadot` below
// does what the instruction does; the argument of the program says whether
// buddy_spacemit_tcm_here finds a TCM: "none", "all" (every call) or "some"
// (every other call, as if the threads moved between cores).
//
//===----------------------------------------------------------------------===//

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>
#ifdef LTX_IME
#include <atomic>
#include <riscv_vector.h>
#endif

static std::mutex guardLock;
static std::map<void *, std::pair<void *, size_t>> guarded;

extern "C" void *guardedMalloc(size_t bytes) {
  size_t page = sysconf(_SC_PAGESIZE);
  size_t body = (bytes + page - 1) / page * page;
  char *map = (char *)mmap(nullptr, body + page, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (map == MAP_FAILED || mprotect(map + body, page, PROT_NONE))
    abort();
  void *p = map + body - bytes;
  std::lock_guard<std::mutex> lock(guardLock);
  guarded[p] = {map, body + page};
  return p;
}
extern "C" void guardedFree(void *p) {
  std::lock_guard<std::mutex> lock(guardLock);
  auto it = guarded.find(p);
  if (it == guarded.end())
    abort();
  munmap(it->second.first, it->second.second);
  guarded.erase(it);
}
template <class T> struct GuardedAllocator {
  using value_type = T;
  GuardedAllocator() = default;
  template <class U> GuardedAllocator(const GuardedAllocator<U> &) {}
  T *allocate(size_t n) { return (T *)guardedMalloc(n * sizeof(T)); }
  void deallocate(T *p, size_t) { guardedFree(p); }
  bool operator==(const GuardedAllocator &) const { return true; }
  bool operator!=(const GuardedAllocator &) const { return false; }
};
using Floats = std::vector<float, GuardedAllocator<float>>;

template <int N> struct MemRef {
  float *base, *data;
  int64_t offset, sizes[N], strides[N];
};
template <int N> MemRef<N> ref(Floats &v, const int64_t (&s)[N]) {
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
static Floats random(size_t n, float scale = 1) {
  std::normal_distribution<float> d(0, scale);
  Floats v(n);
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

#ifdef LTX_IME
constexpr int PANEL = 32;
constexpr double TOLERANCE = 2e-6, TOLERANCE_CONV = 5e-4; // fp16 activations

// w [K, N] -> fp16 [N / 32][K / 8][4][8 columns][8 rows], times 2^12
static Floats pack(const Floats &w, int k, int n) {
  int np = (n + 31) / 32;
  Floats out((size_t)np * k / 2 * 32);
  _Float16 *o = (_Float16 *)out.data();
  for (int p = 0; p < np; ++p)
    for (int i = 0; i < k; i += 8)
      for (int j = 0; j < 32; ++j)
        for (int l = 0; l < 8; ++l, ++o) {
          int c = p * 32 + j;
          *o = c < n ? (_Float16)(w[(size_t)(i + l) * n + c] * 4096) : 0;
        }
  return out;
}

// c[8][8] += a[8][8] b[8][8]^T; fp16 subnormals count as zero.
extern "C" vfloat32m2_t _mlir_ciface_vfmadot(vfloat32m2_t c, vfloat16m1_t a,
                                             vfloat16m1_t b) {
  _Float16 x[64], y[64];
  float s[64];
  __riscv_vse16(x, a, 64);
  __riscv_vse16(y, b, 64);
  __riscv_vse32(s, c, 64);
  auto value = [](_Float16 v) {
    float f = v;
    return std::fabs(f) < 0x1p-14f ? 0.0f : f;
  };
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j)
      for (int l = 0; l < 8; ++l)
        s[i * 8 + j] += value(x[i * 8 + l]) * value(y[j * 8 + l]);
  return __riscv_vle32_v_f32m2(s, 64);
}

// runtime/spacemit/BuddySpacemitTcm.c, with ordinary memory. Thread u is on
// core pair u / 2.
enum { TCM_NONE, TCM_ALL, TCM_SOME };
static int tcmMode;
extern "C" int32_t __kmpc_global_thread_num(void *);
extern "C" int64_t _mlir_ciface_buddy_spacemit_tcm_pair(int64_t region,
                                                        int64_t regions,
                                                        int64_t bytes) {
  static std::vector<void *> memory = [&] {
    std::vector<void *> v;
    for (int i = 0; i < 4; ++i)
      v.push_back(guardedMalloc(768 * 1024));
    return v;
  }();
  if (tcmMode == TCM_NONE || region < 0 || region >= regions || region >= 4 ||
      bytes > 768 * 1024)
    return 0;
  return (int64_t)memory[region];
}
extern "C" int64_t _mlir_ciface_buddy_spacemit_tcm_here(int64_t regions,
                                                        int64_t bytes) {
  static std::atomic<int> calls[64];
  int u = __kmpc_global_thread_num(nullptr);
  if (tcmMode == TCM_SOME && calls[u]++ % 2)
    return 0;
  return _mlir_ciface_buddy_spacemit_tcm_pair(u / 2, regions, bytes);
}
#else
constexpr int PANEL = 128;
constexpr double TOLERANCE = 1e-6, TOLERANCE_CONV = 1e-6;

// w [K, N] -> panels of 128 columns, two rows per word
static Floats pack(const Floats &w, int k, int n) {
  int np = (n + 127) / 128;
  Floats out((size_t)np * k / 2 * 128);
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
#endif

static int failures = 0;
static void check(const char *name, const float *got,
                  const std::vector<double> &want, double tol) {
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
#ifdef LTX_IME
#define LINEAR_1 _mlir_ciface_t_linear_13x128x128
#define LINEAR_2 _mlir_ciface_t_linear_36x640x320
#define ATTN _mlir_ciface_t_attn_23x144x256x4
#define ATTN_BIAS _mlir_ciface_t_attn_bias_7x128x256x4
#define ATTN_PAIR _mlir_ciface_t_attn_pair_16x48x256x4
#else
#define LINEAR_1 _mlir_ciface_t_linear_13x6x128
#define LINEAR_2 _mlir_ciface_t_linear_164x2100x256
#define ATTN _mlir_ciface_t_attn_23x140x128x2
#define ATTN_BIAS _mlir_ciface_t_attn_bias_7x128x128x2
#define ATTN_PAIR _mlir_ciface_t_attn_pair_7x132x128x2
#endif
void LINEAR_1(MemRef<2> *, MemRef<3> *, MemRef<1> *, MemRef<2> *);
void LINEAR_2(MemRef<2> *, MemRef<3> *, MemRef<1> *, MemRef<2> *);
void _mlir_ciface_t_conv3d_3x4x7x128x48(MemRef<4> *, MemRef<3> *, MemRef<1> *,
                                        MemRef<4> *);
void _mlir_ciface_t_conv3d_2x3x5x128x256(MemRef<4> *, MemRef<3> *, MemRef<1> *,
                                         MemRef<4> *);
#ifdef LTX_IME
void _mlir_ciface_t_conv3d_2x5x17x128x96_tcm32768(MemRef<4> *, MemRef<3> *,
                                                  MemRef<1> *, MemRef<4> *);
void _mlir_ciface_t_conv3d_2x5x17x128x96_tcm12288(MemRef<4> *, MemRef<3> *,
                                                  MemRef<1> *, MemRef<4> *);
void _mlir_ciface_t_conv3d_2x5x17x128x96_tcm4096(MemRef<4> *, MemRef<3> *,
                                                 MemRef<1> *, MemRef<4> *);
#endif
void ATTN(MemRef<2> *, MemRef<2> *, MemRef<2> *, MemRef<2> *);
void ATTN_PAIR(MemRef<2> *, MemRef<2> *, MemRef<2> *, MemRef<3> *, MemRef<2> *);
void ATTN_BIAS(MemRef<2> *, MemRef<2> *, MemRef<2> *, MemRef<1> *, MemRef<2> *);
}

using LinearFn = void (*)(MemRef<2> *, MemRef<3> *, MemRef<1> *, MemRef<2> *);
static void testLinear(const char *name, LinearFn fn, int m, int k, int n) {
  auto x = random((size_t)m * k), w = random((size_t)k * n, 0.1f),
       b = random(n);
  for (float &v : w)
    v = bf16(v);
  auto p = pack(w, k, n);
  auto rx = ref<2>(x, {m, k});
  auto rw = ref<3>(p, {(n + PANEL - 1) / PANEL, k / 2 * PANEL / 128, 128});
  auto rb = ref<1>(b, {n});
  Floats y((size_t)m * n, NAN);
  auto out = ref<2>(y, {m, n});
  fn(&rx, &rw, &rb, &out);
  std::vector<double> want((size_t)m * n);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      double s = b[j];
      for (int l = 0; l < k; ++l)
        s += (double)x[(size_t)i * k + l] * w[(size_t)l * n + j];
      want[(size_t)i * n + j] = s;
    }
  check(name, y.data(), want, TOLERANCE);
}

using ConvFn = void (*)(MemRef<4> *, MemRef<3> *, MemRef<1> *, MemRef<4> *);
// Kernels of one shape, by name. They add in the same order: the outputs must
// be the same bit for bit, which finds errors far below the tolerance.
static void testConv(const std::vector<std::pair<const char *, ConvFn>> &fns,
                     int fr, int h, int w, int c, int n) {
  int np = (n + PANEL - 1) / PANEL * PANEL, k = 27 * c;
  auto x = random((size_t)fr * h * w * c), wt = random((size_t)k * n, 0.1f),
       b = random(np);
  for (float &v : wt)
    v = bf16(v);
  auto p = pack(wt, k, n);
  auto rx = ref<4>(x, {fr, h, w, c});
  auto rw = ref<3>(p, {np / PANEL, k / 2 * PANEL / 128, 128});
  auto rb = ref<1>(b, {np});
  std::vector<double> want((size_t)fr * h * w * n);
  auto row = [&](int t, int y) {
    for (int xi = 0; xi < w; ++xi) {
      double *s = &want[(((size_t)t * h + y) * w + xi) * n];
      std::copy_n(b.begin(), n, s);
      for (int a = 0; a < 27; ++a) {
        int tt = std::min(std::max(t + a / 9 - 1, 0), fr - 1);
        int yy = y + a / 3 % 3 - 1, xx = xi + a % 3 - 1;
        if (yy < 0 || yy >= h || xx < 0 || xx >= w)
          continue;
        const float *px = &x[(((size_t)tt * h + yy) * w + xx) * c];
        for (int i = 0; i < c; ++i) {
          const float *pw = &wt[(size_t)(a * c + i) * n];
          for (int o = 0; o < n; ++o)
            s[o] += (double)px[i] * pw[o];
        }
      }
    }
  };
  std::vector<std::thread> threads; // slow under qemu
  for (int t = 0; t < fr; ++t)
    for (int y = 0; y < h; ++y)
      threads.emplace_back(row, t, y);
  for (auto &t : threads)
    t.join();
  Floats y0;
  for (auto [name, fn] : fns) {
    Floats y((size_t)fr * h * w * n, NAN);
    auto out = ref<4>(y, {fr, h, w, n});
    fn(&rx, &rw, &rb, &out);
    check(name, y.data(), want, TOLERANCE_CONV);
    if (y0.empty())
      y0 = y;
    if (std::memcmp(y.data(), y0.data(), y.size() * sizeof(float))) {
      printf("%-10s differs from %s FAILED\n", name, fns[0].first);
      ++failures;
    }
  }
}

static void testAttention(const char *name, int m, int s, int d, int heads,
                          bool masked, bool pairs = false) {
  auto q = random((size_t)m * d, 3), k = random((size_t)s * d, 3),
       v = random((size_t)s * d);
  Floats bias(s, 0), pairBias = random((size_t)heads * m * s, 2);
  if (masked)
    for (int i = s / 3; i < s; ++i)
      bias[i] = -10000;
  auto rq = ref<2>(q, {m, d}), rk = ref<2>(k, {s, d}), rv = ref<2>(v, {s, d});
  auto rb = ref<1>(bias, {s});
  Floats y((size_t)m * d, NAN);
  auto out = ref<2>(y, {m, d});
  auto rp = ref<3>(pairBias, {heads, m, s});
  if (pairs)
    ATTN_PAIR(&rq, &rk, &rv, &rp, &out);
  else if (masked)
    ATTN_BIAS(&rq, &rk, &rv, &rb, &out);
  else
    ATTN(&rq, &rk, &rv, &out);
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
  check(name, y.data(), want, 3e-6);
}

int main(int argc, char **argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
#ifdef LTX_IME
  std::string tcm = argc > 1 ? argv[1] : "none";
  tcmMode = tcm == "all" ? TCM_ALL : tcm == "some" ? TCM_SOME : TCM_NONE;
  testLinear("linear", LINEAR_1, 13, 128, 128);
  testLinear("linear_kc", LINEAR_2, 36, 640, 320);
#else
  (void)argc, (void)argv;
  testLinear("linear", LINEAR_1, 13, 6, 128);
  testLinear("linear_kc", LINEAR_2, 164, 2100, 256);
#endif
  testConv({{"conv3d_48", _mlir_ciface_t_conv3d_3x4x7x128x48}}, 3, 4, 7, 128,
           48);
  testConv({{"conv3d", _mlir_ciface_t_conv3d_2x3x5x128x256}}, 2, 3, 5, 128,
           256);
#ifdef LTX_IME
  testConv({{"conv3d_blk", _mlir_ciface_t_conv3d_2x5x17x128x96_tcm32768},
            {"conv3d_12u", _mlir_ciface_t_conv3d_2x5x17x128x96_tcm12288},
            {"conv3d_mem", _mlir_ciface_t_conv3d_2x5x17x128x96_tcm4096}},
           2, 5, 17, 128, 96);
  testAttention("attn", 23, 144, 256, 4, false);
  testAttention("attn_bias", 7, 128, 256, 4, true);
  testAttention("attn_pair", 16, 48, 256, 4, false, true);
#else
  testAttention("attn", 23, 140, 128, 2, false);
  testAttention("attn_bias", 7, 128, 128, 2, true);
  testAttention("attn_pair", 7, 132, 128, 2, false, true);
#endif
  printf("%s\n", failures ? "FAILED" : "all kernels ok");
  return failures != 0;
}

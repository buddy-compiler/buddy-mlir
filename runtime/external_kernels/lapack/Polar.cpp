// Reduced SVD for a batch of real rectangular matrices (LP64 LAPACK).
#include "LapackStatus.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" {
void sgesdd_(const char *, const int *, const int *, float *, const int *,
             float *, float *, const int *, float *, const int *, float *,
             const int *, int *, int *);
void dgesdd_(const char *, const int *, const int *, double *, const int *,
             double *, double *, const int *, double *, const int *, double *,
             const int *, int *, int *);
}

template <typename T, typename SVD>
static void polar(const T *input, T *unitary, T *positive, int64_t batch,
                  int64_t rows, int64_t cols, SVD svd) {
  if (!batch || !cols)
    return;
  if (!rows) {
    std::fill_n(positive, batch * cols * cols, T(0));
    return;
  }
  const int m = static_cast<int>(rows), n = static_cast<int>(cols);
  const int k = std::min(m, n);
  using R = decltype(std::real(T{}));
  std::vector<T> a(rows * cols), u(rows * k), vt(k * cols);
  std::vector<R> sigma(k);
  std::vector<int> iw(8 * int64_t(k));
  const char job = 'S';
  int info = 0, query = -1;
  T wquery = 0;
  svd(&job, &m, &n, a.data(), &m, sigma.data(), u.data(), &m, vt.data(), &k,
      &wquery, &query, iw.data(), &info);
  if (info != 0) {
    reportLapackInfo(info);
    return;
  }
  int lwork = workspaceSize(std::real(wquery));
  if (!lwork) {
    reportLapackInfo(workspaceOverflow);
    return;
  }
  std::vector<T> work(lwork);
  for (int64_t b = 0; b < batch; ++b, input += rows * cols,
               unitary += rows * cols, positive += cols * cols) {
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < m; ++i)
        a[i + j * rows] = input[i * cols + j];
    svd(&job, &m, &n, a.data(), &m, sigma.data(), u.data(), &m, vt.data(), &k,
        work.data(), &lwork, iw.data(), &info);
    if (info != 0) {
      reportLapackInfo(info);
      return;
    }
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j) {
        T sum = 0;
        for (int t = 0; t < k; ++t)
          sum += u[i + rows * t] * vt[t + int64_t(k) * j];
        unitary[i * cols + j] = sum;
      }
    for (int i = 0; i < n; ++i)
      for (int j = 0; j <= i; ++j) {
        T sum = 0;
        for (int t = 0; t < k; ++t)
          sum += adjoint(vt[t + int64_t(k) * i]) * sigma[t] *
                 vt[t + int64_t(k) * j];
        positive[i * cols + j] = sum;
        positive[j * cols + i] = adjoint(sum);
      }
  }
}

extern "C" void _mlir_ciface_buddy_polar_f32(const float *a, float *u, float *h,
                                             int64_t b, int64_t m, int64_t n) {
  runLapack([&] { polar(a, u, h, b, m, n, sgesdd_); });
}
extern "C" void _mlir_ciface_buddy_polar_f64(const double *a, double *u,
                                             double *h, int64_t b, int64_t m,
                                             int64_t n) {
  runLapack([&] { polar(a, u, h, b, m, n, dgesdd_); });
}

using C64 = std::complex<float>;
using C128 = std::complex<double>;
extern "C" {
void cgesdd_(const char *, const int *, const int *, C64 *, const int *,
             float *, C64 *, const int *, C64 *, const int *, C64 *,
             const int *, float *, int *, int *);
void zgesdd_(const char *, const int *, const int *, C128 *, const int *,
             double *, C128 *, const int *, C128 *, const int *, C128 *,
             const int *, double *, int *, int *);
}
template <typename C, typename SVD>
static void complexPolar(const C *a, C *u, C *h, int64_t batch, int64_t m,
                         int64_t n, SVD svd) {
  using R = decltype(std::real(C{}));
  if (!batch || !n)
    return;
  const int64_t k = std::min(m, n);
  std::vector<R> rw(k * std::max(5 * k + 7, 2 * std::max(m, n) + 2 * k + 1));
  auto solve = [&](auto job, auto rows, auto cols, auto matrix, auto lda,
                   auto sigma, auto left, auto ldu, auto vt, auto ldvt,
                   auto work, auto lw, auto iwork, auto info) {
    svd(job, rows, cols, matrix, lda, sigma, left, ldu, vt, ldvt, work, lw,
        rw.data(), iwork, info);
  };
  polar(a, u, h, batch, m, n, solve);
}
extern "C" void _mlir_ciface_buddy_polar_c64(const C64 *a, C64 *u, C64 *h,
                                             int64_t b, int64_t m, int64_t n) {
  runLapack([&] { complexPolar(a, u, h, b, m, n, cgesdd_); });
}
extern "C" void _mlir_ciface_buddy_polar_c128(const C128 *a, C128 *u, C128 *h,
                                              int64_t b, int64_t m, int64_t n) {
  runLapack([&] { complexPolar(a, u, h, b, m, n, zgesdd_); });
}

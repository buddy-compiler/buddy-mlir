// CPU Hermitian matrix square root for real LP64 LAPACK operands.
#include "LapackStatus.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" {
void ssyevd_(const char *, const char *, const int *, float *, const int *,
             float *, float *, const int *, int *, const int *, int *);
void dsyevd_(const char *, const char *, const int *, double *, const int *,
             double *, double *, const int *, int *, const int *, int *);
}

thread_local int buddyLapackInfo = 0;
extern "C" int buddy_take_lapack_info() {
  const int code = buddyLapackInfo;
  buddyLapackInfo = 0;
  return code;
}

template <typename T, typename Eigh>
static void matrixSqrth(const T *input, T *output, int64_t batch, int64_t dim,
                        Eigh eigh) {
  if (!dim || !batch)
    return;
  const int n = static_cast<int>(dim);
  const int stride = std::max(n, 1);
  const int64_t size = dim * dim;
  using R = decltype(std::real(T{}));
  std::vector<T> vectors(size);
  std::vector<R> values(n);
  int query = -1, iquery = 0, info = 0;
  T wquery = 0;
  const char job = 'V', triangle = 'L';
  eigh(&job, &triangle, &n, vectors.data(), &stride, values.data(), &wquery,
       &query, &iquery, &query, &info);
  if (info != 0) {
    reportLapackInfo(info);
    return;
  }
  int lwork = workspaceSize(std::real(wquery)), liwork = iquery;
  if (!lwork || liwork <= 0) {
    reportLapackInfo(workspaceOverflow);
    return;
  }
  std::vector<T> work(lwork);
  std::vector<int> iwork(liwork);
  for (int64_t b = 0; b < batch; ++b, input += size, output += size) {
    for (int j = 0; j < n; ++j)
      for (int i = j; i < n; ++i)
        vectors[i + j * dim] = input[i * dim + j];
    eigh(&job, &triangle, &n, vectors.data(), &stride, values.data(),
         work.data(), &lwork, iwork.data(), &liwork, &info);
    if (info != 0) {
      reportLapackInfo(info);
      return;
    }
    for (R &v : values)
      v = std::sqrt(std::max(v, R(0)));
    for (int i = 0; i < n; ++i)
      for (int j = 0; j <= i; ++j) {
        T sum = 0;
        for (int k = 0; k < n; ++k)
          sum +=
              vectors[i + k * dim] * values[k] * adjoint(vectors[j + k * dim]);
        output[i * dim + j] = sum;
        output[j * dim + i] = adjoint(sum);
      }
  }
}

extern "C" void _mlir_ciface_buddy_sqrth_f32(const float *a, float *out,
                                             int64_t b, int64_t n) {
  runLapack([&] { matrixSqrth(a, out, b, n, ssyevd_); });
}
extern "C" void _mlir_ciface_buddy_sqrth_f64(const double *a, double *out,
                                             int64_t b, int64_t n) {
  runLapack([&] { matrixSqrth(a, out, b, n, dsyevd_); });
}

using C64 = std::complex<float>;
using C128 = std::complex<double>;
extern "C" {
void cheevd_(const char *, const char *, const int *, C64 *, const int *,
             float *, C64 *, const int *, float *, const int *, int *,
             const int *, int *);
void zheevd_(const char *, const char *, const int *, C128 *, const int *,
             double *, C128 *, const int *, double *, const int *, int *,
             const int *, int *);
}

template <typename C, typename Eigh>
static void complexSqrth(const C *a, C *output, int64_t b, int64_t n,
                         Eigh eigh) {
  using R = decltype(std::real(C{}));
  std::vector<R> rwork(1);
  auto solve = [&](auto job, auto lower, auto size, auto matrix, auto lda,
                   auto values, auto work, auto lw, auto iwork, auto liw,
                   auto info) {
    int lrw = *lw == -1 ? -1 : static_cast<int>(rwork.size());
    eigh(job, lower, size, matrix, lda, values, work, lw, rwork.data(), &lrw,
         iwork, liw, info);
    if (*lw == -1 && *info == 0) {
      const int length = workspaceSize(rwork[0]);
      if (length == 0)
        *info = workspaceOverflow;
      else
        rwork.resize(length);
    }
  };
  matrixSqrth(a, output, b, n, solve);
}
extern "C" void _mlir_ciface_buddy_sqrth_c64(const C64 *a, C64 *o, int64_t b,
                                             int64_t n) {
  runLapack([&] { complexSqrth(a, o, b, n, cheevd_); });
}
extern "C" void _mlir_ciface_buddy_sqrth_c128(const C128 *a, C128 *o, int64_t b,
                                              int64_t n) {
  runLapack([&] { complexSqrth(a, o, b, n, zheevd_); });
}

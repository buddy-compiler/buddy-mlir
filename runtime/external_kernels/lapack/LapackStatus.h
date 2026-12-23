#pragma once
#include <complex>
#include <limits>
#include <new>
#include <stdexcept>

extern thread_local int buddyLapackInfo;
inline void reportLapackInfo(int code) {
  if (buddyLapackInfo == 0)
    buddyLapackInfo = code;
}
template <class T> T adjoint(T value) { return value; }
template <class T> std::complex<T> adjoint(std::complex<T> value) {
  return std::conj(value);
}

// LAPACK returns workspace lengths in the matrix scalar type, including
// single precision. Check in double before narrowing to the LP64 ABI.
inline int workspaceSize(double query) {
  if (query >= 1 && query <= std::numeric_limits<int>::max())
    return static_cast<int>(query);
  return 0;
}

constexpr int workspaceOverflow = -10000;
constexpr int workspaceAllocationFailed = -10001;

template <typename Fn> void runLapack(Fn compute) {
  try {
    compute();
  } catch (const std::bad_alloc &) {
    reportLapackInfo(workspaceAllocationFailed);
  } catch (const std::length_error &) {
    reportLapackInfo(workspaceOverflow);
  }
}

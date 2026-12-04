// CPU normal samples for the JIT. Use the generator's cached pair for short
// tensors and the contiguous ATen block ordering for longer tensors.
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/core/DistributionsHelper.h>
#include <cmath>
#include <cstdint>
#include <mutex>

template <typename T>
static void sample(T *out, intptr_t size) {
  if (!size)
    return;
  auto *gen = at::detail::getDefaultCPUGenerator().get<at::CPUGeneratorImpl>();
  std::lock_guard<std::mutex> guard(gen->mutex_);
  if (size < 16) {
    at::normal_distribution<double> normal(0., 1.);
    for (intptr_t i = 0; i < size; ++i)
      out[i] = static_cast<T>(normal(gen));
    return;
  }
  at::uniform_real_distribution<T> uniform(0, 1);
  auto transform = [](T *block) {
    for (int i = 0; i < 8; ++i) {
      T radius = std::sqrt(T(-2) * std::log(T(1) - block[i]));
      T theta = static_cast<T>(6.283185307179586476925286766559 * block[i + 8]);
      block[i] = radius * std::cos(theta);
      block[i + 8] = radius * std::sin(theta);
    }
  };
  for (intptr_t i = 0; i < size; ++i)
    out[i] = uniform(gen);
  for (intptr_t i = 0; i + 16 <= size; i += 16)
    transform(out + i);
  if (size % 16) {
    T *tail = out + size - 16;
    for (int i = 0; i < 16; ++i)
      tail[i] = uniform(gen);
    transform(tail);
  }
}

extern "C" void _mlir_ciface_buddy_cpu_normal_f32(float *out, intptr_t size) {
  sample(out, size);
}
extern "C" void _mlir_ciface_buddy_cpu_normal_f64(double *out, intptr_t size) {
  sample(out, size);
}

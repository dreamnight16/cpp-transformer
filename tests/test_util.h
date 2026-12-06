#pragma once

#include "ct/tensor.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ct::test {

inline void check_tensor_near(const Tensor& got, const Tensor& want, float atol, float rtol,
                              const std::string& label) {
  if (got.shape() != want.shape()) throw std::runtime_error(label + ": shape mismatch");
  if (!got.is_contiguous() || !want.is_contiguous()) {
    throw std::runtime_error(label + ": comparison expects contiguous tensors");
  }
  float worst = 0.0f;
  int64_t worst_index = -1;
  const int64_t total = got.size();
  for (int64_t i = 0; i < total; ++i) {
    const float a = got.data()[i];
    const float b = want.data()[i];
    const float diff = std::fabs(a - b);
    if (diff > atol + rtol * std::fabs(b)) {
      if (diff > worst) {
        worst = diff;
        worst_index = i;
      }
    }
  }
  if (worst_index >= 0) {
    throw std::runtime_error(label + ": max abs diff " + std::to_string(worst) + " at index " +
                             std::to_string(worst_index) + " (got " +
                             std::to_string(got.data()[worst_index]) + ", expected " +
                             std::to_string(want.data()[worst_index]) + ")");
  }
}

}  // namespace ct::test

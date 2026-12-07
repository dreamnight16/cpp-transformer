#pragma once

#include <cstdint>

namespace ct::detail {

void matmul_blocked_avx2(const float* pa, int64_t a_batch, int64_t a_row, int64_t a_col,
                         const float* pb, int64_t b_batch, int64_t b_row, int64_t b_col,
                         float* po, int64_t batch, int64_t m, int64_t n, int64_t k);

}  // namespace ct::detail

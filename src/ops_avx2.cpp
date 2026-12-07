#include "matmul_blocked.h"
#include "matmul_dispatch.h"

#if !defined(CT_MATMUL_AVX2)
#error "ops_avx2.cpp must be compiled with CT_MATMUL_AVX2"
#endif

#if !defined(_MSC_VER) && !defined(__AVX2__)
#error "ops_avx2.cpp must be compiled with AVX2 enabled"
#endif

namespace ct::detail {

void matmul_blocked_avx2(const float* pa, int64_t a_batch, int64_t a_row, int64_t a_col,
                         const float* pb, int64_t b_batch, int64_t b_row, int64_t b_col,
                         float* po, int64_t batch, int64_t m, int64_t n, int64_t k) {
  matmul_blocked<true>(pa, a_batch, a_row, a_col, pb, b_batch, b_row, b_col, po, batch, m, n, k);
}

}  // namespace ct::detail

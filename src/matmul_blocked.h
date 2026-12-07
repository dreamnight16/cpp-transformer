#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#if defined(CT_MATMUL_AVX2)
#include <immintrin.h>
#endif

namespace ct::detail {

// A 64-column output tile keeps one packed B tile and one output row
// cache-resident. Packing B makes the inner j loop contiguous even when B is
// transposed; A is read through its strides because each scalar is reused
// across the whole tile.
constexpr int64_t kMatmulNBlock = 64;
constexpr int64_t kMatmulKBlock = 128;

template <bool UseAvx2>
struct MatmulRow {
  static inline void run(float* out, const float* b_tile, float av, int64_t bn) {
    for (int64_t jj = 0; jj < bn; ++jj) out[jj] += av * b_tile[jj];
  }
};

#if defined(CT_MATMUL_AVX2)
template <>
struct MatmulRow<true> {
  static inline void run(float* out, const float* b_tile, float av, int64_t bn) {
    const __m256 avv = _mm256_set1_ps(av);
    int64_t jj = 0;
    for (; jj + 8 <= bn; jj += 8) {
      __m256 acc = _mm256_loadu_ps(out + jj);
      acc = _mm256_fmadd_ps(avv, _mm256_loadu_ps(b_tile + jj), acc);
      _mm256_storeu_ps(out + jj, acc);
    }
    for (; jj < bn; ++jj) out[jj] += av * b_tile[jj];
  }
};
#endif

// Both dispatch paths share this loop, so only the row inner loop differs.
template <bool UseAvx2>
inline void matmul_blocked(const float* pa, int64_t a_batch, int64_t a_row, int64_t a_col,
                           const float* pb, int64_t b_batch, int64_t b_row, int64_t b_col,
                           float* po, int64_t batch, int64_t m, int64_t n, int64_t k) {
  if (batch == 0 || m == 0 || n == 0) return;
  const int64_t n_blocks = (n + kMatmulNBlock - 1) / kMatmulNBlock;
  const int64_t tasks = batch * n_blocks;
#ifdef _OPENMP
  // Each task owns one batch and one disjoint column range of the output, so no
  // synchronization is needed and the summation order is unchanged.
#pragma omp parallel for schedule(static) if (tasks > 1)
#endif
  for (int64_t task = 0; task < tasks; ++task) {
    const int64_t bi = task / n_blocks;
    const int64_t j0 = (task % n_blocks) * kMatmulNBlock;
    const int64_t bn = std::min(kMatmulNBlock, n - j0);
    const float* pa_batch = pa + bi * a_batch;
    const float* pb_batch = pb + bi * b_batch;
    float* po_batch = po + bi * m * n;
    std::vector<float> packed(static_cast<size_t>(kMatmulKBlock * bn));
    for (int64_t p0 = 0; p0 < k; p0 += kMatmulKBlock) {
      const int64_t bk = std::min(kMatmulKBlock, k - p0);
      for (int64_t pp = 0; pp < bk; ++pp) {
        const float* b_values = pb_batch + (p0 + pp) * b_row + j0 * b_col;
        float* dest = packed.data() + pp * bn;
        for (int64_t jj = 0; jj < bn; ++jj) dest[jj] = b_values[jj * b_col];
      }
      for (int64_t i = 0; i < m; ++i) {
        const float* a_values = pa_batch + i * a_row;
        float* out_row = po_batch + i * n + j0;
        for (int64_t pp = 0; pp < bk; ++pp) {
          const float av = a_values[(p0 + pp) * a_col];
          const float* b_tile = packed.data() + pp * bn;
          MatmulRow<UseAvx2>::run(out_row, b_tile, av, bn);
        }
      }
    }
  }
}

}  // namespace ct::detail

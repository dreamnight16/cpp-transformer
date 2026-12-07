#include "ct/ops.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "matmul_blocked.h"

#if defined(CT_HAVE_BLAS)
#include <cblas.h>
#endif

#if defined(CT_HAVE_AVX2)
#include "matmul_dispatch.h"
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

namespace ct {
namespace {

int64_t flat_offset(const Tensor& t, int64_t flat) {
  int64_t rem = flat;
  int64_t off = 0;
  for (int64_t d = t.rank() - 1; d >= 0; --d) {
    const int64_t extent = t.dim(d);
    const int64_t idx = extent == 0 ? 0 : rem % extent;
    if (extent != 0) rem /= extent;
    off += idx * t.strides()[static_cast<size_t>(d)];
  }
  return off;
}

void require_contiguous(const Tensor& t, const char* op) {
  if (!t.is_contiguous()) throw std::invalid_argument(std::string(op) + ": tensor must be contiguous");
}

std::vector<int64_t> broadcast_shape(const Tensor& a, const Tensor& b) {
  const int64_t rank = std::max(a.rank(), b.rank());
  const int64_t a_lead = rank - a.rank();
  const int64_t b_lead = rank - b.rank();
  std::vector<int64_t> shape(static_cast<size_t>(rank), 1);
  for (int64_t i = 0; i < rank; ++i) {
    const int64_t da = i < a_lead ? 1 : a.dim(i - a_lead);
    const int64_t db = i < b_lead ? 1 : b.dim(i - b_lead);
    if (da != db && da != 1 && db != 1) {
      throw std::invalid_argument("add: shapes are not broadcast-compatible");
    }
    shape[static_cast<size_t>(i)] = std::max(da, db);
  }
  return shape;
}

#if defined(CT_HAVE_AVX2)
// FMA is part of the AVX2 requirement because the row kernel uses fused
// multiply-add. The OSXSAVE/XCR0 checks ensure the OS preserves YMM state.
bool cpu_supports_avx2_fma() {
#if defined(_MSC_VER)
  int info[4];
  __cpuid(info, 0);
  if (info[0] < 7) return false;
  __cpuid(info, 1);
  const bool osxsave = (info[2] & (1 << 27)) != 0;
  const bool avx = (info[2] & (1 << 28)) != 0;
  const bool fma = (info[2] & (1 << 12)) != 0;
  if (!osxsave || !avx || !fma) return false;
  const unsigned long long xcr0 = _xgetbv(0);
  if ((xcr0 & 0x6) != 0x6) return false;
  __cpuidex(info, 7, 0);
  return (info[1] & (1 << 5)) != 0;
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#if defined(__GNUC__) && !defined(__clang__)
  __builtin_cpu_init();
#endif
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  return false;
#endif
}
#endif

#if defined(CT_HAVE_BLAS)
bool fits_blas_dim(int64_t dim) {
  return dim > 0 && dim <= static_cast<int64_t>(std::numeric_limits<blasint>::max());
}

// cblas_sgemm accepts row-major matrices with a single leading dimension. The
// checks below reject transposed, offset, and otherwise strided operands; those
// keep the AVX2/scalar blocked path. Avoid relying on is_contiguous() alone:
// singleton dimensions can be "contiguous" with a non-row-major batch stride.
bool blas_layout_2d(const Tensor& a, const Tensor& b) {
  if (a.rank() != 2 || b.rank() != 2) return false;
  if (a.offset() != 0 || b.offset() != 0) return false;
  const int64_t m = a.dim(0);
  const int64_t k = a.dim(1);
  const int64_t n = b.dim(1);
  if (b.dim(0) != k) return false;
  if (!fits_blas_dim(m) || !fits_blas_dim(n) || !fits_blas_dim(k)) return false;
  return a.strides()[0] == k && a.strides()[1] == 1 &&
         b.strides()[0] == n && b.strides()[1] == 1;
}

bool blas_layout_3d(const Tensor& a, const Tensor& b) {
  if (a.rank() != 3 || b.rank() != 3) return false;
  if (a.offset() != 0 || b.offset() != 0) return false;
  const int64_t batch = a.dim(0);
  const int64_t m = a.dim(1);
  const int64_t k = a.dim(2);
  const int64_t n = b.dim(2);
  if (batch <= 0 || b.dim(0) != batch || b.dim(1) != k) return false;
  if (!fits_blas_dim(m) || !fits_blas_dim(n) || !fits_blas_dim(k)) return false;
  return a.strides()[0] == m * k && a.strides()[1] == k && a.strides()[2] == 1 &&
         b.strides()[0] == k * n && b.strides()[1] == n && b.strides()[2] == 1;
}

void run_blas_2d(const Tensor& a, const Tensor& b, Tensor& out) {
  const int64_t m = a.dim(0);
  const int64_t k = a.dim(1);
  const int64_t n = b.dim(1);
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
              static_cast<blasint>(m), static_cast<blasint>(n), static_cast<blasint>(k),
              1.0f, a.data(), static_cast<blasint>(k),
              b.data(), static_cast<blasint>(n), 0.0f,
              out.data(), static_cast<blasint>(n));
}

void run_blas_3d(const Tensor& a, const Tensor& b, Tensor& out) {
  const int64_t batch = a.dim(0);
  const int64_t m = a.dim(1);
  const int64_t k = a.dim(2);
  const int64_t n = b.dim(2);
  for (int64_t bi = 0; bi < batch; ++bi) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                static_cast<blasint>(m), static_cast<blasint>(n), static_cast<blasint>(k),
                1.0f, a.data() + bi * m * k, static_cast<blasint>(k),
                b.data() + bi * k * n, static_cast<blasint>(n), 0.0f,
                out.data() + bi * m * n, static_cast<blasint>(n));
  }
}
#endif

bool env_disables_avx2() {
  const char* raw = std::getenv("CT_DISABLE_AVX2");
  if (raw == nullptr) return false;
  std::string value;
  for (const char* p = raw; *p != '\0'; ++p) {
    const unsigned char ch = static_cast<unsigned char>(*p);
    if (!std::isspace(ch)) value.push_back(static_cast<char>(std::tolower(ch)));
  }
  if (value.empty()) return false;
  if (value == "1" || value == "true" || value == "yes" || value == "on") return true;
  if (value == "0" || value == "false" || value == "no" || value == "off") return false;
  std::fprintf(stderr, "ct: ignoring invalid CT_DISABLE_AVX2=%s\n", raw);
  return false;
}

enum class MatmulKernel { Scalar, Avx2 };

MatmulKernel select_matmul_kernel() {
  static const MatmulKernel selected = [] {
    if (!env_disables_avx2() && matmul_avx2_supported()) return MatmulKernel::Avx2;
    return MatmulKernel::Scalar;
  }();
  return selected;
}

void run_matmul(const float* pa, int64_t a_batch, int64_t a_row, int64_t a_col,
                const float* pb, int64_t b_batch, int64_t b_row, int64_t b_col,
                float* po, int64_t batch, int64_t m, int64_t n, int64_t k) {
#if defined(CT_HAVE_AVX2)
  if (select_matmul_kernel() == MatmulKernel::Avx2) {
    detail::matmul_blocked_avx2(pa, a_batch, a_row, a_col, pb, b_batch, b_row, b_col,
                                po, batch, m, n, k);
    return;
  }
#endif
  detail::matmul_blocked<false>(pa, a_batch, a_row, a_col, pb, b_batch, b_row, b_col,
                                po, batch, m, n, k);
}

}  // namespace

Tensor matmul(const Tensor& a, const Tensor& b) {
  if (a.rank() == 2 && b.rank() == 2) {
    const int64_t m = a.dim(0);
    const int64_t k = a.dim(1);
    const int64_t k2 = b.dim(0);
    const int64_t n = b.dim(1);
    if (k != k2) throw std::invalid_argument("matmul: inner dimensions do not match");
    Tensor out = Tensor::zeros({m, n});
    if (m == 0 || n == 0) return out;
#if defined(CT_HAVE_BLAS)
    if (blas_layout_2d(a, b)) {
      run_blas_2d(a, b, out);
      return out;
    }
#endif
    const int64_t a0 = a.strides()[0];
    const int64_t a1 = a.strides()[1];
    const int64_t b0 = b.strides()[0];
    const int64_t b1 = b.strides()[1];
    run_matmul(a.data(), 0, a0, a1, b.data(), 0, b0, b1, out.data(), 1, m, n, k);
    return out;
  }
  if (a.rank() == 3 && b.rank() == 3) {
    const int64_t batch = a.dim(0);
    const int64_t m = a.dim(1);
    const int64_t k = a.dim(2);
    if (b.dim(0) != batch || b.dim(1) != k) {
      throw std::invalid_argument("matmul: batched shapes do not match");
    }
    const int64_t n = b.dim(2);
    Tensor out = Tensor::zeros({batch, m, n});
    if (batch == 0 || m == 0 || n == 0) return out;
#if defined(CT_HAVE_BLAS)
    if (blas_layout_3d(a, b)) {
      run_blas_3d(a, b, out);
      return out;
    }
#endif
    const int64_t a0 = a.strides()[0], a1 = a.strides()[1], a2 = a.strides()[2];
    const int64_t b0 = b.strides()[0], b1 = b.strides()[1], b2 = b.strides()[2];
    run_matmul(a.data(), a0, a1, a2, b.data(), b0, b1, b2, out.data(), batch, m, n, k);
    return out;
  }
  throw std::invalid_argument("matmul: expected two 2D tensors or two 3D tensors");
}

Tensor add(const Tensor& a, const Tensor& b) {
  if (a.shape() == b.shape()) {
    Tensor out = Tensor::zeros(a.shape());
    const int64_t total = a.size();
    for (int64_t i = 0; i < total; ++i) {
      out.data()[i] = a.data()[flat_offset(a, i)] + b.data()[flat_offset(b, i)];
    }
    return out;
  }
  const std::vector<int64_t> shape = broadcast_shape(a, b);
  const Tensor aa = a.broadcast_to(shape);
  const Tensor bb = b.broadcast_to(shape);
  Tensor out = Tensor::zeros(shape);
  for (int64_t i = 0; i < out.size(); ++i) out.data()[i] = aa.data()[i] + bb.data()[i];
  return out;
}

Tensor gelu(const Tensor& x) {
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  Tensor out = Tensor::zeros(x.shape());
  const int64_t total = x.size();
  for (int64_t i = 0; i < total; ++i) {
    const float v = x.data()[flat_offset(x, i)];
    out.data()[i] = 0.5f * v * (1.0f + std::erf(v * kInvSqrt2));
  }
  return out;
}

Tensor softmax(const Tensor& x, int64_t axis) {
  if (axis < 0) axis += x.rank();
  if (axis < 0 || axis >= x.rank()) throw std::out_of_range("softmax: axis out of range");
  const int64_t n = x.dim(axis);
  if (n == 0) throw std::invalid_argument("softmax: axis has zero length");

  int64_t outer = 1;
  for (int64_t d = 0; d < axis; ++d) outer *= x.dim(d);
  int64_t inner = 1;
  for (int64_t d = axis + 1; d < x.rank(); ++d) inner *= x.dim(d);

  Tensor out = Tensor::zeros(x.shape());
  std::vector<int64_t> index(static_cast<size_t>(x.rank()), 0);
  const float* px = x.data();
  float* po = out.data();
  for (int64_t o = 0; o < outer; ++o) {
    int64_t rem = o;
    for (int64_t d = axis - 1; d >= 0; --d) {
      index[static_cast<size_t>(d)] = rem % x.dim(d);
      rem /= x.dim(d);
    }
    for (int64_t in = 0; in < inner; ++in) {
      rem = in;
      for (int64_t d = x.rank() - 1; d > axis; --d) {
        index[static_cast<size_t>(d)] = rem % x.dim(d);
        rem /= x.dim(d);
      }
      int64_t base = 0;
      for (int64_t d = 0; d < x.rank(); ++d) {
        if (d != axis) base += index[static_cast<size_t>(d)] * x.strides()[static_cast<size_t>(d)];
      }
      const float* row = px + base;
      const int64_t stride = x.strides()[static_cast<size_t>(axis)];
      float max_value = -std::numeric_limits<float>::infinity();
      for (int64_t j = 0; j < n; ++j) max_value = std::max(max_value, row[j * stride]);
      float sum = 0.0f;
      for (int64_t j = 0; j < n; ++j) sum += std::exp(row[j * stride] - max_value);
      // The output is contiguous, so the group's first element is addressed
      // through the output strides; a group is not a contiguous run unless the
      // softmax axis is the last one.
      int64_t out_base = 0;
      for (int64_t d = 0; d < x.rank(); ++d) {
        if (d != axis) out_base += index[static_cast<size_t>(d)] * out.strides()[static_cast<size_t>(d)];
      }
      float* out_row = po + out_base;
      const int64_t out_stride = out.strides()[static_cast<size_t>(axis)];
      for (int64_t j = 0; j < n; ++j) {
        out_row[j * out_stride] = std::exp(row[j * stride] - max_value) / sum;
      }
    }
  }
  return out;
}

Tensor layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps) {
  if (x.rank() < 2) throw std::invalid_argument("layer_norm: x must have rank >= 2");
  require_contiguous(weight, "layer_norm");
  require_contiguous(bias, "layer_norm");
  const int64_t d = x.dim(x.rank() - 1);
  if (weight.size() != d || bias.size() != d) {
    throw std::invalid_argument("layer_norm: weight and bias must match the last dimension");
  }
  const int64_t rows = d == 0 ? 0 : x.size() / d;
  Tensor out = Tensor::zeros(x.shape());
  const float* px = x.data();
  const float* pw = weight.data();
  const float* pb = bias.data();
  float* po = out.data();
  const int64_t last_stride = x.strides().back();
  std::vector<int64_t> index(static_cast<size_t>(x.rank()), 0);
  for (int64_t r = 0; r < rows; ++r) {
    int64_t rem = r;
    for (int64_t axis = x.rank() - 2; axis >= 0; --axis) {
      index[static_cast<size_t>(axis)] = rem % x.dim(axis);
      rem /= x.dim(axis);
    }
    int64_t base = 0;
    for (int64_t axis = 0; axis < x.rank() - 1; ++axis) {
      base += index[static_cast<size_t>(axis)] * x.strides()[static_cast<size_t>(axis)];
    }
    const float* row = px + base;
    // Accumulate in double: a row of finite float values near FLT_MAX overflows
    // a float sum to infinity, which would turn the normalized output into NaN.
    double mean = 0.0;
    for (int64_t i = 0; i < d; ++i) mean += static_cast<double>(row[i * last_stride]);
    mean /= static_cast<double>(d);
    double variance = 0.0;
    for (int64_t i = 0; i < d; ++i) {
      const double diff = static_cast<double>(row[i * last_stride]) - mean;
      variance += diff * diff;
    }
    variance /= static_cast<double>(d);
    const double inv_std = 1.0 / std::sqrt(variance + static_cast<double>(eps));
    float* out_row = po + r * d;
    for (int64_t i = 0; i < d; ++i) {
      const double normalized = (static_cast<double>(row[i * last_stride]) - mean) * inv_std;
      out_row[i] = static_cast<float>(normalized * static_cast<double>(pw[i]) +
                                      static_cast<double>(pb[i]));
    }
  }
  return out;
}

Tensor linear(const Tensor& x, const Tensor& weight, const Tensor& bias) {
  if (x.rank() < 2) throw std::invalid_argument("linear: x must have rank >= 2");
  if (weight.rank() != 2) throw std::invalid_argument("linear: weight must be 2D");
  require_contiguous(weight, "linear");
  require_contiguous(bias, "linear");
  const int64_t in_features = x.dim(x.rank() - 1);
  const int64_t out_features = weight.dim(0);
  if (weight.dim(1) != in_features) throw std::invalid_argument("linear: weight shape does not match input");
  if (bias.size() != out_features) throw std::invalid_argument("linear: bias shape does not match output");
  const int64_t rows = in_features == 0 ? 0 : x.size() / in_features;
  std::vector<int64_t> out_shape = x.shape();
  if (out_shape.empty()) throw std::logic_error("linear: empty shape");
  out_shape.back() = out_features;
  Tensor out = Tensor::zeros(out_shape);
  const float* px = x.data();
  const float* pw = weight.data();
  const float* pb = bias.data();
  float* po = out.data();
  const int64_t last_stride = x.strides().back();
  std::vector<int64_t> index(static_cast<size_t>(x.rank()), 0);
  for (int64_t r = 0; r < rows; ++r) {
    int64_t rem = r;
    for (int64_t axis = x.rank() - 2; axis >= 0; --axis) {
      index[static_cast<size_t>(axis)] = rem % x.dim(axis);
      rem /= x.dim(axis);
    }
    int64_t base = 0;
    for (int64_t axis = 0; axis < x.rank() - 1; ++axis) {
      base += index[static_cast<size_t>(axis)] * x.strides()[static_cast<size_t>(axis)];
    }
    for (int64_t o = 0; o < out_features; ++o) {
      float acc = pb[o];
      for (int64_t i = 0; i < in_features; ++i) acc += px[base + i * last_stride] * pw[o * in_features + i];
      po[r * out_features + o] = acc;
    }
  }
  return out;
}

float cross_entropy(const Tensor& logits, const std::vector<int64_t>& targets) {
  if (logits.rank() != 2) throw std::invalid_argument("cross_entropy: logits must be 2D");
  const int64_t rows = logits.dim(0);
  const int64_t classes = logits.dim(1);
  if (static_cast<int64_t>(targets.size()) != rows) {
    throw std::invalid_argument("cross_entropy: one target per row is required");
  }
  const float* p = logits.data();
  const int64_t stride0 = logits.strides()[0];
  const int64_t stride1 = logits.strides()[1];
  double total = 0.0;
  for (int64_t r = 0; r < rows; ++r) {
    const int64_t target = targets[static_cast<size_t>(r)];
    if (target < 0 || target >= classes) throw std::out_of_range("cross_entropy: target out of range");
    float max_value = -std::numeric_limits<float>::infinity();
    for (int64_t c = 0; c < classes; ++c) max_value = std::max(max_value, p[r * stride0 + c * stride1]);
    float sum = 0.0f;
    for (int64_t c = 0; c < classes; ++c) sum += std::exp(p[r * stride0 + c * stride1] - max_value);
    const float log_sum_exp = max_value + std::log(sum);
    total += static_cast<double>(log_sum_exp - p[r * stride0 + target * stride1]);
  }
  return static_cast<float>(total / static_cast<double>(rows));
}

bool matmul_blas_supported() {
#if defined(CT_HAVE_BLAS)
  return true;
#else
  return false;
#endif
}

bool matmul_blas_eligible(const Tensor& a, const Tensor& b) {
#if defined(CT_HAVE_BLAS)
  return blas_layout_2d(a, b) || blas_layout_3d(a, b);
#else
  (void)a;
  (void)b;
  return false;
#endif
}

bool matmul_avx2_supported() {
#if defined(CT_HAVE_AVX2)
  static const bool supported = cpu_supports_avx2_fma();
  return supported;
#else
  return false;
#endif
}

const char* matmul_kernel_name() {
  return select_matmul_kernel() == MatmulKernel::Avx2 ? "avx2" : "scalar";
}

}  // namespace ct

#include "test_main.h"

#include "ct/model.h"
#include "ct/ops.h"
#include "ct/tensor.h"
#include "ct/tensor_file.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using ct::Tensor;

namespace {

// Deterministic xorshift32 so a failing case is reproducible from its seed.
struct Rng {
  explicit Rng(uint32_t seed) : state(seed == 0 ? 1u : seed) {}

  uint32_t next() {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
  }

  int64_t range(int64_t lo, int64_t hi) {
    return lo + static_cast<int64_t>(next() % static_cast<uint32_t>(hi - lo + 1));
  }

  float uniform(float lo, float hi) {
    const float unit = static_cast<float>(next() >> 8) / 16777216.0f;
    return lo + (hi - lo) * unit;
  }

  uint32_t state;
};

std::string shape_string(const std::vector<int64_t>& shape) {
  std::ostringstream out;
  out << "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) out << ",";
    out << shape[i];
  }
  out << "]";
  return out.str();
}

int64_t product(const std::vector<int64_t>& shape) {
  int64_t total = 1;
  for (const int64_t dim : shape) total *= dim;
  return total;
}

std::vector<int64_t> unravel(int64_t flat, const std::vector<int64_t>& shape) {
  std::vector<int64_t> index(shape.size(), 0);
  for (int64_t d = static_cast<int64_t>(shape.size()) - 1; d >= 0; --d) {
    index[static_cast<size_t>(d)] = flat % shape[static_cast<size_t>(d)];
    flat /= shape[static_cast<size_t>(d)];
  }
  return index;
}

std::vector<float> random_values(Rng& rng, int64_t count, float lo, float hi) {
  std::vector<float> values(static_cast<size_t>(count));
  for (float& value : values) value = rng.uniform(lo, hi);
  return values;
}

// Builds a writable view whose elements start at (1, 1, ...) inside a larger
// parent. The extra row/column gives the view a non-zero storage offset and
// parent strides that usually differ from its own contiguous layout; singleton
// dimensions can still satisfy is_contiguous.
Tensor offset_view(const std::vector<int64_t>& shape, const std::vector<float>& values) {
  if (static_cast<int64_t>(values.size()) != product(shape)) {
    throw std::logic_error("offset_view: value count does not match shape");
  }
  std::vector<int64_t> parent_shape = shape;
  for (int64_t& dim : parent_shape) dim += 2;
  Tensor parent = Tensor::zeros(parent_shape);
  for (int64_t flat = 0; flat < static_cast<int64_t>(values.size()); ++flat) {
    std::vector<int64_t> index = unravel(flat, shape);
    for (int64_t& coordinate : index) coordinate += 1;
    parent.at(index) = values[static_cast<size_t>(flat)];
  }
  Tensor view = parent;
  for (int64_t axis = 0; axis < static_cast<int64_t>(shape.size()); ++axis) {
    view = view.slice(axis, 1, shape[static_cast<size_t>(axis)] + 1);
  }
  return view;
}

std::vector<int64_t> map_index(const std::vector<int64_t>& out_index, const Tensor& source,
                               int64_t out_rank) {
  const int64_t lead = out_rank - source.rank();
  std::vector<int64_t> index(static_cast<size_t>(source.rank()), 0);
  for (int64_t d = 0; d < source.rank(); ++d) {
    index[static_cast<size_t>(d)] =
        source.dim(d) == 1 ? 0 : out_index[static_cast<size_t>(lead + d)];
  }
  return index;
}

Tensor naive_matmul_2d(const Tensor& a, const Tensor& b) {
  Tensor out = Tensor::zeros({a.dim(0), b.dim(1)});
  for (int64_t i = 0; i < a.dim(0); ++i) {
    for (int64_t j = 0; j < b.dim(1); ++j) {
      double acc = 0.0;
      for (int64_t p = 0; p < a.dim(1); ++p) {
        acc += static_cast<double>(a.at({i, p})) * static_cast<double>(b.at({p, j}));
      }
      out.at({i, j}) = static_cast<float>(acc);
    }
  }
  return out;
}

Tensor naive_matmul_3d(const Tensor& a, const Tensor& b) {
  Tensor out = Tensor::zeros({a.dim(0), a.dim(1), b.dim(2)});
  for (int64_t batch = 0; batch < a.dim(0); ++batch) {
    for (int64_t i = 0; i < a.dim(1); ++i) {
      for (int64_t j = 0; j < b.dim(2); ++j) {
        double acc = 0.0;
        for (int64_t p = 0; p < a.dim(2); ++p) {
          acc += static_cast<double>(a.at({batch, i, p})) *
                 static_cast<double>(b.at({batch, p, j}));
        }
        out.at({batch, i, j}) = static_cast<float>(acc);
      }
    }
  }
  return out;
}

Tensor naive_broadcast_to(const Tensor& source, const std::vector<int64_t>& shape) {
  Tensor out = Tensor::zeros(shape);
  const int64_t rank = static_cast<int64_t>(shape.size());
  for (int64_t flat = 0; flat < product(shape); ++flat) {
    const std::vector<int64_t> index = unravel(flat, shape);
    out.data()[flat] = source.at(map_index(index, source, rank));
  }
  return out;
}

Tensor naive_add_broadcast(const Tensor& a, const Tensor& b, const std::vector<int64_t>& shape) {
  Tensor out = Tensor::zeros(shape);
  const int64_t rank = static_cast<int64_t>(shape.size());
  for (int64_t flat = 0; flat < product(shape); ++flat) {
    const std::vector<int64_t> index = unravel(flat, shape);
    out.data()[flat] = a.at(map_index(index, a, rank)) + b.at(map_index(index, b, rank));
  }
  return out;
}

Tensor naive_softmax(const Tensor& x, int64_t axis) {
  if (axis < 0) axis += x.rank();
  Tensor out = Tensor::zeros(x.shape());
  std::vector<int64_t> group_shape;
  for (int64_t d = 0; d < x.rank(); ++d) {
    if (d != axis) group_shape.push_back(x.dim(d));
  }
  const int64_t n = x.dim(axis);
  for (int64_t group = 0; group < product(group_shape); ++group) {
    const std::vector<int64_t> group_index = unravel(group, group_shape);
    std::vector<int64_t> index(static_cast<size_t>(x.rank()), 0);
    size_t cursor = 0;
    for (int64_t d = 0; d < x.rank(); ++d) {
      if (d != axis) index[static_cast<size_t>(d)] = group_index[cursor++];
    }
    double max_value = -std::numeric_limits<double>::infinity();
    for (int64_t i = 0; i < n; ++i) {
      index[static_cast<size_t>(axis)] = i;
      max_value = std::max(max_value, static_cast<double>(x.at(index)));
    }
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      index[static_cast<size_t>(axis)] = i;
      sum += std::exp(static_cast<double>(x.at(index)) - max_value);
    }
    for (int64_t i = 0; i < n; ++i) {
      index[static_cast<size_t>(axis)] = i;
      out.at(index) = static_cast<float>(
          std::exp(static_cast<double>(x.at(index)) - max_value) / sum);
    }
  }
  return out;
}

Tensor naive_layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps) {
  const int64_t d = x.dim(x.rank() - 1);
  Tensor out = Tensor::zeros(x.shape());
  std::vector<int64_t> row_shape(x.shape().begin(), x.shape().end() - 1);
  for (int64_t r = 0; r < product(row_shape); ++r) {
    const std::vector<int64_t> row_index = unravel(r, row_shape);
    std::vector<int64_t> index(static_cast<size_t>(x.rank()), 0);
    for (size_t axis = 0; axis < row_index.size(); ++axis) {
      index[axis] = row_index[axis];
    }
    double mean = 0.0;
    for (int64_t i = 0; i < d; ++i) {
      index[static_cast<size_t>(x.rank() - 1)] = i;
      mean += static_cast<double>(x.at(index));
    }
    mean /= static_cast<double>(d);
    double variance = 0.0;
    for (int64_t i = 0; i < d; ++i) {
      index[static_cast<size_t>(x.rank() - 1)] = i;
      const double diff = static_cast<double>(x.at(index)) - mean;
      variance += diff * diff;
    }
    variance /= static_cast<double>(d);
    const double inv_std = 1.0 / std::sqrt(variance + static_cast<double>(eps));
    for (int64_t i = 0; i < d; ++i) {
      index[static_cast<size_t>(x.rank() - 1)] = i;
      out.at(index) = static_cast<float>((static_cast<double>(x.at(index)) - mean) * inv_std *
                                             static_cast<double>(weight.at({i})) +
                                         static_cast<double>(bias.at({i})));
    }
  }
  return out;
}

bool all_finite(const Tensor& t) {
  for (int64_t i = 0; i < t.size(); ++i) {
    if (!std::isfinite(t.data()[i])) return false;
  }
  return true;
}

bool has_nan(const Tensor& t) {
  for (int64_t i = 0; i < t.size(); ++i) {
    if (std::isnan(t.data()[i])) return true;
  }
  return false;
}

void require_all_finite(const Tensor& t, const std::string& label) {
  for (int64_t i = 0; i < t.size(); ++i) {
    if (!std::isfinite(t.data()[i])) {
      throw std::runtime_error(label + ": non-finite output at index " + std::to_string(i) + " (" +
                               std::to_string(t.data()[i]) + ")");
    }
  }
}

std::vector<int64_t> parse_tokens(const std::string& text) {
  std::istringstream stream(text);
  std::vector<int64_t> tokens;
  int64_t value = 0;
  while (stream >> value) tokens.push_back(value);
  return tokens;
}

}  // namespace

CT_TEST(random_matmul_2d_views_match_naive_reference) {
  Rng rng(0x5eed1234u);
  for (int64_t case_index = 0; case_index < 12; ++case_index) {
    const int64_t m = rng.range(1, 5);
    const int64_t k = rng.range(1, 5);
    const int64_t n = rng.range(1, 5);
    Tensor a = offset_view({m, k}, random_values(rng, m * k, -1.5f, 1.5f));
    if (case_index % 4 == 2) {
      a = offset_view({k, m}, random_values(rng, m * k, -1.5f, 1.5f)).transpose(0, 1);
    }
    Tensor b = offset_view({k, n}, random_values(rng, k * n, -1.5f, 1.5f));
    if (case_index % 5 == 3) {
      b = offset_view({n, k}, random_values(rng, k * n, -1.5f, 1.5f)).transpose(0, 1);
    }
    CHECK(a.is_view());
    CHECK(b.is_view());
    CHECK(a.offset() > 0);
    CHECK(b.offset() > 0);
    if (m > 1 && k > 1) CHECK(!a.is_contiguous());
    if (k > 1 && n > 1) CHECK(!b.is_contiguous());
    const Tensor got = ct::matmul(a, b);
    const Tensor want = naive_matmul_2d(a, b);
    ct::test::check_tensor_near(got, want, 3e-5f, 3e-5f,
                                "matmul 2d case=" + std::to_string(case_index) +
                                    " shape=" + shape_string({m, k}) + "x" + shape_string({k, n}));
  }
}

CT_TEST(random_matmul_batched_views_match_naive_reference) {
  Rng rng(0x0badf00du);
  for (int64_t case_index = 0; case_index < 6; ++case_index) {
    const int64_t batch = rng.range(1, 3);
    const int64_t m = rng.range(1, 4);
    const int64_t k = rng.range(1, 4);
    const int64_t n = rng.range(1, 4);
    Tensor a = offset_view({batch, m, k}, random_values(rng, batch * m * k, -1.5f, 1.5f));
    Tensor b = offset_view({batch, k, n}, random_values(rng, batch * k * n, -1.5f, 1.5f));
    if (case_index % 3 == 1) {
      b = offset_view({batch, n, k}, random_values(rng, batch * k * n, -1.5f, 1.5f))
              .transpose(1, 2);
    }
    CHECK(a.is_view());
    CHECK(b.is_view());
    CHECK(a.offset() > 0);
    CHECK(b.offset() > 0);
    if (m > 1 && k > 1) CHECK(!a.is_contiguous());
    if (k > 1 && n > 1) CHECK(!b.is_contiguous());
    const Tensor got = ct::matmul(a, b);
    const Tensor want = naive_matmul_3d(a, b);
    ct::test::check_tensor_near(got, want, 4e-5f, 4e-5f,
                                "matmul 3d case=" + std::to_string(case_index) +
                                    " shape=" + shape_string({batch, m, k}) + "x" +
                                    shape_string({batch, k, n}));
  }
}

CT_TEST(blocked_matmul_2d_offset_views_match_naive_reference) {
  Rng rng(0x6b10c0deu);
  const int64_t m = 65;
  const int64_t k = 130;
  const int64_t n = 129;
  Tensor a = offset_view({m, k}, random_values(rng, m * k, -1.5f, 1.5f));
  Tensor b = offset_view({n, k}, random_values(rng, n * k, -1.5f, 1.5f)).transpose(0, 1);
  CHECK(!a.is_contiguous());
  CHECK(!b.is_contiguous());
  const Tensor got = ct::matmul(a, b);
  const Tensor want = naive_matmul_2d(a, b);
  CHECK(got.shape() == want.shape());
  CHECK(got.is_contiguous());
  ct::test::check_tensor_near(got, want, 1e-4f, 1e-4f,
                              "blocked matmul 2d shape=" + shape_string({m, k}) + "x" +
                                  shape_string({k, n}));
}

CT_TEST(blocked_matmul_3d_offset_views_match_naive_reference) {
  Rng rng(0x3d0b10c0u);
  const int64_t batch = 2;
  const int64_t m = 65;
  const int64_t k = 130;
  const int64_t n = 129;
  Tensor a = offset_view({batch, m, k}, random_values(rng, batch * m * k, -1.5f, 1.5f));
  Tensor b = offset_view({batch, n, k}, random_values(rng, batch * k * n, -1.5f, 1.5f)).transpose(1, 2);
  CHECK(!a.is_contiguous());
  CHECK(!b.is_contiguous());
  const Tensor got = ct::matmul(a, b);
  const Tensor want = naive_matmul_3d(a, b);
  CHECK(got.shape() == want.shape());
  CHECK(got.is_contiguous());
  ct::test::check_tensor_near(got, want, 1e-4f, 1e-4f,
                              "blocked matmul 3d shape=" + shape_string({batch, m, k}) + "x" +
                                  shape_string({batch, k, n}));
}

CT_TEST(matmul_block_boundaries_match_naive_reference) {
  Rng rng(0x51ceb10cu);
  const int64_t shapes[][3] = {{1, 1, 1},  {2, 3, 1},   {3, 1, 2},   {63, 64, 65},
                               {64, 128, 64}, {65, 129, 129}, {3, 260, 2}};
  for (const auto& shape : shapes) {
    const int64_t m = shape[0];
    const int64_t k = shape[1];
    const int64_t n = shape[2];
    Tensor a = offset_view({m, k}, random_values(rng, m * k, -1.5f, 1.5f));
    Tensor b = offset_view({k, n}, random_values(rng, k * n, -1.5f, 1.5f));
    const Tensor got = ct::matmul(a, b);
    const Tensor want = naive_matmul_2d(a, b);
    CHECK(got.shape() == want.shape());
    CHECK(got.is_contiguous());
    ct::test::check_tensor_near(got, want, 1e-4f, 1e-4f,
                                "matmul boundary shape=" + shape_string({m, k}) + "x" +
                                    shape_string({k, n}));
  }
}

CT_TEST(blas_contiguous_2d_3d_match_naive_reference) {
  if (!ct::matmul_blas_supported()) return;
  Rng rng(0xb1a5c0deu);
  for (int64_t case_index = 0; case_index < 6; ++case_index) {
    const int64_t m = rng.range(1, 17);
    const int64_t k = rng.range(1, 17);
    const int64_t n = rng.range(1, 17);
    Tensor a = Tensor::from_data({m, k}, random_values(rng, m * k, -1.5f, 1.5f));
    Tensor b = Tensor::from_data({k, n}, random_values(rng, k * n, -1.5f, 1.5f));
    CHECK(ct::matmul_blas_eligible(a, b));
    const Tensor got = ct::matmul(a, b);
    const Tensor want = naive_matmul_2d(a, b);
    double max_abs = 0.0;
    double max_rel = 0.0;
    for (int64_t i = 0; i < got.size(); ++i) {
      const double diff = std::fabs(static_cast<double>(got.data()[i]) - want.data()[i]);
      max_abs = std::max(max_abs, diff);
      max_rel = std::max(max_rel, diff / std::max(1e-9, std::fabs(static_cast<double>(want.data()[i]))));
    }
    std::printf("[INFO] BLAS 2D case=%lld shape=[%lld,%lld]x[%lld,%lld] max_abs=%g max_rel=%g\n",
                static_cast<long long>(case_index), static_cast<long long>(m),
                static_cast<long long>(k), static_cast<long long>(k),
                static_cast<long long>(n), max_abs, max_rel);
    ct::test::check_tensor_near(got, want, 1e-4f, 1e-4f,
                                "BLAS 2d case=" + std::to_string(case_index) + " shape=" +
                                    shape_string({m, k}) + "x" + shape_string({k, n}));
  }
  for (int64_t case_index = 0; case_index < 3; ++case_index) {
    const int64_t batch = rng.range(1, 4);
    const int64_t m = rng.range(1, 9);
    const int64_t k = rng.range(1, 9);
    const int64_t n = rng.range(1, 9);
    Tensor a = Tensor::from_data({batch, m, k}, random_values(rng, batch * m * k, -1.5f, 1.5f));
    Tensor b = Tensor::from_data({batch, k, n}, random_values(rng, batch * k * n, -1.5f, 1.5f));
    CHECK(ct::matmul_blas_eligible(a, b));
    const Tensor got = ct::matmul(a, b);
    const Tensor want = naive_matmul_3d(a, b);
    double max_abs = 0.0;
    double max_rel = 0.0;
    for (int64_t i = 0; i < got.size(); ++i) {
      const double diff = std::fabs(static_cast<double>(got.data()[i]) - want.data()[i]);
      max_abs = std::max(max_abs, diff);
      max_rel = std::max(max_rel, diff / std::max(1e-9, std::fabs(static_cast<double>(want.data()[i]))));
    }
    std::printf("[INFO] BLAS 3D case=%lld shape=[%lld,%lld,%lld] max_abs=%g max_rel=%g\n",
                static_cast<long long>(case_index), static_cast<long long>(batch),
                static_cast<long long>(m), static_cast<long long>(k), max_abs, max_rel);
    ct::test::check_tensor_near(got, want, 1e-4f, 1e-4f,
                                "BLAS 3d case=" + std::to_string(case_index) + " shape=" +
                                    shape_string({batch, m, k}) + "x" +
                                    shape_string({batch, k, n}));
  }
}

CT_TEST(blas_contiguous_extreme_values_keep_contract) {
  if (!ct::matmul_blas_supported()) return;
  Tensor a = Tensor::from_data({2, 2}, {std::numeric_limits<float>::max(), 0.0f, 0.0f,
                                        std::numeric_limits<float>::max()});
  Tensor b = Tensor::from_data({2, 2}, {2.0f, 0.0f, 0.0f, 2.0f});
  CHECK(ct::matmul_blas_eligible(a, b));
  const Tensor got = ct::matmul(a, b);
  CHECK(!all_finite(got));
}

CT_TEST(random_broadcast_and_add_views_match_naive_reference) {
  Rng rng(0x13579bdfu);
  for (int64_t case_index = 0; case_index < 10; ++case_index) {
    const int64_t rank = 3 + case_index % 2;
    std::vector<int64_t> target_shape;
    for (int64_t d = 0; d < rank; ++d) target_shape.push_back(rng.range(2, 4));
    const int64_t source_rank = rank - (case_index % 2);
    std::vector<int64_t> source_shape(static_cast<size_t>(source_rank), 1);
    for (int64_t d = 0; d < source_rank; ++d) {
      const int64_t target_axis = rank - source_rank + d;
      source_shape[static_cast<size_t>(d)] =
          (d == 0 || rng.range(0, 1) == 0) ? 1 : target_shape[static_cast<size_t>(target_axis)];
    }
    Tensor source = offset_view(source_shape, random_values(rng, product(source_shape), -2.0f, 2.0f));
    CHECK(source.is_view());
    CHECK(source.offset() > 0);

    const Tensor broadcast = source.broadcast_to(target_shape);
    const Tensor broadcast_want = naive_broadcast_to(source, target_shape);
    ct::test::check_tensor_near(
        broadcast, broadcast_want, 0.0f, 0.0f,
        "broadcast case=" + std::to_string(case_index) + " shape=" + shape_string(source_shape) +
            "->" + shape_string(target_shape));

    Tensor other = offset_view(target_shape, random_values(rng, product(target_shape), -2.0f, 2.0f));
    const Tensor added = ct::add(source, other);
    const Tensor added_want = naive_add_broadcast(source, other, target_shape);
    ct::test::check_tensor_near(
        added, added_want, 1e-6f, 1e-6f,
        "add broadcast case=" + std::to_string(case_index) + " shape=" +
            shape_string(source_shape) + "+" + shape_string(target_shape));
  }
}

CT_TEST(random_softmax_views_match_naive_reference) {
  Rng rng(0x2468ace0u);
  for (int64_t case_index = 0; case_index < 12; ++case_index) {
    const int64_t rank = 2 + case_index % 2;
    std::vector<int64_t> shape;
    for (int64_t d = 0; d < rank; ++d) shape.push_back(rng.range(1, 4));
    const int64_t axis = case_index % 3 == 0 ? 0 : (case_index % 3 == 1 ? rank - 1 : 1);
    Tensor x = offset_view(shape, random_values(rng, product(shape), -20.0f, 20.0f));
    CHECK(x.is_view());
    CHECK(x.offset() > 0);
    const Tensor got = ct::softmax(x, axis);
    const Tensor want = naive_softmax(x, axis);
    ct::test::check_tensor_near(
        got, want, 2e-6f, 2e-6f,
        "softmax case=" + std::to_string(case_index) + " shape=" + shape_string(shape) +
            " axis=" + std::to_string(axis));
  }
}

CT_TEST(random_layer_norm_views_match_naive_reference) {
  Rng rng(0x0f1e2d3cu);
  for (int64_t case_index = 0; case_index < 10; ++case_index) {
    const int64_t rank = 2 + case_index % 2;
    std::vector<int64_t> shape;
    for (int64_t d = 0; d < rank - 1; ++d) shape.push_back(rng.range(1, 3));
    const int64_t width = rng.range(1, 6);
    shape.push_back(width);
    Tensor x = offset_view(shape, random_values(rng, product(shape), -4.0f, 4.0f));
    Tensor weight = Tensor::from_data({width}, random_values(rng, width, -2.0f, 2.0f));
    Tensor bias = Tensor::from_data({width}, random_values(rng, width, -2.0f, 2.0f));
    CHECK(x.is_view());
    CHECK(x.offset() > 0);
    const Tensor got = ct::layer_norm(x, weight, bias, 1e-5f);
    const Tensor want = naive_layer_norm(x, weight, bias, 1e-5f);
    ct::test::check_tensor_near(
        got, want, 5e-5f, 5e-5f,
        "layer_norm case=" + std::to_string(case_index) + " shape=" + shape_string(shape));
  }
}

CT_TEST(layer_norm_large_finite_values_stay_finite) {
  const float large = 3.0e38f;
  Tensor x = Tensor::from_data({2, 4}, {large, large, large, large, -large, large, -large, large});
  Tensor weight = Tensor::from_data({4}, {1, 1, 1, 1});
  Tensor bias = Tensor::from_data({4}, {0, 0, 0, 0});
  const Tensor y = ct::layer_norm(x, weight, bias, 1e-5f);
  require_all_finite(y, "layer_norm large finite");
  for (int64_t i = 0; i < 4; ++i) {
    CHECK_NEAR(y.at({0, i}), 0.0f, 1e-6f);
    const float expected = i % 2 == 0 ? -1.0f : 1.0f;
    CHECK_NEAR(y.at({1, i}), expected, 1e-5f);
  }
}

CT_TEST(softmax_large_and_tiny_finite_values_stay_finite) {
  const float huge = 3.0e38f;
  Tensor x = Tensor::from_data(
      {2, 3}, {huge, 0.0f, -huge, std::numeric_limits<float>::max(),
               std::numeric_limits<float>::max(), std::numeric_limits<float>::max()});
  const Tensor y = ct::softmax(x);
  require_all_finite(y, "softmax large finite");
  CHECK_NEAR(y.at({0, 0}), 1.0f, 1e-6f);
  CHECK_NEAR(y.at({0, 1}), 0.0f, 1e-6f);
  CHECK_NEAR(y.at({0, 2}), 0.0f, 1e-6f);
  for (int64_t i = 0; i < 3; ++i) CHECK_NEAR(y.at({1, i}), 1.0f / 3.0f, 1e-6f);

  Tensor tiny = Tensor::from_data({2, 3}, {1.0e-40f, 2.0e-40f, 3.0e-40f, -1.0e-40f, 0.0f, 1.0e-40f});
  const Tensor tiny_out = ct::softmax(tiny);
  require_all_finite(tiny_out, "softmax tiny finite");
  for (int64_t row = 0; row < 2; ++row) {
    float sum = 0.0f;
    for (int64_t i = 0; i < 3; ++i) sum += tiny_out.at({row, i});
    CHECK_NEAR(sum, 1.0f, 1e-6f);
  }
  // At float resolution exp() of a subnormal difference rounds to one, so the
  // only meaningful contract for all-tiny logits is finite, normalized output.
  for (int64_t i = 0; i < 3; ++i) CHECK_NEAR(tiny_out.at({0, i}), 1.0f / 3.0f, 1e-6f);
}

CT_TEST(cross_entropy_extreme_finite_logits_stay_finite) {
  const float large = 3.0e38f;
  Tensor logits =
      Tensor::from_data({2, 3}, {large, large, -large, -large, -large, large});
  const float loss = ct::cross_entropy(logits, {0, 2});
  CHECK(std::isfinite(loss));
}

CT_TEST(matmul_overflow_is_visible) {
  Tensor a = Tensor::from_data({1, 1}, {1.0e30f});
  Tensor b = Tensor::from_data({1, 1}, {1.0e10f});
  const Tensor positive = ct::matmul(a, b);
  CHECK(std::isinf(positive.at({0, 0})));
  CHECK(positive.at({0, 0}) > 0.0f);

  Tensor negative = Tensor::from_data({1, 1}, {-1.0e30f});
  const Tensor negative_out = ct::matmul(negative, b);
  CHECK(std::isinf(negative_out.at({0, 0})));
  CHECK(negative_out.at({0, 0}) < 0.0f);

  Tensor max_value = Tensor::from_data({1, 1}, {std::numeric_limits<float>::max()});
  Tensor two = Tensor::from_data({1, 1}, {2.0f});
  const Tensor overflow = ct::matmul(max_value, two);
  CHECK(std::isinf(overflow.at({0, 0})));
}

CT_TEST(non_finite_inputs_are_not_silently_hidden) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  Tensor softmax_nan = Tensor::from_data({1, 3}, {nan, 0.0f, 1.0f});
  CHECK(has_nan(ct::softmax(softmax_nan)));
  Tensor softmax_inf = Tensor::from_data({1, 3}, {inf, 0.0f, -inf});
  CHECK(!all_finite(ct::softmax(softmax_inf)));

  Tensor weight = Tensor::from_data({3}, {1, 1, 1});
  Tensor bias = Tensor::from_data({3}, {0, 0, 0});
  CHECK(has_nan(ct::layer_norm(softmax_nan, weight, bias)));
  Tensor norm_inf = Tensor::from_data({1, 3}, {inf, inf, inf});
  CHECK(!all_finite(ct::layer_norm(norm_inf, weight, bias)));

  Tensor logits_nan = Tensor::from_data({1, 3}, {nan, 0.0f, 1.0f});
  CHECK(std::isnan(ct::cross_entropy(logits_nan, {0})));
  Tensor logits_inf = Tensor::from_data({1, 3}, {inf, 0.0f, 1.0f});
  CHECK(!std::isfinite(ct::cross_entropy(logits_inf, {0})));
}

CT_TEST(cache_matches_full_forward_at_multiple_prefill_lengths) {
  ct::GPTModel model = ct::GPTModel::load(std::string(CT_SOURCE_DIR) + "/data/tiny.ctf");
  const ct::TensorFile golden =
      ct::read_tensor_file(std::string(CT_SOURCE_DIR) + "/data/golden/tiny.ctf");
  const std::vector<int64_t> tokens = parse_tokens(golden.meta.at("tokens"));
  CHECK(tokens.size() >= 6);
  const Tensor full = model.forward(tokens, 1, nullptr);
  const int64_t vocab = model.config().vocab_size;

  for (const int64_t prefill_length : {1, 2, 4, 6}) {
    const std::vector<int64_t> prefix(tokens.begin(), tokens.begin() + prefill_length);
    ct::KVCache cache(1, model.config().block_size, model.config().n_layer, model.config().n_embd);
    const Tensor prefix_logits = model.forward(prefix, 1, &cache);
    CHECK(cache.length() == prefill_length);
    const Tensor full_prefix = model.forward(prefix, 1, nullptr);
    ct::test::check_tensor_near(prefix_logits, full_prefix, 1e-6f, 1e-6f,
                                "cache prefill length=" + std::to_string(prefill_length));

    for (int64_t position = prefill_length; position < 6; ++position) {
      const Tensor step_logits = model.forward({tokens[static_cast<size_t>(position)]}, 1, &cache);
      Tensor expected = Tensor::zeros({1, 1, vocab});
      for (int64_t v = 0; v < vocab; ++v) {
        expected.at({0, 0, v}) = full.at({0, position, v});
      }
      ct::test::check_tensor_near(
          step_logits, expected, 1e-6f, 1e-6f,
          "cache decode prefill=" + std::to_string(prefill_length) +
              " position=" + std::to_string(position));
    }
    CHECK(cache.length() == 6);

    cache.reset();
    CHECK(cache.length() == 0);
    const Tensor again = model.forward(prefix, 1, &cache);
    ct::test::check_tensor_near(again, prefix_logits, 0.0f, 0.0f,
                                "cache reset length=" + std::to_string(prefill_length));
  }
}

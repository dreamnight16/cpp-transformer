#include "test_main.h"

#include "ct/ops.h"
#include "ct/tensor.h"
#include "ct/tensor_file.h"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <string>

using ct::Tensor;

namespace {

Tensor load_fixture(const char* name) {
  const std::string path = std::string(CT_SOURCE_DIR) + "/data/golden/ops.ctf";
  const ct::TensorFile file = ct::read_tensor_file(path);
  const auto it = file.tensors.find(name);
  if (it == file.tensors.end()) throw std::runtime_error(std::string("missing fixture: ") + name);
  return it->second;
}

bool environment_disables_avx2() {
  const char* raw = std::getenv("CT_DISABLE_AVX2");
  if (raw == nullptr) return false;
  std::string value;
  for (const char* p = raw; *p != '\0'; ++p) {
    const unsigned char ch = static_cast<unsigned char>(*p);
    if (!std::isspace(ch)) value.push_back(static_cast<char>(std::tolower(ch)));
  }
  return value == "1" || value == "true" || value == "yes" || value == "on";
}

}  // namespace

CT_TEST(matmul_matches_hand_computation) {
  Tensor a = Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor b = Tensor::from_data({3, 2}, {7, 8, 9, 10, 11, 12});
  Tensor c = ct::matmul(a, b);
  CHECK(c.shape() == std::vector<int64_t>({2, 2}));
  CHECK_NEAR(c.at({0, 0}), 58.0f, 1e-5f);
  CHECK_NEAR(c.at({0, 1}), 64.0f, 1e-5f);
  CHECK_NEAR(c.at({1, 0}), 139.0f, 1e-5f);
  CHECK_NEAR(c.at({1, 1}), 154.0f, 1e-5f);
}

CT_TEST(matmul_supports_non_contiguous_operands) {
  Tensor a = Tensor::from_data({3, 2}, {1, 4, 2, 5, 3, 6});
  Tensor a_t = a.transpose(0, 1);
  Tensor b = Tensor::from_data({3, 2}, {7, 8, 9, 10, 11, 12});
  Tensor expected = ct::matmul(a_t.clone(), b);
  Tensor got = ct::matmul(a_t, b);
  ct::test::check_tensor_near(got, expected, 1e-6f, 0.0f, "non-contiguous matmul");
}

CT_TEST(matmul_batches_3d) {
  Tensor a = Tensor::from_data({2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8});
  Tensor b = Tensor::from_data({2, 2, 2}, {1, 0, 0, 1, 2, 0, 0, 2});
  Tensor c = ct::matmul(a, b);
  CHECK(c.shape() == std::vector<int64_t>({2, 2, 2}));
  CHECK_NEAR(c.at({0, 0, 0}), 1.0f, 1e-6f);
  CHECK_NEAR(c.at({0, 1, 1}), 4.0f, 1e-6f);
  CHECK_NEAR(c.at({1, 0, 0}), 10.0f, 1e-6f);
  CHECK_NEAR(c.at({1, 1, 1}), 16.0f, 1e-6f);
}

CT_TEST(matmul_dispatch_matches_environment) {
  const bool expect_avx2 = ct::matmul_avx2_supported() && !environment_disables_avx2();
  CHECK(std::string(ct::matmul_kernel_name()) == (expect_avx2 ? "avx2" : "scalar"));
}

CT_TEST(matmul_blas_eligibility_matches_layout) {
  Tensor a = Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor b = Tensor::from_data({3, 4}, {1, 0, 2, 0, 0, 1, 0, 2, 2, 0, 0, 1});
  CHECK(ct::matmul_blas_eligible(a, b) == ct::matmul_blas_supported());

  Tensor a_t = a.transpose(0, 1);
  Tensor b_for_a_t = Tensor::from_data({2, 2}, {1, 0, 0, 1});
  CHECK(!ct::matmul_blas_eligible(a_t, b_for_a_t));

  Tensor parent = Tensor::zeros({4, 3});
  Tensor offset = parent.slice(0, 1, 3);
  CHECK(offset.is_contiguous());
  CHECK(offset.offset() > 0);
  CHECK(!ct::matmul_blas_eligible(offset, b));

  Tensor a3 = Tensor::zeros({2, 2, 3});
  Tensor b3 = Tensor::zeros({2, 3, 4});
  CHECK(ct::matmul_blas_eligible(a3, b3) == ct::matmul_blas_supported());
  Tensor parent3 = Tensor::zeros({3, 2, 3});
  Tensor offset3 = parent3.slice(0, 1, 3);
  CHECK(!ct::matmul_blas_eligible(offset3, b3));
}

CT_TEST(matmul_rejects_mismatched_shapes) {
  Tensor a = Tensor::zeros({2, 3});
  Tensor b = Tensor::zeros({4, 2});
  CHECK_THROWS(ct::matmul(a, b), std::invalid_argument);
}

CT_TEST(softmax_sums_to_one_and_is_stable) {
  Tensor x = Tensor::from_data({2, 3}, {1.0f, 2.0f, 3.0f, 1000.0f, -1000.0f, 0.0f});
  Tensor y = ct::softmax(x);
  CHECK_NEAR(y.at({0, 0}) + y.at({0, 1}) + y.at({0, 2}), 1.0f, 1e-6f);
  CHECK_NEAR(y.at({1, 0}), 1.0f, 1e-6f);
  CHECK_NEAR(y.at({1, 1}), 0.0f, 1e-6f);
  CHECK(y.at({0, 0}) < y.at({0, 1}));
  CHECK(y.at({0, 1}) < y.at({0, 2}));
}

CT_TEST(softmax_matches_reference_fixture) {
  const Tensor x = load_fixture("softmax.x");
  const Tensor want = load_fixture("softmax.out");
  const Tensor got = ct::softmax(x);
  ct::test::check_tensor_near(got, want, 1e-6f, 1e-6f, "softmax");
}

CT_TEST(layer_norm_matches_manual_formula) {
  Tensor x = Tensor::from_data({1, 4}, {1, 2, 3, 4});
  Tensor w = Tensor::from_data({4}, {1, 1, 1, 1});
  Tensor b = Tensor::from_data({4}, {0, 0, 0, 0});
  Tensor y = ct::layer_norm(x, w, b, 1e-5f);
  const float mean = 2.5f;
  const float var = 1.25f;
  const float inv = 1.0f / std::sqrt(var + 1e-5f);
  for (int i = 0; i < 4; ++i) CHECK_NEAR(y.at({0, i}), (x.at({0, i}) - mean) * inv, 1e-6f);
}

CT_TEST(layer_norm_matches_reference_fixture) {
  const Tensor x = load_fixture("ln.x");
  const Tensor w = load_fixture("ln.weight");
  const Tensor b = load_fixture("ln.bias");
  const Tensor want = load_fixture("ln.out");
  const Tensor got = ct::layer_norm(x, w, b, 1e-5f);
  ct::test::check_tensor_near(got, want, 1e-6f, 1e-6f, "layer_norm");
}

CT_TEST(gelu_matches_definition) {
  Tensor x = Tensor::from_data({3}, {-1.0f, 0.0f, 1.0f});
  Tensor y = ct::gelu(x);
  CHECK_NEAR(y.at({0}), -0.15865526f, 1e-6f);
  CHECK_NEAR(y.at({1}), 0.0f, 1e-7f);
  CHECK_NEAR(y.at({2}), 0.84134474f, 1e-6f);
}

CT_TEST(gelu_matches_reference_fixture) {
  const Tensor x = load_fixture("gelu.x");
  const Tensor want = load_fixture("gelu.out");
  const Tensor got = ct::gelu(x);
  ct::test::check_tensor_near(got, want, 1e-6f, 1e-6f, "gelu");
}

CT_TEST(linear_matches_reference_fixture) {
  const Tensor x = load_fixture("linear.x");
  const Tensor w = load_fixture("linear.weight");
  const Tensor b = load_fixture("linear.bias");
  const Tensor want = load_fixture("linear.out");
  const Tensor got = ct::linear(x, w, b);
  ct::test::check_tensor_near(got, want, 1e-6f, 1e-6f, "linear");
}

CT_TEST(cross_entropy_uniform_is_log_classes) {
  Tensor logits = Tensor::zeros({2, 3});
  const float loss = ct::cross_entropy(logits, {0, 2});
  CHECK_NEAR(loss, std::log(3.0f), 1e-6f);
}

CT_TEST(cross_entropy_matches_reference_fixture) {
  const std::string path = std::string(CT_SOURCE_DIR) + "/data/golden/ops.ctf";
  const ct::TensorFile file = ct::read_tensor_file(path);
  const auto it = file.tensors.find("ce.logits");
  if (it == file.tensors.end()) throw std::runtime_error("missing ce.logits");
  std::vector<int64_t> targets;
  for (char c : file.meta.at("ce.targets")) {
    if (c >= '0' && c <= '9') targets.push_back(c - '0');
  }
  const float loss = ct::cross_entropy(it->second, targets);
  const float want = std::stof(file.meta.at("ce.loss"));
  CHECK_NEAR(loss, want, 1e-6f);
}

#include "test_main.h"

#include "ct/autograd.h"
#include "ct/model.h"
#include "ct/tensor_file.h"
#include "ct/train.h"

#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using ct::NodePtr;
using ct::Tensor;

namespace {

ct::GPTConfig tiny_config() {
  ct::GPTConfig config;
  config.vocab_size = 8;
  config.block_size = 4;
  config.n_layer = 1;
  config.n_head = 2;
  config.n_embd = 4;
  return config;
}

void check_finite(const Tensor& t) {
  for (int64_t i = 0; i < t.size(); ++i) CHECK(std::isfinite(t.data()[i]));
}

std::vector<int64_t> parse_tokens(const std::string& text) {
  std::istringstream stream(text);
  std::vector<int64_t> tokens;
  int64_t value = 0;
  while (stream >> value) tokens.push_back(value);
  return tokens;
}

const Tensor& fixture(const ct::TensorFile& file, const std::string& name) {
  const auto it = file.tensors.find(name);
  if (it == file.tensors.end()) throw std::runtime_error("missing training fixture: " + name);
  return it->second;
}

}  // namespace

CT_TEST(autograd_sum_accumulates_unit_gradients) {
  NodePtr x = ct::make_node(Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6}));
  NodePtr loss = ct::sum(x);
  ct::backward(loss);
  for (int64_t i = 0; i < x->grad.size(); ++i) CHECK_NEAR(x->grad.data()[i], 1.0f, 1e-6f);
}

CT_TEST(autograd_linear_matches_analytic_gradients) {
  NodePtr x = ct::make_node(Tensor::from_data({2, 2}, {1, 2, 3, 4}));
  NodePtr w = ct::make_node(Tensor::from_data({3, 2}, {1, 0, 0, 1, 2, -1}));
  NodePtr b = ct::make_node(Tensor::zeros({3}));
  NodePtr y = ct::linear(x, w, b);
  ct::backward(ct::sum(y));
  CHECK_NEAR(w->grad.at({0, 0}), 4.0f, 1e-6f);
  CHECK_NEAR(w->grad.at({0, 1}), 6.0f, 1e-6f);
  CHECK_NEAR(w->grad.at({2, 0}), 4.0f, 1e-6f);
  CHECK_NEAR(w->grad.at({2, 1}), 6.0f, 1e-6f);
  CHECK_NEAR(b->grad.at({0}), 2.0f, 1e-6f);
  CHECK_NEAR(x->grad.at({0, 0}), 3.0f, 1e-6f);
  CHECK_NEAR(x->grad.at({0, 1}), 0.0f, 1e-6f);
  CHECK_NEAR(x->grad.at({1, 0}), 3.0f, 1e-6f);
  CHECK_NEAR(x->grad.at({1, 1}), 0.0f, 1e-6f);
}

CT_TEST(trainable_gpt_lm_loss_backpropagates_to_every_parameter) {
  ct::TrainableGPT model = ct::TrainableGPT::init(tiny_config(), 7);
  const std::vector<int64_t> tokens = {1, 2, 3, 4};
  NodePtr loss = model.lm_loss(tokens, 1);
  CHECK(loss->value.shape() == std::vector<int64_t>({1}));
  CHECK(loss->value.at({0}) > 0.0f);
  ct::backward(loss);
  for (const ct::Parameter& parameter : model.parameters()) check_finite(parameter.node->grad);
  CHECK(model.parameter_count() > 0);
}

CT_TEST(trainable_gpt_matches_pytorch_loss_and_gradients) {
  ct::GPTModel base = ct::GPTModel::load(std::string(CT_SOURCE_DIR) + "/data/tiny.ctf");
  ct::TrainableGPT model = ct::TrainableGPT::from_weights(base.config(), base.weights());
  const ct::TensorFile golden = ct::read_tensor_file(std::string(CT_SOURCE_DIR) + "/data/golden/train.ctf");
  const std::vector<int64_t> tokens = parse_tokens(golden.meta.at("tokens"));

  NodePtr loss = model.lm_loss(tokens, 1);
  CHECK_NEAR(loss->value.at({0}), fixture(golden, "loss").at({0}), 2e-5);
  ct::backward(loss);
  for (const ct::Parameter& parameter : model.parameters()) {
    ct::test::check_tensor_near(parameter.node->grad, fixture(golden, "grad." + parameter.name), 2e-4f, 2e-3f,
                               parameter.name);
  }
}

CT_TEST(adam_reduces_loss_on_a_fixed_sequence) {
  ct::TrainableGPT model = ct::TrainableGPT::init(tiny_config(), 11);
  std::vector<ct::Parameter> parameters = model.parameters();
  ct::Adam optimizer(parameters, 0.02f);
  const std::vector<int64_t> tokens = {1, 2, 3, 4};
  const float first = model.lm_loss(tokens, 1)->value.at({0});
  float last = first;
  for (int step = 0; step < 20; ++step) {
    optimizer.zero_grad();
    NodePtr loss = model.lm_loss(tokens, 1);
    last = loss->value.at({0});
    ct::backward(loss);
    optimizer.step();
  }
  CHECK(optimizer.step_count() == 20);
  CHECK(last < first);
}

CT_TEST(gradient_accumulation_matches_full_batch_gradients) {
  ct::TrainableGPT model = ct::TrainableGPT::init(tiny_config(), 19);
  const std::vector<int64_t> batch = {1, 2, 3, 4, 5, 6, 7, 0};
  ct::backward(model.lm_loss(batch, 2));
  std::vector<Tensor> expected;
  expected.reserve(model.parameters().size());
  for (const ct::Parameter& parameter : model.parameters()) expected.push_back(parameter.node->grad);

  for (const ct::Parameter& parameter : model.parameters()) {
    parameter.node->grad = Tensor::zeros(parameter.node->value.shape());
  }
  for (int64_t row = 0; row < 2; ++row) {
    const std::vector<int64_t> tokens(batch.begin() + row * 4, batch.begin() + (row + 1) * 4);
    ct::backward(model.lm_loss(tokens, 1), 0.5f);
  }

  for (size_t index = 0; index < model.parameters().size(); ++index) {
    ct::test::check_tensor_near(model.parameters()[index].node->grad, expected[index], 1e-5f, 1e-5f,
                                "accumulated." + model.parameters()[index].name);
  }
}

CT_TEST(layer_norm_gradient_with_nonuniform_gamma_matches_finite_difference) {
  const std::vector<int64_t> shape = {2, 3};
  const std::vector<float> x0 = {0.4f, -0.7f, 1.3f, 2.1f, 0.2f, -1.1f};
  const std::vector<float> gamma0 = {1.5f, 0.5f, -0.25f};
  const std::vector<float> beta0 = {0.1f, -0.2f, 0.3f};
  const float eps = 1e-5f;

  auto evaluate = [&](const std::vector<float>& x, const std::vector<float>& gamma,
                      const std::vector<float>& beta, std::vector<Tensor>* grads) {
    NodePtr xn = ct::make_node(Tensor::from_data(shape, x));
    NodePtr gn = ct::make_node(Tensor::from_data({3}, gamma));
    NodePtr bn = ct::make_node(Tensor::from_data({3}, beta));
    NodePtr loss = ct::sum(ct::layer_norm(xn, gn, bn, eps));
    ct::backward(loss);
    if (grads) *grads = {xn->grad, gn->grad, bn->grad};
    return loss->value.at({0});
  };

  std::vector<Tensor> grads;
  evaluate(x0, gamma0, beta0, &grads);
  const float h = 1e-2f;
  auto check_param = [&](std::vector<float> values, const Tensor& analytic, const char* name) {
    for (size_t i = 0; i < values.size(); ++i) {
      const float original = values[i];
      values[i] = original + h;
      float plus = 0.0f;
      if (std::string(name) == "x") plus = evaluate(values, gamma0, beta0, nullptr);
      if (std::string(name) == "gamma") plus = evaluate(x0, values, beta0, nullptr);
      if (std::string(name) == "beta") plus = evaluate(x0, gamma0, values, nullptr);
      values[i] = original - h;
      float minus = 0.0f;
      if (std::string(name) == "x") minus = evaluate(values, gamma0, beta0, nullptr);
      if (std::string(name) == "gamma") minus = evaluate(x0, values, beta0, nullptr);
      if (std::string(name) == "beta") minus = evaluate(x0, gamma0, values, nullptr);
      values[i] = original;
      const float numeric = (plus - minus) / (2.0f * h);
      CHECK_NEAR(analytic.data()[i], numeric, 2e-3f);
    }
  };
  check_param(x0, grads[0], "x");
  check_param(gamma0, grads[1], "gamma");
  check_param(beta0, grads[2], "beta");
}

CT_TEST(adam_first_step_matches_manual_update) {
  NodePtr parameter = ct::make_node(Tensor::from_data({2}, {1.0f, -2.0f}));
  parameter->grad = Tensor::from_data({2}, {0.5f, -0.25f});
  ct::Adam optimizer({ct::Parameter{"p", parameter}}, 0.1f);
  optimizer.step();
  CHECK_NEAR(parameter->value.at({0}), 0.9f, 1e-5f);
  CHECK_NEAR(parameter->value.at({1}), -1.9f, 1e-5f);
  CHECK(optimizer.step_count() == 1);
}


CT_TEST(tiny_model_overfits_one_sequence) {
  ct::TrainableGPT model = ct::TrainableGPT::init(tiny_config(), 23);
  ct::Adam optimizer(model.parameters(), 0.02f);
  const std::vector<int64_t> tokens = {1, 2, 3, 4};
  float first = 0.0f;
  float last = 0.0f;
  for (int step = 0; step < 300; ++step) {
    optimizer.zero_grad();
    NodePtr loss = model.lm_loss(tokens, 1);
    if (step == 0) first = loss->value.at({0});
    last = loss->value.at({0});
    ct::backward(loss);
    optimizer.step();
  }
  CHECK(first > last);
  CHECK_NEAR(last, 0.0f, 0.25f);
}


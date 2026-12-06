#include "ct/train.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ct {
namespace {

void validate_config(const GPTConfig& config) {
  if (config.vocab_size <= 0 || config.block_size <= 0 || config.n_layer <= 0 || config.n_head <= 0 ||
      config.n_embd <= 0) {
    throw std::invalid_argument("model dimensions must be positive");
  }
  if (config.n_embd % config.n_head != 0) {
    throw std::invalid_argument("n_embd must be divisible by n_head");
  }
  if (config.block_size < 2) {
    throw std::invalid_argument("block_size must be at least 2 for next-token training");
  }
}

std::string layer_name(int64_t layer, const char* suffix) {
  return "layers." + std::to_string(layer) + "." + suffix;
}

NodePtr zeros(int64_t n) { return make_node(Tensor::zeros({n})); }

NodePtr ones(int64_t n) {
  Tensor t = Tensor::zeros({n});
  for (int64_t i = 0; i < n; ++i) t.data()[i] = 1.0f;
  return make_node(std::move(t));
}

NodePtr random_uniform(std::vector<int64_t> shape, std::mt19937_64& rng) {
  std::uniform_real_distribution<float> dist(-0.02f, 0.02f);
  const int64_t n = Tensor::zeros(shape).size();
  std::vector<float> data(static_cast<size_t>(n));
  for (float& value : data) value = dist(rng);
  return make_node(Tensor::from_data(std::move(shape), std::move(data)));
}

NodePtr copy_parameter(const std::string& name, const Tensor& value) {
  return make_node(value.clone(), name);
}

}  // namespace

TrainableGPT TrainableGPT::init(GPTConfig config, uint64_t seed) {
  validate_config(config);
  TrainableGPT model;
  model.config_ = config;
  std::mt19937_64 rng(seed);

  auto add = [&model](const std::string& name, NodePtr node) -> NodePtr {
    model.parameters_.push_back({name, node});
    return node;
  };

  model.token_embedding_ = add("tok_emb.weight", random_uniform({config.vocab_size, config.n_embd}, rng));
  model.position_embedding_ = add("pos_emb.weight", random_uniform({config.block_size, config.n_embd}, rng));
  model.layers_.resize(static_cast<size_t>(config.n_layer));
  for (int64_t i = 0; i < config.n_layer; ++i) {
    TrainableLayer& layer = model.layers_[static_cast<size_t>(i)];
    layer.ln1_weight = add(layer_name(i, "ln1.weight"), ones(config.n_embd));
    layer.ln1_bias = add(layer_name(i, "ln1.bias"), zeros(config.n_embd));
    layer.attn_qkv_weight = add(layer_name(i, "attn.wqkv.weight"),
                                random_uniform({3 * config.n_embd, config.n_embd}, rng));
    layer.attn_qkv_bias = add(layer_name(i, "attn.wqkv.bias"), zeros(3 * config.n_embd));
    layer.attn_proj_weight = add(layer_name(i, "attn.proj.weight"),
                                 random_uniform({config.n_embd, config.n_embd}, rng));
    layer.attn_proj_bias = add(layer_name(i, "attn.proj.bias"), zeros(config.n_embd));
    layer.ln2_weight = add(layer_name(i, "ln2.weight"), ones(config.n_embd));
    layer.ln2_bias = add(layer_name(i, "ln2.bias"), zeros(config.n_embd));
    layer.mlp_fc_weight = add(layer_name(i, "mlp.fc.weight"),
                              random_uniform({4 * config.n_embd, config.n_embd}, rng));
    layer.mlp_fc_bias = add(layer_name(i, "mlp.fc.bias"), zeros(4 * config.n_embd));
    layer.mlp_proj_weight = add(layer_name(i, "mlp.proj.weight"),
                                random_uniform({config.n_embd, 4 * config.n_embd}, rng));
    layer.mlp_proj_bias = add(layer_name(i, "mlp.proj.bias"), zeros(config.n_embd));
  }
  model.ln_f_weight_ = add("ln_f.weight", ones(config.n_embd));
  model.ln_f_bias_ = add("ln_f.bias", zeros(config.n_embd));
  model.lm_head_weight_ = add("lm_head.weight", random_uniform({config.vocab_size, config.n_embd}, rng));
  model.lm_head_bias_ = add("lm_head.bias", zeros(config.vocab_size));
  return model;
}

TrainableGPT TrainableGPT::from_weights(GPTConfig config, const GPTWeights& weights) {
  validate_config(config);
  GPTModel checked(config, weights);
  const GPTWeights& w = checked.weights();
  TrainableGPT model;
  model.config_ = config;
  auto add = [&model](const std::string& name, NodePtr node) -> NodePtr {
    model.parameters_.push_back({name, node});
    return node;
  };
  model.token_embedding_ = add("tok_emb.weight", copy_parameter("tok_emb.weight", w.token_embedding));
  model.position_embedding_ = add("pos_emb.weight", copy_parameter("pos_emb.weight", w.position_embedding));
  model.layers_.resize(static_cast<size_t>(config.n_layer));
  for (int64_t i = 0; i < config.n_layer; ++i) {
    const GPTLayerWeights& src = w.layers[static_cast<size_t>(i)];
    TrainableLayer& layer = model.layers_[static_cast<size_t>(i)];
    layer.ln1_weight = add(layer_name(i, "ln1.weight"), copy_parameter(layer_name(i, "ln1.weight"), src.ln1_weight));
    layer.ln1_bias = add(layer_name(i, "ln1.bias"), copy_parameter(layer_name(i, "ln1.bias"), src.ln1_bias));
    layer.attn_qkv_weight = add(layer_name(i, "attn.wqkv.weight"),
                                copy_parameter(layer_name(i, "attn.wqkv.weight"), src.attn_qkv_weight));
    layer.attn_qkv_bias = add(layer_name(i, "attn.wqkv.bias"),
                              copy_parameter(layer_name(i, "attn.wqkv.bias"), src.attn_qkv_bias));
    layer.attn_proj_weight = add(layer_name(i, "attn.proj.weight"),
                                 copy_parameter(layer_name(i, "attn.proj.weight"), src.attn_proj_weight));
    layer.attn_proj_bias = add(layer_name(i, "attn.proj.bias"),
                               copy_parameter(layer_name(i, "attn.proj.bias"), src.attn_proj_bias));
    layer.ln2_weight = add(layer_name(i, "ln2.weight"), copy_parameter(layer_name(i, "ln2.weight"), src.ln2_weight));
    layer.ln2_bias = add(layer_name(i, "ln2.bias"), copy_parameter(layer_name(i, "ln2.bias"), src.ln2_bias));
    layer.mlp_fc_weight = add(layer_name(i, "mlp.fc.weight"),
                              copy_parameter(layer_name(i, "mlp.fc.weight"), src.mlp_fc_weight));
    layer.mlp_fc_bias = add(layer_name(i, "mlp.fc.bias"),
                            copy_parameter(layer_name(i, "mlp.fc.bias"), src.mlp_fc_bias));
    layer.mlp_proj_weight = add(layer_name(i, "mlp.proj.weight"),
                                copy_parameter(layer_name(i, "mlp.proj.weight"), src.mlp_proj_weight));
    layer.mlp_proj_bias = add(layer_name(i, "mlp.proj.bias"),
                              copy_parameter(layer_name(i, "mlp.proj.bias"), src.mlp_proj_bias));
  }
  model.ln_f_weight_ = add("ln_f.weight", copy_parameter("ln_f.weight", w.ln_f_weight));
  model.ln_f_bias_ = add("ln_f.bias", copy_parameter("ln_f.bias", w.ln_f_bias));
  model.lm_head_weight_ = add("lm_head.weight", copy_parameter("lm_head.weight", w.lm_head_weight));
  model.lm_head_bias_ = add("lm_head.bias", copy_parameter("lm_head.bias", w.lm_head_bias));
  return model;
}

int64_t TrainableGPT::parameter_count() const {
  int64_t total = 0;
  for (const Parameter& parameter : parameters_) total += parameter.node->value.size();
  return total;
}

NodePtr TrainableGPT::forward(const std::vector<int64_t>& tokens, int64_t batch) const {
  if (batch <= 0 || tokens.empty() || static_cast<int64_t>(tokens.size()) % batch != 0) {
    throw std::invalid_argument("forward: token count must be a positive multiple of batch");
  }
  const int64_t seq = static_cast<int64_t>(tokens.size()) / batch;
  if (seq > config_.block_size) throw std::invalid_argument("forward: sequence exceeds the context window");
  NodePtr x = embedding(tokens, batch, token_embedding_, position_embedding_);
  for (const TrainableLayer& layer : layers_) {
    const NodePtr h = layer_norm(x, layer.ln1_weight, layer.ln1_bias, config_.layer_norm_eps);
    const NodePtr qkv = linear(h, layer.attn_qkv_weight, layer.attn_qkv_bias);
    const NodePtr attn = causal_attention(qkv, batch, seq, config_.n_head);
    x = add(x, linear(attn, layer.attn_proj_weight, layer.attn_proj_bias));
    const NodePtr h2 = layer_norm(x, layer.ln2_weight, layer.ln2_bias, config_.layer_norm_eps);
    const NodePtr ff = gelu(linear(h2, layer.mlp_fc_weight, layer.mlp_fc_bias));
    x = add(x, linear(ff, layer.mlp_proj_weight, layer.mlp_proj_bias));
  }
  x = layer_norm(x, ln_f_weight_, ln_f_bias_, config_.layer_norm_eps);
  return linear(x, lm_head_weight_, lm_head_bias_);
}

NodePtr TrainableGPT::lm_loss(const std::vector<int64_t>& tokens, int64_t batch) const {
  if (batch <= 0 || tokens.empty() || static_cast<int64_t>(tokens.size()) % batch != 0) {
    throw std::invalid_argument("lm_loss: token count must be a positive multiple of batch");
  }
  const int64_t seq = static_cast<int64_t>(tokens.size()) / batch;
  if (seq < 2) throw std::invalid_argument("lm_loss: sequence must contain at least two tokens");
  std::vector<int64_t> inputs;
  std::vector<int64_t> targets;
  inputs.reserve(static_cast<size_t>(batch * (seq - 1)));
  targets.reserve(static_cast<size_t>(batch * (seq - 1)));
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t + 1 < seq; ++t) {
      inputs.push_back(tokens[static_cast<size_t>(b * seq + t)]);
      targets.push_back(tokens[static_cast<size_t>(b * seq + t + 1)]);
    }
  }
  return cross_entropy(forward(inputs, batch), targets);
}

GPTWeights TrainableGPT::to_weights() const {
  GPTWeights w;
  w.token_embedding = token_embedding_->value.clone();
  w.position_embedding = position_embedding_->value.clone();
  w.layers.resize(layers_.size());
  for (size_t i = 0; i < layers_.size(); ++i) {
    const TrainableLayer& src = layers_[i];
    GPTLayerWeights& dst = w.layers[i];
    dst.ln1_weight = src.ln1_weight->value.clone();
    dst.ln1_bias = src.ln1_bias->value.clone();
    dst.attn_qkv_weight = src.attn_qkv_weight->value.clone();
    dst.attn_qkv_bias = src.attn_qkv_bias->value.clone();
    dst.attn_proj_weight = src.attn_proj_weight->value.clone();
    dst.attn_proj_bias = src.attn_proj_bias->value.clone();
    dst.ln2_weight = src.ln2_weight->value.clone();
    dst.ln2_bias = src.ln2_bias->value.clone();
    dst.mlp_fc_weight = src.mlp_fc_weight->value.clone();
    dst.mlp_fc_bias = src.mlp_fc_bias->value.clone();
    dst.mlp_proj_weight = src.mlp_proj_weight->value.clone();
    dst.mlp_proj_bias = src.mlp_proj_bias->value.clone();
  }
  w.ln_f_weight = ln_f_weight_->value.clone();
  w.ln_f_bias = ln_f_bias_->value.clone();
  w.lm_head_weight = lm_head_weight_->value.clone();
  w.lm_head_bias = lm_head_bias_->value.clone();
  return w;
}

Adam::Adam(std::vector<Parameter> parameters, float learning_rate, float beta1, float beta2, float eps)
    : learning_rate_(learning_rate), beta1_(beta1), beta2_(beta2), eps_(eps) {
  if (learning_rate <= 0.0f) throw std::invalid_argument("Adam: learning_rate must be positive");
  if (beta1 < 0.0f || beta1 >= 1.0f || beta2 < 0.0f || beta2 >= 1.0f) {
    throw std::invalid_argument("Adam: betas must be in [0, 1)");
  }
  if (eps <= 0.0f) throw std::invalid_argument("Adam: eps must be positive");
  states_.reserve(parameters.size());
  for (Parameter& parameter : parameters) {
    NodePtr node = parameter.node;
    states_.push_back({node, Tensor::zeros(node->value.shape()), Tensor::zeros(node->value.shape())});
  }
}

void Adam::zero_grad() {
  for (State& state : states_) {
    float* grad = state.node->grad.data();
    const int64_t n = state.node->grad.size();
    for (int64_t i = 0; i < n; ++i) grad[i] = 0.0f;
  }
}

void Adam::step() {
  ++step_count_;
  const double bias1 = 1.0 - std::pow(static_cast<double>(beta1_), static_cast<double>(step_count_));
  const double bias2 = 1.0 - std::pow(static_cast<double>(beta2_), static_cast<double>(step_count_));
  for (State& state : states_) {
    const int64_t n = state.node->value.size();
    if (state.node->grad.shape() != state.node->value.shape()) {
      throw std::runtime_error("Adam: gradient shape does not match parameter " + state.node->name);
    }
    for (int64_t i = 0; i < n; ++i) {
      const double g = static_cast<double>(state.node->grad.data()[i]);
      const double m = static_cast<double>(beta1_) * state.m.data()[i] + (1.0 - beta1_) * g;
      const double v = static_cast<double>(beta2_) * state.v.data()[i] + (1.0 - beta2_) * g * g;
      state.m.data()[i] = static_cast<float>(m);
      state.v.data()[i] = static_cast<float>(v);
      const double m_hat = m / bias1;
      const double v_hat = v / bias2;
      state.node->value.data()[i] -= static_cast<float>(static_cast<double>(learning_rate_) * m_hat /
                                                         (std::sqrt(v_hat) + eps_));
    }
  }
}

}  // namespace ct

#include "ct/model.h"

#include "ct/tensor_file.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace ct {
namespace {

int64_t meta_int(const std::map<std::string, std::string>& meta, const std::string& key) {
  const auto it = meta.find(key);
  if (it == meta.end()) throw std::runtime_error("weight file is missing metadata: " + key);
  try {
    return std::stoll(it->second);
  } catch (const std::exception&) {
    throw std::runtime_error("weight metadata is not an integer: " + key + "=" + it->second);
  }
}

const Tensor& require_tensor(const std::map<std::string, Tensor>& tensors, const std::string& name) {
  const auto it = tensors.find(name);
  if (it == tensors.end()) throw std::runtime_error("weight file is missing tensor: " + name);
  return it->second;
}

void expect_shape(const Tensor& t, const std::vector<int64_t>& shape, const std::string& name) {
  if (t.shape() != shape) {
    std::string got = "[";
    for (size_t i = 0; i < t.shape().size(); ++i) {
      if (i != 0) got += ", ";
      got += std::to_string(t.shape()[i]);
    }
    got += "]";
    throw std::runtime_error("unexpected shape for " + name + ": got " + got);
  }
  if (!t.is_contiguous()) throw std::runtime_error("weight is not contiguous: " + name);
}

}  // namespace

KVCache::KVCache(int64_t batch, int64_t max_len, int64_t n_layer, int64_t n_embd)
    : batch_(batch), max_len_(max_len), n_layer_(n_layer), n_embd_(n_embd) {
  if (batch <= 0 || max_len <= 0 || n_layer <= 0 || n_embd <= 0) {
    throw std::invalid_argument("KV cache dimensions must be positive");
  }
  keys_.reserve(static_cast<size_t>(n_layer_));
  values_.reserve(static_cast<size_t>(n_layer_));
  for (int64_t i = 0; i < n_layer_; ++i) {
    keys_.push_back(Tensor::zeros({batch_, max_len_, n_embd_}));
    values_.push_back(Tensor::zeros({batch_, max_len_, n_embd_}));
  }
}

GPTModel::GPTModel(GPTConfig config, GPTWeights weights) : config_(config), weights_(std::move(weights)) {
  if (config_.vocab_size <= 0 || config_.block_size <= 0 || config_.n_layer <= 0 || config_.n_head <= 0 ||
      config_.n_embd <= 0) {
    throw std::invalid_argument("model dimensions must be positive");
  }
  if (config_.n_embd % config_.n_head != 0) {
    throw std::invalid_argument("n_embd must be divisible by n_head");
  }
  validate_weights();
}

GPTModel GPTModel::load(const std::string& path) {
  TensorFile file = read_tensor_file(path);
  const auto dtype = file.meta.find("dtype");
  if (dtype != file.meta.end() && dtype->second != "f32") {
    throw std::runtime_error("unsupported weight dtype: " + dtype->second);
  }
  GPTConfig config;
  config.vocab_size = meta_int(file.meta, "vocab_size");
  config.block_size = meta_int(file.meta, "block_size");
  config.n_layer = meta_int(file.meta, "n_layer");
  config.n_head = meta_int(file.meta, "n_head");
  config.n_embd = meta_int(file.meta, "n_embd");
  const auto eps = file.meta.find("layer_norm_eps");
  if (eps != file.meta.end()) config.layer_norm_eps = std::stof(eps->second);

  const int64_t expected = 6 + 12 * config.n_layer;
  if (static_cast<int64_t>(file.tensors.size()) != expected) {
    throw std::runtime_error("weight file has " + std::to_string(file.tensors.size()) + " tensors, expected " +
                             std::to_string(expected));
  }

  GPTWeights weights;
  weights.token_embedding = require_tensor(file.tensors, "tok_emb.weight");
  weights.position_embedding = require_tensor(file.tensors, "pos_emb.weight");
  weights.ln_f_weight = require_tensor(file.tensors, "ln_f.weight");
  weights.ln_f_bias = require_tensor(file.tensors, "ln_f.bias");
  weights.lm_head_weight = require_tensor(file.tensors, "lm_head.weight");
  weights.lm_head_bias = require_tensor(file.tensors, "lm_head.bias");
  weights.layers.resize(static_cast<size_t>(config.n_layer));
  for (int64_t i = 0; i < config.n_layer; ++i) {
    const std::string prefix = "layers." + std::to_string(i) + ".";
    GPTLayerWeights& layer = weights.layers[static_cast<size_t>(i)];
    layer.ln1_weight = require_tensor(file.tensors, prefix + "ln1.weight");
    layer.ln1_bias = require_tensor(file.tensors, prefix + "ln1.bias");
    layer.attn_qkv_weight = require_tensor(file.tensors, prefix + "attn.wqkv.weight");
    layer.attn_qkv_bias = require_tensor(file.tensors, prefix + "attn.wqkv.bias");
    layer.attn_proj_weight = require_tensor(file.tensors, prefix + "attn.proj.weight");
    layer.attn_proj_bias = require_tensor(file.tensors, prefix + "attn.proj.bias");
    layer.ln2_weight = require_tensor(file.tensors, prefix + "ln2.weight");
    layer.ln2_bias = require_tensor(file.tensors, prefix + "ln2.bias");
    layer.mlp_fc_weight = require_tensor(file.tensors, prefix + "mlp.fc.weight");
    layer.mlp_fc_bias = require_tensor(file.tensors, prefix + "mlp.fc.bias");
    layer.mlp_proj_weight = require_tensor(file.tensors, prefix + "mlp.proj.weight");
    layer.mlp_proj_bias = require_tensor(file.tensors, prefix + "mlp.proj.bias");
  }
  return GPTModel(config, std::move(weights));
}

void GPTModel::validate_weights() const {
  const int64_t v = config_.vocab_size;
  const int64_t t = config_.block_size;
  const int64_t d = config_.n_embd;
  expect_shape(weights_.token_embedding, {v, d}, "tok_emb.weight");
  expect_shape(weights_.position_embedding, {t, d}, "pos_emb.weight");
  expect_shape(weights_.ln_f_weight, {d}, "ln_f.weight");
  expect_shape(weights_.ln_f_bias, {d}, "ln_f.bias");
  expect_shape(weights_.lm_head_weight, {v, d}, "lm_head.weight");
  expect_shape(weights_.lm_head_bias, {v}, "lm_head.bias");
  if (static_cast<int64_t>(weights_.layers.size()) != config_.n_layer) {
    throw std::runtime_error("layer weight count does not match n_layer");
  }
  for (int64_t i = 0; i < config_.n_layer; ++i) {
    const GPTLayerWeights& layer = weights_.layers[static_cast<size_t>(i)];
    const std::string prefix = "layers." + std::to_string(i) + ".";
    expect_shape(layer.ln1_weight, {d}, prefix + "ln1.weight");
    expect_shape(layer.ln1_bias, {d}, prefix + "ln1.bias");
    expect_shape(layer.attn_qkv_weight, {3 * d, d}, prefix + "attn.wqkv.weight");
    expect_shape(layer.attn_qkv_bias, {3 * d}, prefix + "attn.wqkv.bias");
    expect_shape(layer.attn_proj_weight, {d, d}, prefix + "attn.proj.weight");
    expect_shape(layer.attn_proj_bias, {d}, prefix + "attn.proj.bias");
    expect_shape(layer.ln2_weight, {d}, prefix + "ln2.weight");
    expect_shape(layer.ln2_bias, {d}, prefix + "ln2.bias");
    expect_shape(layer.mlp_fc_weight, {4 * d, d}, prefix + "mlp.fc.weight");
    expect_shape(layer.mlp_fc_bias, {4 * d}, prefix + "mlp.fc.bias");
    expect_shape(layer.mlp_proj_weight, {d, 4 * d}, prefix + "mlp.proj.weight");
    expect_shape(layer.mlp_proj_bias, {d}, prefix + "mlp.proj.bias");
  }
}

int64_t GPTModel::parameter_count() const {
  int64_t total = weights_.token_embedding.size() + weights_.position_embedding.size() +
                  weights_.ln_f_weight.size() + weights_.ln_f_bias.size() +
                  weights_.lm_head_weight.size() + weights_.lm_head_bias.size();
  for (const GPTLayerWeights& layer : weights_.layers) {
    total += layer.ln1_weight.size() + layer.ln1_bias.size() + layer.attn_qkv_weight.size() +
             layer.attn_qkv_bias.size() + layer.attn_proj_weight.size() + layer.attn_proj_bias.size() +
             layer.ln2_weight.size() + layer.ln2_bias.size() + layer.mlp_fc_weight.size() +
             layer.mlp_fc_bias.size() + layer.mlp_proj_weight.size() + layer.mlp_proj_bias.size();
  }
  return total;
}

Tensor GPTModel::attention(const Tensor& qkv, int64_t batch, int64_t seq, int64_t past, KVCache* cache,
                           int64_t layer) const {
  const int64_t d = config_.n_embd;
  const int64_t heads = config_.n_head;
  const int64_t dh = config_.head_dim();
  const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
  const float* qkv_ptr = qkv.data();
  Tensor out = Tensor::zeros({batch, seq, d});
  float* out_ptr = out.data();
  std::vector<float> scores(static_cast<size_t>(past + seq));
  std::vector<float> probs(static_cast<size_t>(past + seq));

  float* cache_k = nullptr;
  float* cache_v = nullptr;
  const int64_t cache_stride = cache ? cache->max_len_ * d : 0;
  if (cache != nullptr) {
    cache_k = cache->keys_[static_cast<size_t>(layer)].data();
    cache_v = cache->values_[static_cast<size_t>(layer)].data();
  }

  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < seq; ++t) {
      const int64_t pos = past + t;
      const float* row = qkv_ptr + ((b * seq + t) * 3 * d);
      const float* q = row;
      const float* k_new = row + d;
      const float* v_new = row + 2 * d;
      if (cache != nullptr) {
        float* dst_k = cache_k + (b * cache_stride + pos * d);
        float* dst_v = cache_v + (b * cache_stride + pos * d);
        for (int64_t i = 0; i < d; ++i) {
          dst_k[i] = k_new[i];
          dst_v[i] = v_new[i];
        }
      }
      const int64_t length = pos + 1;
      for (int64_t h = 0; h < heads; ++h) {
        const float* qh = q + h * dh;
        for (int64_t j = 0; j < length; ++j) {
          const float* key = nullptr;
          if (cache != nullptr) {
            key = cache_k + (b * cache_stride + j * d) + h * dh;
          } else {
            key = qkv_ptr + ((b * seq + j) * 3 * d) + d + h * dh;
          }
          float dot = 0.0f;
          for (int64_t i = 0; i < dh; ++i) dot += qh[i] * key[i];
          scores[static_cast<size_t>(j)] = dot * scale;
        }
        float max_score = -std::numeric_limits<float>::infinity();
        for (int64_t j = 0; j < length; ++j) {
          max_score = std::max(max_score, scores[static_cast<size_t>(j)]);
        }
        float sum = 0.0f;
        for (int64_t j = 0; j < length; ++j) {
          const float e = std::exp(scores[static_cast<size_t>(j)] - max_score);
          probs[static_cast<size_t>(j)] = e;
          sum += e;
        }
        const float inv = 1.0f / sum;
        float* out_head = out_ptr + ((b * seq + t) * d) + h * dh;
        for (int64_t i = 0; i < dh; ++i) out_head[i] = 0.0f;
        for (int64_t j = 0; j < length; ++j) {
          const float p = probs[static_cast<size_t>(j)] * inv;
          const float* value = nullptr;
          if (cache != nullptr) {
            value = cache_v + (b * cache_stride + j * d) + h * dh;
          } else {
            value = qkv_ptr + ((b * seq + j) * 3 * d) + 2 * d + h * dh;
          }
          for (int64_t i = 0; i < dh; ++i) out_head[i] += p * value[i];
        }
      }
    }
  }
  return out;
}

Tensor GPTModel::forward(const std::vector<int64_t>& tokens, int64_t batch, KVCache* cache,
                         ForwardTrace* trace) const {
  if (batch <= 0) throw std::invalid_argument("forward: batch must be positive");
  if (tokens.empty() || static_cast<int64_t>(tokens.size()) % batch != 0) {
    throw std::invalid_argument("forward: token count must be a positive multiple of batch");
  }
  const int64_t seq = static_cast<int64_t>(tokens.size()) / batch;
  const int64_t past = cache != nullptr ? cache->length() : 0;
  if (cache != nullptr) {
    if (cache->batch_ != batch || cache->n_embd_ != config_.n_embd || cache->n_layer_ != config_.n_layer) {
      throw std::invalid_argument("forward: KV cache is not compatible with this model or batch");
    }
  }
  if (past + seq > config_.block_size || past + seq > (cache != nullptr ? cache->max_len_ : config_.block_size)) {
    throw std::invalid_argument("forward: sequence exceeds the model context window");
  }
  for (int64_t token : tokens) {
    if (token < 0 || token >= config_.vocab_size) throw std::out_of_range("forward: token id out of range");
  }

  const int64_t d = config_.n_embd;
  Tensor x = Tensor::zeros({batch, seq, d});
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < seq; ++t) {
      const int64_t token = tokens[static_cast<size_t>(b * seq + t)];
      for (int64_t i = 0; i < d; ++i) {
        x.at({b, t, i}) = weights_.token_embedding.at({token, i}) +
                          weights_.position_embedding.at({past + t, i});
      }
    }
  }
  if (trace != nullptr) trace->embedding = x;

  if (trace != nullptr) {
    trace->layer_qkv.assign(static_cast<size_t>(config_.n_layer), Tensor());
    trace->layer_attention.assign(static_cast<size_t>(config_.n_layer), Tensor());
    trace->layer_output.assign(static_cast<size_t>(config_.n_layer), Tensor());
  }

  for (int64_t layer = 0; layer < config_.n_layer; ++layer) {
    const GPTLayerWeights& w = weights_.layers[static_cast<size_t>(layer)];
    const Tensor h = layer_norm(x, w.ln1_weight, w.ln1_bias, config_.layer_norm_eps);
    const Tensor qkv = linear(h, w.attn_qkv_weight, w.attn_qkv_bias);
    const Tensor attn = attention(qkv, batch, seq, past, cache, layer);
    const Tensor projected = linear(attn, w.attn_proj_weight, w.attn_proj_bias);
    x = add(x, projected);
    const Tensor h2 = layer_norm(x, w.ln2_weight, w.ln2_bias, config_.layer_norm_eps);
    const Tensor ff = gelu(linear(h2, w.mlp_fc_weight, w.mlp_fc_bias));
    const Tensor ff_out = linear(ff, w.mlp_proj_weight, w.mlp_proj_bias);
    x = add(x, ff_out);
    if (trace != nullptr) {
      trace->layer_qkv[static_cast<size_t>(layer)] = qkv;
      trace->layer_attention[static_cast<size_t>(layer)] = attn;
      trace->layer_output[static_cast<size_t>(layer)] = x;
    }
  }

  const Tensor final_norm = layer_norm(x, weights_.ln_f_weight, weights_.ln_f_bias, config_.layer_norm_eps);
  if (trace != nullptr) trace->final_normalized = final_norm;
  Tensor logits = linear(final_norm, weights_.lm_head_weight, weights_.lm_head_bias);
  if (cache != nullptr) cache->length_ += seq;
  return logits;
}

std::vector<int64_t> generate_greedy(const GPTModel& model, const std::vector<int64_t>& prompt,
                                     int64_t max_new_tokens) {
  if (prompt.empty()) throw std::invalid_argument("generate: prompt must not be empty");
  if (max_new_tokens < 0) throw std::invalid_argument("generate: max_new_tokens must be non-negative");
  const GPTConfig& config = model.config();
  std::vector<int64_t> output = prompt;
  if (max_new_tokens == 0) return output;
  KVCache cache(1, config.block_size, config.n_layer, config.n_embd);
  Tensor logits = model.forward(prompt, 1, &cache);
  const int64_t vocab = config.vocab_size;
  int64_t produced = 0;
  while (produced < max_new_tokens) {
    const int64_t positions = logits.dim(1);
    const float* row = logits.data() + (positions - 1) * vocab;
    int64_t best = 0;
    for (int64_t i = 1; i < vocab; ++i) {
      if (row[i] > row[best]) best = i;
    }
    output.push_back(best);
    ++produced;
    if (produced == max_new_tokens) break;
    if (cache.length() >= config.block_size) break;
    logits = model.forward({best}, 1, &cache);
  }
  return output;
}

}  // namespace ct

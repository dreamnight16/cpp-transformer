#pragma once

#include "ct/ops.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ct {

struct GPTConfig {
  int64_t vocab_size = 64;
  int64_t block_size = 32;
  int64_t n_layer = 2;
  int64_t n_head = 2;
  int64_t n_embd = 32;
  float layer_norm_eps = 1e-5f;

  int64_t head_dim() const { return n_embd / n_head; }
};

struct GPTLayerWeights {
  Tensor ln1_weight;
  Tensor ln1_bias;
  Tensor attn_qkv_weight;
  Tensor attn_qkv_bias;
  Tensor attn_proj_weight;
  Tensor attn_proj_bias;
  Tensor ln2_weight;
  Tensor ln2_bias;
  Tensor mlp_fc_weight;
  Tensor mlp_fc_bias;
  Tensor mlp_proj_weight;
  Tensor mlp_proj_bias;
};

struct GPTWeights {
  Tensor token_embedding;      // [vocab, n_embd]
  Tensor position_embedding;   // [block_size, n_embd]
  std::vector<GPTLayerWeights> layers;
  Tensor ln_f_weight;          // [n_embd]
  Tensor ln_f_bias;            // [n_embd]
  Tensor lm_head_weight;       // [vocab, n_embd]
  Tensor lm_head_bias;         // [vocab]
};

// Optional intermediate activations, for numerical comparison and debugging.
struct ForwardTrace {
  Tensor embedding;
  std::vector<Tensor> layer_qkv;
  std::vector<Tensor> layer_attention;
  std::vector<Tensor> layer_output;
  Tensor final_normalized;
};

// Per-layer key/value cache for incremental decoding. Layout is
// [batch, max_len, n_embd] per layer, with positions filled left to right.
class KVCache {
 public:
  KVCache(int64_t batch, int64_t max_len, int64_t n_layer, int64_t n_embd);

  int64_t batch() const { return batch_; }
  int64_t max_len() const { return max_len_; }
  int64_t length() const { return length_; }
  void reset() { length_ = 0; }

 private:
  friend class GPTModel;
  int64_t batch_;
  int64_t max_len_;
  int64_t n_layer_;
  int64_t n_embd_;
  int64_t length_ = 0;
  std::vector<Tensor> keys_;
  std::vector<Tensor> values_;
};

class GPTModel {
 public:
  GPTModel(GPTConfig config, GPTWeights weights);

  // Reads a CTF1 weight file whose metadata carries the model geometry.
  static GPTModel load(const std::string& path);

  const GPTConfig& config() const { return config_; }
  const GPTWeights& weights() const { return weights_; }
  int64_t parameter_count() const;

  // tokens holds [batch, sequence] token ids in row-major order. With a cache,
  // the sequence continues from cache->length(); with no cache the whole
  // sequence is processed. Returns logits [batch, sequence, vocab].
  Tensor forward(const std::vector<int64_t>& tokens, int64_t batch, KVCache* cache = nullptr,
                 ForwardTrace* trace = nullptr) const;

 private:
  GPTConfig config_;
  GPTWeights weights_;

  Tensor attention(const Tensor& qkv, int64_t batch, int64_t seq, int64_t past, KVCache* cache,
                   int64_t layer) const;
  void validate_weights() const;
};

// Greedy decoding with a fresh KV cache. Stops at max_new_tokens or block_size.
std::vector<int64_t> generate_greedy(const GPTModel& model, const std::vector<int64_t>& prompt,
                                     int64_t max_new_tokens);

}  // namespace ct

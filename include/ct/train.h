#pragma once

#include "ct/autograd.h"
#include "ct/model.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ct {

struct TrainableLayer {
  NodePtr ln1_weight;
  NodePtr ln1_bias;
  NodePtr attn_qkv_weight;
  NodePtr attn_qkv_bias;
  NodePtr attn_proj_weight;
  NodePtr attn_proj_bias;
  NodePtr ln2_weight;
  NodePtr ln2_bias;
  NodePtr mlp_fc_weight;
  NodePtr mlp_fc_bias;
  NodePtr mlp_proj_weight;
  NodePtr mlp_proj_bias;
};

struct Parameter {
  std::string name;
  NodePtr node;
};

// A GPT whose weights are autograd leaves. forward() rebuilds the graph on
// every call; lm_loss() predicts token t+1 from token t for a batch.
class TrainableGPT {
 public:
  static TrainableGPT init(GPTConfig config, uint64_t seed = 20261206);
  static TrainableGPT from_weights(GPTConfig config, const GPTWeights& weights);

  const GPTConfig& config() const { return config_; }
  int64_t parameter_count() const;
  const std::vector<Parameter>& parameters() const { return parameters_; }

  NodePtr forward(const std::vector<int64_t>& tokens, int64_t batch) const;
  NodePtr lm_loss(const std::vector<int64_t>& tokens, int64_t batch) const;

  GPTWeights to_weights() const;

 private:
  GPTConfig config_;
  NodePtr token_embedding_;
  NodePtr position_embedding_;
  std::vector<TrainableLayer> layers_;
  NodePtr ln_f_weight_;
  NodePtr ln_f_bias_;
  NodePtr lm_head_weight_;
  NodePtr lm_head_bias_;
  std::vector<Parameter> parameters_;
}
;
// Adam with bias correction. Updates parameter values in place; call
// zero_grad() after step() before the next backward pass.
class Adam {
 public:
  explicit Adam(std::vector<Parameter> parameters, float learning_rate = 1e-3f, float beta1 = 0.9f,
                float beta2 = 0.999f, float eps = 1e-8f);

  void zero_grad();
  void step();
  int64_t step_count() const { return step_count_; }

 private:
  struct State {
    NodePtr node;
    Tensor m;
    Tensor v;
  };
  std::vector<State> states_;
  float learning_rate_;
  float beta1_;
  float beta2_;
  float eps_;
  int64_t step_count_ = 0;
};

}  // namespace ct

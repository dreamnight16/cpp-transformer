#pragma once

#include "ct/ops.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ct {

// A node in a reverse-mode autodiff graph. Leaves hold parameters; operation
// nodes hold the forward value and a closure that pushes their gradient into
// the inputs. Gradients accumulate, so several backward() calls on independent
// losses implement gradient accumulation.
class Node;
using NodePtr = std::shared_ptr<Node>;

class Node {
 public:
  explicit Node(Tensor value, std::string name = {});

  Tensor value;
  Tensor grad;
  std::vector<NodePtr> inputs;
  std::function<void()> backward_fn;
  std::string name;
};

NodePtr make_node(Tensor value, std::string name = {});

// Sets the root gradient to `scale` and runs reverse-mode differentiation.
// The root must be a scalar node produced by cross_entropy() or sum().
void backward(const NodePtr& root, float scale = 1.0f);

NodePtr add(const NodePtr& a, const NodePtr& b);
NodePtr matmul(const NodePtr& a, const NodePtr& b);
NodePtr linear(const NodePtr& x, const NodePtr& weight, const NodePtr& bias);
NodePtr layer_norm(const NodePtr& x, const NodePtr& weight, const NodePtr& bias, float eps);
NodePtr gelu(const NodePtr& x);
NodePtr cross_entropy(const NodePtr& logits, const std::vector<int64_t>& targets);
NodePtr sum(const NodePtr& x);

// qkv is [batch, seq, 3 * n_embd] produced by one fused projection. The result
// is [batch, seq, n_embd]; each head attends causally over positions <= t.
NodePtr causal_attention(const NodePtr& qkv, int64_t batch, int64_t seq, int64_t n_head);

// x[b, t, :] = table[token[b, t], :] + positions[t, :].
NodePtr embedding(const std::vector<int64_t>& tokens, int64_t batch, const NodePtr& table,
                  const NodePtr& positions);

}  // namespace ct

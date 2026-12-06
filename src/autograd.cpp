#include "ct/autograd.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ct {
namespace {

void require_contiguous(const Tensor& t, const char* op) {
  if (!t.is_contiguous()) throw std::invalid_argument(std::string(op) + ": tensor must be contiguous");
}

void require_same_shape(const NodePtr& a, const NodePtr& b, const char* op) {
  if (a->value.shape() != b->value.shape()) {
    throw std::invalid_argument(std::string(op) + ": shapes must match");
  }
}

void add_inplace(Tensor& dst, const Tensor& src) {
  require_contiguous(dst, "add_inplace");
  require_contiguous(src, "add_inplace");
  if (dst.shape() != src.shape()) throw std::invalid_argument("add_inplace: shape mismatch");
  const int64_t n = dst.size();
  for (int64_t i = 0; i < n; ++i) dst.data()[i] += src.data()[i];
}

NodePtr make_op(Tensor value, std::vector<NodePtr> inputs, std::function<void()> fn, std::string name) {
  NodePtr out = make_node(std::move(value), std::move(name));
  out->inputs = std::move(inputs);
  out->backward_fn = std::move(fn);
  return out;
}

}  // namespace

Node::Node(Tensor value_in, std::string name_in)
    : value(std::move(value_in)), grad(Tensor::zeros(value.shape())), name(std::move(name_in)) {}

NodePtr make_node(Tensor value, std::string name) {
  return std::make_shared<Node>(std::move(value), std::move(name));
}

void backward(const NodePtr& root, float scale) {
  if (!root) throw std::invalid_argument("backward: null root");
  if (root->value.size() != 1) throw std::invalid_argument("backward: root must be a scalar");
  root->grad = Tensor::zeros(root->value.shape());
  root->grad.data()[0] = scale;

  std::vector<NodePtr> order;
  std::unordered_set<const Node*> seen;
  std::function<void(const NodePtr&)> visit = [&](const NodePtr& node) {
    if (!node || !seen.insert(node.get()).second) return;
    for (const NodePtr& input : node->inputs) visit(input);
    order.push_back(node);
  };
  visit(root);
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    if ((*it)->backward_fn) (*it)->backward_fn();
  }
}

NodePtr add(const NodePtr& a, const NodePtr& b) {
  require_same_shape(a, b, "add");
  Node* self = nullptr;
  NodePtr out = make_op(ct::add(a->value, b->value), {a, b}, nullptr, "add");
  self = out.get();
  Node* ar = a.get();
  Node* br = b.get();
  out->backward_fn = [self, ar, br] {
    add_inplace(ar->grad, self->grad);
    add_inplace(br->grad, self->grad);
  };
  return out;
}

NodePtr matmul(const NodePtr& a, const NodePtr& b) {
  const Tensor& av = a->value;
  const Tensor& bv = b->value;
  NodePtr out = make_op(ct::matmul(av, bv), {a, b}, nullptr, "matmul");
  Node* self = out.get();
  Node* ar = a.get();
  Node* br = b.get();
  out->backward_fn = [self, ar, br] {
    const Tensor& av = ar->value;
    const Tensor& bv = br->value;
    const Tensor& dy = self->grad;
    if (av.rank() == 2) {
      const int64_t m = av.dim(0), k = av.dim(1), n = bv.dim(1);
      for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
          const float g = dy.data()[i * n + j];
          for (int64_t p = 0; p < k; ++p) {
            ar->grad.data()[i * k + p] += g * bv.data()[p * n + j];
            br->grad.data()[p * n + j] += g * av.data()[i * k + p];
          }
        }
      }
    } else if (av.rank() == 3) {
      const int64_t batch = av.dim(0), m = av.dim(1), k = av.dim(2), n = bv.dim(2);
      for (int64_t bi = 0; bi < batch; ++bi) {
        for (int64_t i = 0; i < m; ++i) {
          for (int64_t j = 0; j < n; ++j) {
            const float g = dy.data()[(bi * m + i) * n + j];
            for (int64_t p = 0; p < k; ++p) {
              ar->grad.data()[(bi * m + i) * k + p] += g * bv.data()[(bi * k + p) * n + j];
              br->grad.data()[(bi * k + p) * n + j] += g * av.data()[(bi * m + i) * k + p];
            }
          }
        }
      }
    } else {
      throw std::logic_error("matmul backward: unsupported rank");
    }
  };
  return out;
}

NodePtr linear(const NodePtr& x, const NodePtr& weight, const NodePtr& bias) {
  require_contiguous(x->value, "linear");
  require_contiguous(weight->value, "linear");
  require_contiguous(bias->value, "linear");
  NodePtr out = make_op(ct::linear(x->value, weight->value, bias->value), {x, weight, bias}, nullptr, "linear");
  Node* self = out.get();
  Node* xr = x.get();
  Node* wr = weight.get();
  Node* br = bias.get();
  out->backward_fn = [self, xr, wr, br] {
    const Tensor& xv = xr->value;
    const Tensor& wv = wr->value;
    const Tensor& dy = self->grad;
    const int64_t in = xv.dim(xv.rank() - 1);
    const int64_t out_features = wv.dim(0);
    const int64_t rows = xv.size() / in;
    for (int64_t r = 0; r < rows; ++r) {
      for (int64_t o = 0; o < out_features; ++o) {
        const float g = dy.data()[r * out_features + o];
        br->grad.data()[o] += g;
        for (int64_t i = 0; i < in; ++i) {
          wr->grad.data()[o * in + i] += g * xv.data()[r * in + i];
          xr->grad.data()[r * in + i] += g * wv.data()[o * in + i];
        }
      }
    }
  };
  return out;
}

NodePtr layer_norm(const NodePtr& x, const NodePtr& weight, const NodePtr& bias, float eps) {
  require_contiguous(x->value, "layer_norm");
  require_contiguous(weight->value, "layer_norm");
  require_contiguous(bias->value, "layer_norm");
  NodePtr out = make_op(ct::layer_norm(x->value, weight->value, bias->value, eps), {x, weight, bias}, nullptr, "layer_norm");
  Node* self = out.get();
  Node* xr = x.get();
  Node* wr = weight.get();
  Node* br = bias.get();
  out->backward_fn = [self, xr, wr, br, eps] {
    const Tensor& xv = xr->value;
    const Tensor& dy = self->grad;
    const int64_t d = xv.dim(xv.rank() - 1);
    const int64_t rows = xv.size() / d;
    for (int64_t r = 0; r < rows; ++r) {
      const float* row = xv.data() + r * d;
      float mean = 0.0f;
      for (int64_t i = 0; i < d; ++i) mean += row[i];
      mean /= static_cast<float>(d);
      float var = 0.0f;
      for (int64_t i = 0; i < d; ++i) var += (row[i] - mean) * (row[i] - mean);
      var /= static_cast<float>(d);
      const float inv = 1.0f / std::sqrt(var + eps);
      float sum_dxhat = 0.0f;
      float sum_dxhat_xhat = 0.0f;
      for (int64_t i = 0; i < d; ++i) {
        const float xhat = (row[i] - mean) * inv;
        const float dxhat = dy.data()[r * d + i] * wr->value.data()[i];
        br->grad.data()[i] += dy.data()[r * d + i];
        wr->grad.data()[i] += dy.data()[r * d + i] * xhat;
        sum_dxhat += dxhat;
        sum_dxhat_xhat += dxhat * xhat;
      }
      for (int64_t i = 0; i < d; ++i) {
        const float xhat = (row[i] - mean) * inv;
        const float dxhat = dy.data()[r * d + i] * wr->value.data()[i];
        xr->grad.data()[r * d + i] += inv / static_cast<float>(d) *
            (static_cast<float>(d) * dxhat - sum_dxhat - xhat * sum_dxhat_xhat);
      }
    }
  };
  return out;
}

NodePtr gelu(const NodePtr& x) {
  require_contiguous(x->value, "gelu");
  NodePtr out = make_op(ct::gelu(x->value), {x}, nullptr, "gelu");
  Node* self = out.get();
  Node* xr = x.get();
  out->backward_fn = [self, xr] {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    constexpr float kInvSqrt2Pi = 0.39894228040143267794f;
    const int64_t n = xr->value.size();
    for (int64_t i = 0; i < n; ++i) {
      const float v = xr->value.data()[i];
      const float cdf = 0.5f * (1.0f + std::erf(v * kInvSqrt2));
      const float pdf = kInvSqrt2Pi * std::exp(-0.5f * v * v);
      xr->grad.data()[i] += self->grad.data()[i] * (cdf + v * pdf);
    }
  };
  return out;
}

NodePtr cross_entropy(const NodePtr& logits, const std::vector<int64_t>& targets) {
  require_contiguous(logits->value, "cross_entropy");
  const int64_t classes = logits->value.dim(logits->value.rank() - 1);
  const int64_t rows = classes == 0 ? 0 : logits->value.size() / classes;
  if (static_cast<int64_t>(targets.size()) != rows) {
    throw std::invalid_argument("cross_entropy: one target per row is required");
  }
  const float loss = ct::cross_entropy(logits->value.reshape({rows, classes}), targets);
  NodePtr out = make_op(Tensor::from_data({1}, {loss}), {logits}, nullptr, "cross_entropy");
  Node* self = out.get();
  Node* lr = logits.get();
  out->backward_fn = [self, lr, targets, rows, classes] {
    for (int64_t r = 0; r < rows; ++r) {
      const float* row = lr->value.data() + r * classes;
      float max_value = -std::numeric_limits<float>::infinity();
      for (int64_t c = 0; c < classes; ++c) max_value = std::max(max_value, row[c]);
      float sum_exp = 0.0f;
      for (int64_t c = 0; c < classes; ++c) sum_exp += std::exp(row[c] - max_value);
      const float inv_sum = 1.0f / sum_exp;
      for (int64_t c = 0; c < classes; ++c) {
        const float p = std::exp(row[c] - max_value) * inv_sum;
        const float indicator = (c == targets[static_cast<size_t>(r)]) ? 1.0f : 0.0f;
        lr->grad.data()[r * classes + c] += self->grad.data()[0] * (p - indicator) / static_cast<float>(rows);
      }
    }
  };
  return out;
}

NodePtr sum(const NodePtr& x) {
  require_contiguous(x->value, "sum");
  const int64_t n = x->value.size();
  float total = 0.0f;
  for (int64_t i = 0; i < n; ++i) total += x->value.data()[i];
  NodePtr out = make_op(Tensor::from_data({1}, {total}), {x}, nullptr, "sum");
  Node* self = out.get();
  Node* xr = x.get();
  out->backward_fn = [self, xr, n] {
    for (int64_t i = 0; i < n; ++i) xr->grad.data()[i] += self->grad.data()[0];
  };
  return out;
}

NodePtr causal_attention(const NodePtr& qkv, int64_t batch, int64_t seq, int64_t n_head) {
  require_contiguous(qkv->value, "causal_attention");
  if (qkv->value.rank() != 3 || qkv->value.dim(0) != batch || qkv->value.dim(1) != seq) {
    throw std::invalid_argument("causal_attention: qkv shape does not match batch/seq");
  }
  const int64_t three_d = qkv->value.dim(2);
  if (three_d % 3 != 0) throw std::invalid_argument("causal_attention: qkv last dimension must be 3 * n_embd");
  const int64_t d = three_d / 3;
  if (d % n_head != 0) throw std::invalid_argument("causal_attention: n_embd must be divisible by n_head");
  const int64_t dh = d / n_head;
  const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
  Tensor out = Tensor::zeros({batch, seq, d});
  NodePtr node = make_op(std::move(out), {qkv}, nullptr, "causal_attention");
  Node* self = node.get();
  Node* qr = qkv.get();
  const float* qkv_ptr = qr->value.data();
  float* out_ptr = self->value.data();
  std::vector<float> scores(static_cast<size_t>(seq));
  std::vector<float> probs(static_cast<size_t>(seq));
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < seq; ++t) {
      const int64_t length = t + 1;
      for (int64_t h = 0; h < n_head; ++h) {
        const float* q = qkv_ptr + (b * seq + t) * three_d + h * dh;
        float max_score = -std::numeric_limits<float>::infinity();
        for (int64_t j = 0; j < length; ++j) {
          const float* k = qkv_ptr + (b * seq + j) * three_d + d + h * dh;
          float dot = 0.0f;
          for (int64_t i = 0; i < dh; ++i) dot += q[i] * k[i];
          scores[static_cast<size_t>(j)] = dot * scale;
          max_score = std::max(max_score, scores[static_cast<size_t>(j)]);
        }
        float sum_exp = 0.0f;
        for (int64_t j = 0; j < length; ++j) {
          const float e = std::exp(scores[static_cast<size_t>(j)] - max_score);
          probs[static_cast<size_t>(j)] = e;
          sum_exp += e;
        }
        const float inv_sum = 1.0f / sum_exp;
        float* out_head = out_ptr + (b * seq + t) * d + h * dh;
        for (int64_t i = 0; i < dh; ++i) out_head[i] = 0.0f;
        for (int64_t j = 0; j < length; ++j) {
          const float p = probs[static_cast<size_t>(j)] * inv_sum;
          probs[static_cast<size_t>(j)] = p;
          const float* v = qkv_ptr + (b * seq + j) * three_d + 2 * d + h * dh;
          for (int64_t i = 0; i < dh; ++i) out_head[i] += p * v[i];
        }
      }
    }
  }

  node->backward_fn = [self, qr, batch, seq, n_head, d, dh, scale] {
    const float* qkv_ptr = qr->value.data();
    const float* dy = self->grad.data();
    Tensor dqkv = Tensor::zeros({batch, seq, 3 * d});
    std::vector<float> scores(static_cast<size_t>(seq));
    std::vector<float> probs(static_cast<size_t>(seq));
    std::vector<float> dp(static_cast<size_t>(seq));
    std::vector<float> ds(static_cast<size_t>(seq));
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t t = 0; t < seq; ++t) {
        const int64_t length = t + 1;
        for (int64_t h = 0; h < n_head; ++h) {
          const float* q = qkv_ptr + (b * seq + t) * 3 * d + h * dh;
          const float* dout = dy + (b * seq + t) * d + h * dh;
          for (int64_t j = 0; j < length; ++j) {
            const float* k = qkv_ptr + (b * seq + j) * 3 * d + d + h * dh;
            float dot = 0.0f;
            for (int64_t i = 0; i < dh; ++i) dot += q[i] * k[i];
            scores[static_cast<size_t>(j)] = dot * scale;
          }
          const float max_score = *std::max_element(scores.begin(), scores.begin() + length);
          float sum_exp = 0.0f;
          for (int64_t j = 0; j < length; ++j) {
            const float e = std::exp(scores[static_cast<size_t>(j)] - max_score);
            probs[static_cast<size_t>(j)] = e;
            sum_exp += e;
          }
          const float inv_sum = 1.0f / sum_exp;
          float dot_pdp = 0.0f;
          for (int64_t j = 0; j < length; ++j) {
            const float* v = qkv_ptr + (b * seq + j) * 3 * d + 2 * d + h * dh;
            float value_dot = 0.0f;
            for (int64_t i = 0; i < dh; ++i) value_dot += dout[i] * v[i];
            dp[static_cast<size_t>(j)] = value_dot;
            probs[static_cast<size_t>(j)] *= inv_sum;
            dot_pdp += probs[static_cast<size_t>(j)] * value_dot;
          }
          for (int64_t j = 0; j < length; ++j) {
            ds[static_cast<size_t>(j)] = probs[static_cast<size_t>(j)] * (dp[static_cast<size_t>(j)] - dot_pdp);
          }
          float* dq = dqkv.data() + (b * seq + t) * 3 * d + h * dh;
          for (int64_t i = 0; i < dh; ++i) {
            float acc = 0.0f;
            for (int64_t j = 0; j < length; ++j) {
              const float* k = qkv_ptr + (b * seq + j) * 3 * d + d + h * dh;
              acc += ds[static_cast<size_t>(j)] * k[i];
            }
            dq[i] += scale * acc;
          }
          for (int64_t j = 0; j < length; ++j) {
            float* dk = dqkv.data() + (b * seq + j) * 3 * d + d + h * dh;
            float* dv = dqkv.data() + (b * seq + j) * 3 * d + 2 * d + h * dh;
            for (int64_t i = 0; i < dh; ++i) {
              dk[i] += scale * ds[static_cast<size_t>(j)] * q[i];
              dv[i] += probs[static_cast<size_t>(j)] * dout[i];
            }
          }
        }
      }
    }
    add_inplace(qr->grad, dqkv);
  };
  return node;
}

NodePtr embedding(const std::vector<int64_t>& tokens, int64_t batch, const NodePtr& table,
                  const NodePtr& positions) {
  require_contiguous(table->value, "embedding");
  require_contiguous(positions->value, "embedding");
  if (batch <= 0 || tokens.empty() || static_cast<int64_t>(tokens.size()) % batch != 0) {
    throw std::invalid_argument("embedding: token count must be a positive multiple of batch");
  }
  const int64_t seq = static_cast<int64_t>(tokens.size()) / batch;
  const int64_t vocab = table->value.dim(0);
  const int64_t d = table->value.dim(1);
  if (positions->value.rank() != 2 || positions->value.dim(0) < seq || positions->value.dim(1) != d) {
    throw std::invalid_argument("embedding: position table shape does not match");
  }
  for (int64_t token : tokens) {
    if (token < 0 || token >= vocab) throw std::out_of_range("embedding: token id out of range");
  }
  Tensor out = Tensor::zeros({batch, seq, d});
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < seq; ++t) {
      const int64_t token = tokens[static_cast<size_t>(b * seq + t)];
      for (int64_t i = 0; i < d; ++i) {
        out.data()[(b * seq + t) * d + i] = table->value.data()[token * d + i] + positions->value.data()[t * d + i];
      }
    }
  }
  NodePtr node = make_op(std::move(out), {table, positions}, nullptr, "embedding");
  Node* self = node.get();
  Node* tr = table.get();
  Node* pr = positions.get();
  node->backward_fn = [self, tr, pr, tokens, batch, seq, d] {
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t t = 0; t < seq; ++t) {
        const int64_t token = tokens[static_cast<size_t>(b * seq + t)];
        for (int64_t i = 0; i < d; ++i) {
          const float g = self->grad.data()[(b * seq + t) * d + i];
          tr->grad.data()[token * d + i] += g;
          pr->grad.data()[t * d + i] += g;
        }
      }
    }
  };
  return node;
}

}  // namespace ct

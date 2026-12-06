#include "test_main.h"

#include "ct/model.h"
#include "ct/tensor_file.h"

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<int64_t> parse_tokens(const std::string& text) {
  std::istringstream stream(text);
  std::vector<int64_t> tokens;
  int64_t value = 0;
  while (stream >> value) tokens.push_back(value);
  return tokens;
}

}  // namespace

CT_TEST(cache_prefill_and_decode_match_full_forward) {
  ct::GPTModel model = ct::GPTModel::load(std::string(CT_SOURCE_DIR) + "/data/tiny.ctf");
  const ct::TensorFile golden = ct::read_tensor_file(std::string(CT_SOURCE_DIR) + "/data/golden/tiny.ctf");
  const std::vector<int64_t> tokens = parse_tokens(golden.meta.at("tokens"));
  const ct::Tensor full = model.forward(tokens, 1, nullptr);

  ct::KVCache cache(1, model.config().block_size, model.config().n_layer, model.config().n_embd);
  const std::vector<int64_t> prefill(tokens.begin(), tokens.begin() + 3);
  const ct::Tensor prefill_logits = model.forward(prefill, 1, &cache);
  CHECK(cache.length() == 3);

  ct::Tensor step = ct::Tensor::zeros({1, 6, model.config().vocab_size});
  for (int64_t i = 0; i < 3; ++i) {
    for (int64_t v = 0; v < model.config().vocab_size; ++v) {
      step.at({0, i, v}) = prefill_logits.at({0, i, v});
    }
  }
  for (int64_t i = 3; i < 6; ++i) {
    const ct::Tensor one = model.forward({tokens[static_cast<size_t>(i)]}, 1, &cache);
    for (int64_t v = 0; v < model.config().vocab_size; ++v) step.at({0, i, v}) = one.at({0, 0, v});
  }
  CHECK(cache.length() == 6);
  ct::test::check_tensor_near(step, full, 1e-6f, 1e-6f, "cached stepwise logits");

  const ct::Tensor golden_step = golden.tensors.at("step.logits");
  ct::test::check_tensor_near(step, golden_step, 5e-4f, 5e-4f, "cached stepwise logits vs reference");

  cache.reset();
  CHECK(cache.length() == 0);
  const ct::Tensor again = model.forward(prefill, 1, &cache);
  ct::test::check_tensor_near(again, prefill_logits, 0.0f, 0.0f, "cache reset determinism");
}

CT_TEST(cache_rejects_overrun_and_bad_geometry) {
  ct::GPTModel model = ct::GPTModel::load(std::string(CT_SOURCE_DIR) + "/data/tiny.ctf");
  ct::KVCache too_small(1, 4, model.config().n_layer, model.config().n_embd);
  CHECK_THROWS(model.forward({1, 2, 3, 4, 5}, 1, &too_small), std::invalid_argument);

  ct::KVCache wrong_batch(2, 8, model.config().n_layer, model.config().n_embd);
  CHECK_THROWS(model.forward({1, 2}, 1, &wrong_batch), std::invalid_argument);

  ct::KVCache wrong_width(1, 8, model.config().n_layer, model.config().n_embd + 1);
  CHECK_THROWS(model.forward({1, 2}, 1, &wrong_width), std::invalid_argument);
}
